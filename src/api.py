"""HTTP service for grounded advisories. Run with uvicorn src.api:app."""

import asyncio
import hashlib
import logging
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import uuid4

import requests
from fastapi import Depends, FastAPI, HTTPException, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator
from redis.asyncio import Redis
from redis.exceptions import RedisError

from src import config
from src.agent import agent_loop
from src.embeddings import _get_model
from src.llm import InferenceTransport
from src.rag_pipeline import answer_query, get_llm_provider
from src.retriever import ChromaRetriever

logger = logging.getLogger("bioshield.api")

WORKERS = 2
REQUEST_SECONDS = 60
bearer = HTTPBearer(auto_error=False)

# All replicas use the datastore clock and atomically share a rolling 60s window.
LIMIT_SCRIPT = """
if redis.replicate_commands then redis.replicate_commands() end
local t = redis.call('TIME')
local now = t[1] * 1000 + math.floor(t[2] / 1000)
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - 60000)
if redis.call('ZCARD', KEYS[1]) >= 30 then
    local first = redis.call('ZRANGE', KEYS[1], 0, 0, 'WITHSCORES')
    return math.ceil((first[2] + 60000 - now) / 1000)
end
redis.call('ZADD', KEYS[1], now, ARGV[1])
redis.call('PEXPIRE', KEYS[1], 60000)
return 0
"""


class AdvisoryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    crop: str = ""
    problem: str = ""
    preference: str = ""
    min_similarity: float | None = Field(default=None, ge=-1, le=1)
    threshold: float | None = Field(default=None, ge=0, le=2, description="Legacy maximum cosine distance")

    @model_validator(mode="after")
    def validate_minimum(self):
        if self.effective_minimum < config.MIN_COSINE_SIMILARITY:
            raise ValueError("Requested similarity is below the server minimum")
        return self

    @property
    def effective_minimum(self) -> float:
        return config.resolve_similarity(self.min_similarity, self.threshold)


class Citation(BaseModel):
    title: str
    page: int
    section: str


class Passage(BaseModel):
    text: str
    similarity_score: float
    distance: float
    document_title: str
    page: int
    section: str
    metadata: dict[str, str | int | float | bool]


class AdvisoryResponse(BaseModel):
    status: Literal["SUCCESS", "INVALID_MODEL_OUTPUT", "INSUFFICIENT_EVIDENCE", "LLM_ERROR", "MAX_STEPS_EXCEEDED"]
    message: str | None = None
    possible_issue: str = ""
    evidence_based_practices: list[str] = []
    why_relevant: str = ""
    precautions: list[str] = []
    limitations: list[str] = []
    evidence_confidence: Literal["High", "Medium", "Low"]
    sources: list[Citation]
    retrieved_evidence: list[Passage]
    steps: int | None = None


def required(key: str) -> str:
    value = os.environ.get(key, "").strip()
    if not value:
        raise ValueError(f"{key} must be set")
    return value


def initialize_embeddings(state) -> bool:
    if state.model is None and state.model_lock.acquire(blocking=False):
        try:
            state.model = _get_model(config.EMBEDDING_MODEL)
        except Exception:
            logger.exception("Embedding model initialization failed")
        finally:
            state.model_lock.release()
    return state.model is not None


@asynccontextmanager
async def lifespan(app: FastAPI):
    state = app.state
    state.token = required("ADVISORY_API_TOKEN").encode()
    redis_url = required("REDIS_URL")
    config.validate_config()
    if config.LLM_PROVIDER not in ("groq", "ollama"):
        raise ValueError("Unsupported LLM_PROVIDER")
    if config.LLM_PROVIDER == "groq" and not config.GROQ_API_KEY.strip():
        raise ValueError("GROQ_API_KEY must be set")
    state.model = None
    state.model_lock = threading.Lock()
    initialize_embeddings(state)
    backend = os.getenv("VECTOR_BACKEND", "chroma")
    if backend == "qdrant":
        from src.qdrant_store import QdrantRetriever, connect, LIVE_ALIAS
        state.retriever = QdrantRetriever(connect("QDRANT_READ_KEY"), LIVE_ALIAS)
    elif backend == "chroma":
        state.retriever = ChromaRetriever()
    else:
        raise ValueError("Unsupported VECTOR_BACKEND")
    state.redis = Redis.from_url(redis_url, socket_connect_timeout=2, socket_timeout=2)
    state.quota_key = "bioshield:advisory:" + hashlib.sha256(state.token).hexdigest()
    state.slots = threading.BoundedSemaphore(WORKERS)
    state.local = threading.local()
    state.sessions = []
    try:
        with ThreadPoolExecutor(max_workers=WORKERS) as state.pool:
            yield
    finally:
        for session in state.sessions:
            session.close()
        if backend == "qdrant":
            state.retriever.client.close()
        await state.redis.aclose()


app = FastAPI(lifespan=lifespan)


@app.get("/healthz")
async def health():
    return {"status": "alive"}


@app.get("/readyz")
async def readiness(response: Response):
    state = app.state
    model_ready, count, ping = await asyncio.gather(
        asyncio.to_thread(initialize_embeddings, state),
        asyncio.to_thread(state.retriever.indexed_count), state.redis.ping(),
        return_exceptions=True,
    )
    count = count if isinstance(count, int) else 0
    ready = count > 0 and ping is True and model_ready is True
    response.status_code = 200 if ready else 503
    return {
        "ready": ready, "indexed_chunks": count, "rate_limiter_ready": ping is True,
        "embedding_ready": model_ready is True, "provider": config.LLM_PROVIDER,
        "min_similarity": config.MIN_COSINE_SIMILARITY,
        "default_threshold": config.cosine_complement(config.MIN_COSINE_SIMILARITY),
        "model": config.GROQ_MODEL if config.LLM_PROVIDER == "groq" else config.OLLAMA_MODEL,
    }


def _prepare_worker(state, deadline):
    if state.model is None or state.retriever.indexed_count() <= 0:
        raise RuntimeError("Retrieval unavailable")
    if not hasattr(state.local, "session"):
        state.local.session = requests.Session()
        state.sessions.append(state.local.session)
    provider = get_llm_provider()
    provider.transport = InferenceTransport(state.local.session, deadline)
    return provider


def _to_advisory_response(result) -> AdvisoryResponse:
    passages = [
        Passage.model_validate(item, from_attributes=True)
        for item in result.retrieved_evidence
    ]
    extra = {"steps": result.steps} if getattr(result, "steps", 0) else {}
    return AdvisoryResponse(**result.data, retrieved_evidence=passages, **extra)


def run_advisory(state, body, deadline):
    try:
        provider = _prepare_worker(state, deadline)
        result = answer_query(
            **body.model_dump(exclude={"threshold", "min_similarity"}),
            min_similarity=body.effective_minimum, retriever=state.retriever, llm=provider,
        )
        return _to_advisory_response(result)
    finally:
        state.slots.release()


def run_agent_advisory(state, body, deadline):
    try:
        provider = _prepare_worker(state, deadline)
        parts = [p for p in (body.crop, body.problem, body.preference) if p]
        full_query = f"{' '.join(parts)}: {body.query}" if parts else body.query
        result = agent_loop(
            full_query,
            retriever=state.retriever,
            llm=provider,
            min_similarity=body.effective_minimum,
        )
        return _to_advisory_response(result)
    finally:
        state.slots.release()


async def _dispatch_advisory(worker_fn, body: AdvisoryRequest, credential: HTTPAuthorizationCredentials | None):
    state = app.state
    if credential is None or not secrets.compare_digest(credential.credentials.encode(), state.token):
        raise HTTPException(401, "Invalid bearer credential", headers={"WWW-Authenticate": "Bearer"})
    deadline = time.monotonic() + REQUEST_SECONDS
    try:
        async with asyncio.timeout(REQUEST_SECONDS):
            delay = await state.redis.eval(LIMIT_SCRIPT, 1, state.quota_key, uuid4().hex)
            if delay:
                raise HTTPException(429, "Rate limit reached", headers={"Retry-After": str(delay)})
            if not state.slots.acquire(blocking=False):
                raise HTTPException(503, "All inference workers are busy")
            future = asyncio.get_running_loop().run_in_executor(
                state.pool, worker_fn, state, body, deadline
            )
            # The worker owns its slot until it exits, including after client timeout.
            try:
                return await asyncio.shield(future)
            except asyncio.CancelledError:
                future.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
                raise
    except TimeoutError:
        raise HTTPException(504, "Advisory deadline exceeded")
    except RedisError:
        raise HTTPException(503, "Rate limiter unavailable")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(503, "Advisory service unavailable")


@app.post("/v1/advisory", response_model=AdvisoryResponse, response_model_exclude_unset=True)
async def advisory(body: AdvisoryRequest, credential: HTTPAuthorizationCredentials | None = Depends(bearer)):
    return await _dispatch_advisory(run_advisory, body, credential)


@app.post("/v1/agent-advisory", response_model=AdvisoryResponse, response_model_exclude_unset=True)
async def agent_advisory(body: AdvisoryRequest, credential: HTTPAuthorizationCredentials | None = Depends(bearer)):
    return await _dispatch_advisory(run_agent_advisory, body, credential)
