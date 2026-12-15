"""Custom DeepEval judge LLM wrappers supporting Groq, NVIDIA NIM, and Ollama."""

import asyncio
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional, Type, Union

import requests

from src import config
from src.llm import OllamaProvider

try:
    from deepeval.models.base_model import DeepEvalBaseLLM
except ImportError:  # pragma: no cover - allows offline/skip-deepeval usage without deepeval installed
    class DeepEvalBaseLLM:  # type: ignore[no-redef]
        def __init__(self, model: Optional[str] = None, *args: Any, **kwargs: Any):
            self.model_name = model

        def load_model(self, *args: Any, **kwargs: Any) -> Any:
            return self.model_name


logger = logging.getLogger("bioshield.eval_judge")

DEFAULT_JUDGE_PROVIDER = "groq"
DEFAULT_GROQ_JUDGE_MODEL = "openai/gpt-oss-120b"
DEFAULT_GROQ_SECONDARY_JUDGE_MODEL = "openai/gpt-oss-20b"
DEFAULT_NVIDIA_JUDGE_MODEL = "google/gemma-3-12b-it"

GROQ_CHAT_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
NVIDIA_CHAT_ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"


def _extract_json_object(raw_text: str) -> str:
    """Strip markdown code fences and isolate the JSON object from judge output."""
    cleaned = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned, re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    first = cleaned.find("{")
    last = cleaned.rfind("}")
    if first != -1 and last != -1 and last > first:
        return cleaned[first : last + 1]
    return cleaned


def _parse_retry_delay(error_text: str, attempt: int, base_delay: float, max_delay: float) -> float:
    """Extract server-suggested retry delay if present, otherwise use exponential backoff."""
    match = re.search(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", error_text, re.IGNORECASE)
    if match:
        val = float(match.group(1))
        unit = match.group(2).lower()
        seconds = val / 1000.0 if unit == "ms" else val
        return min(max_delay, max(1.0, seconds + 0.5))
    return min(max_delay, base_delay * (2 ** attempt))


def _is_retryable_error(exc: Exception) -> bool:
    """Return True for HTTP 429 rate-limit, transient 5xx/timeout, or truncated JSON."""
    if isinstance(exc, json.JSONDecodeError):
        return True
    msg = str(exc).lower()
    return any(
        token in msg
        for token in (
            "429",
            "rate limit",
            "too many requests",
            "502",
            "503",
            "timed out",
            "json_invalid",
            "eof while parsing",
            "empty response",
        )
    )


class _OpenAICompatibleJudgeClient:
    """OpenAI-compatible REST chat client for DeepEval judging (Groq / NVIDIA NIM)."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        model: str,
        env_var_name: str,
        timeout: int = 60,
        max_tokens: int = 4096,
    ):
        self.endpoint = endpoint
        self.api_key = api_key
        self.model = model
        self.env_var_name = env_var_name
        self.timeout = timeout
        self.max_tokens = max_tokens
        self._session = requests.Session()

    def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.0,
    ) -> str:
        if not self.api_key:
            raise ValueError(f"{self.env_var_name} is not set.")

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }

        resp = self._session.post(
            self.endpoint,
            json=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            timeout=self.timeout,
        )
        if resp.status_code != 200:
            retry_after = resp.headers.get("Retry-After")
            hint = f" (try again in {retry_after}s)" if retry_after else ""
            raise RuntimeError(f"Judge API returned HTTP {resp.status_code}{hint}: {resp.text}")
        choices = resp.json().get("choices", [])
        if not choices:
            raise RuntimeError("No completion choices returned by judge endpoint.")
        content = choices[0].get("message", {}).get("content") or ""
        text = str(content).strip()
        if not text:
            raise RuntimeError("Judge endpoint returned empty response content.")
        return text


class BioShieldJudgeLLM(DeepEvalBaseLLM):
    """DeepEvalBaseLLM adapter backed by Groq, NVIDIA NIM, or Ollama with retry/backoff."""

    def __init__(
        self,
        provider: str,
        model_name: str,
        max_retries: int = 6,
        base_delay: float = 5.0,
        max_delay: float = 65.0,
        min_interval_seconds: Optional[float] = None,
    ):
        self.provider_name = provider.lower()
        self.model_name = model_name
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        if min_interval_seconds is not None:
            self.min_interval_seconds = min_interval_seconds
        else:
            env_interval = os.environ.get("EVAL_JUDGE_MIN_INTERVAL")
            if env_interval is not None and env_interval.strip() != "":
                self.min_interval_seconds = float(env_interval)
            else:
                self.min_interval_seconds = 1.8 if self.provider_name == "nvidia" else 0.0
        self._last_call_ts: Optional[float] = None
        self._client: Any = None
        super().__init__(model_name)

    def _pace_request(self) -> None:
        """Enforce minimum spacing between judge calls to stay under provider RPM limits."""
        if self.min_interval_seconds <= 0:
            return
        now = time.monotonic()
        if self._last_call_ts is not None:
            elapsed = now - self._last_call_ts
            if elapsed < self.min_interval_seconds:
                time.sleep(self.min_interval_seconds - elapsed)
        self._last_call_ts = time.monotonic()

    def load_model(self) -> Any:
        if self._client is None:
            if self.provider_name == "groq":
                self._client = _OpenAICompatibleJudgeClient(
                    endpoint=GROQ_CHAT_ENDPOINT,
                    api_key=config.GROQ_API_KEY,
                    model=self.model_name,
                    env_var_name="GROQ_API_KEY",
                    timeout=60,
                    max_tokens=8192,
                )
            elif self.provider_name == "nvidia":
                self._client = _OpenAICompatibleJudgeClient(
                    endpoint=NVIDIA_CHAT_ENDPOINT,
                    api_key=config.get_config_val("NVIDIA_API_KEY", ""),
                    model=self.model_name,
                    env_var_name="NVIDIA_API_KEY",
                    timeout=60,
                    max_tokens=4096,
                )
            elif self.provider_name == "ollama":
                self._client = OllamaProvider(
                    base_url=config.OLLAMA_BASE_URL,
                    model=self.model_name,
                    timeout=120,
                )
            else:
                raise ValueError(f"Unsupported judge provider: {self.provider_name}")
        return self._client

    def generate(
        self,
        prompt: str,
        schema: Optional[Type[Any]] = None,
    ) -> Union[str, Any]:
        client = self.load_model()
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            messages.insert(
                0,
                {
                    "role": "system",
                    "content": "Respond ONLY with a valid JSON object matching the requested schema.",
                },
            )

        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                self._pace_request()
                raw = client.generate(messages, temperature=0.0)
                if schema is None:
                    return raw

                json_str = _extract_json_object(raw)
                if hasattr(schema, "model_validate_json"):
                    return schema.model_validate_json(json_str)
                return schema(**json.loads(json_str))
            except Exception as exc:
                last_exc = exc
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                delay = _parse_retry_delay(str(exc), attempt, self.base_delay, self.max_delay)
                logger.warning(
                    "Judge %s hit retryable error (%s). Retrying in %.1fs (%d/%d)...",
                    self.get_model_name(),
                    exc,
                    delay,
                    attempt + 1,
                    self.max_retries,
                )
                time.sleep(delay)
        raise last_exc  # pragma: no cover

    async def a_generate(
        self,
        prompt: str,
        schema: Optional[Type[Any]] = None,
    ) -> Union[str, Any]:
        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self) -> str:
        return f"{self.provider_name}/{self.model_name}"


def get_judge_llm(
    provider: Optional[str] = None,
    model_name: Optional[str] = None,
) -> Union[BioShieldJudgeLLM, str]:
    """Return a configured DeepEval judge model."""
    eff_provider = (provider or os.environ.get("EVAL_JUDGE_PROVIDER") or DEFAULT_JUDGE_PROVIDER).lower()
    if eff_provider == "openai":
        return model_name or os.environ.get("EVAL_JUDGE_MODEL") or "gpt-4o-mini"

    if eff_provider == "nvidia":
        eff_model = model_name or os.environ.get("EVAL_JUDGE_MODEL") or DEFAULT_NVIDIA_JUDGE_MODEL
    elif eff_provider == "ollama":
        eff_model = model_name or os.environ.get("EVAL_JUDGE_MODEL") or config.OLLAMA_MODEL
    else:
        eff_model = model_name or os.environ.get("EVAL_JUDGE_MODEL") or DEFAULT_GROQ_JUDGE_MODEL

    return BioShieldJudgeLLM(provider=eff_provider, model_name=eff_model)
