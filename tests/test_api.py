import threading
import time
from unittest.mock import Mock

import fakeredis
import pytest
from fastapi.testclient import TestClient

from src import api
from src.llm import InferenceTransport, InferenceUnavailable
from src.retriever import Evidence, RetrievalResult


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("ADVISORY_API_TOKEN", "test-token")
    monkeypatch.setenv("REDIS_URL", "redis://unused")
    monkeypatch.setattr(api.config, "LLM_PROVIDER", "ollama")
    monkeypatch.setattr(api, "_get_model", Mock())
    index = Mock()
    index.indexed_count.return_value = 2
    index.retrieve.return_value = RetrievalResult()
    monkeypatch.setattr(api, "ChromaRetriever", lambda: index)
    server = fakeredis.FakeServer()
    monkeypatch.setattr(api.Redis, "from_url", lambda *a, **kw: fakeredis.FakeAsyncRedis(server=server))
    return index, server


def post(client, **fields):
    return client.post("/v1/advisory", json={"query": "field question", **fields},
                       headers={"Authorization": "Bearer test-token"})


@pytest.mark.parametrize("key", ["ADVISORY_API_TOKEN", "REDIS_URL", "GROQ_API_KEY", "GROQ_MODEL"])
def test_invalid_startup(service, monkeypatch, key):
    if key.startswith("GROQ"):
        monkeypatch.setattr(api.config, "LLM_PROVIDER", "groq")
        monkeypatch.setattr(api.config, "GROQ_MODEL", "test")
        monkeypatch.setattr(api.config, key, " ")
    else:
        monkeypatch.setenv(key, " ")
    with pytest.raises(ValueError, match=key), TestClient(api.app):
        pass


def test_contract_and_readiness(service, monkeypatch):
    index, server = service
    with TestClient(api.app) as client:
        assert client.get("/readyz").json()["indexed_chunks"] == 2
        assert client.post("/v1/advisory", json={"query": "test"}).status_code == 401
        assert post(client, threshold=3).status_code == 422
        assert post(client, query=" ").status_code == 422
        assert post(client).json()["status"] == "INSUFFICIENT_EVIDENCE"
        index.retrieve.return_value = RetrievalResult([Evidence("passage", {"page": 3}, 0.18)])
        provider = Mock()
        provider.generate.return_value = '{"possible_issue":"symptoms"}'
        monkeypatch.setattr(api, "get_llm_provider", lambda: provider)
        result = post(client, crop="cotton", problem="spots", preference="Natural farming").json()
        index.retrieve.assert_called_with("cotton spots: field question", preference="Natural farming")
        assert result["status"] == "SUCCESS"
        assert result["sources"][0]["page"] == 3
        assert result["retrieved_evidence"][0]["similarity_score"] == 0.82
        assert result["retrieved_evidence"][0]["distance"] == 0.18
        assert result["retrieved_evidence"][0]["metadata"] == {"page": 3}
        index.indexed_count.return_value = 0
        assert client.get("/readyz").status_code == post(client).status_code == 503
        index.indexed_count.return_value = 1
        assert client.get("/readyz").status_code == 200
        server.connected = False
        assert client.get("/readyz").status_code == post(client).status_code == 503
        assert client.get("/healthz").status_code == 200


def test_worker_reuses_http_session(service, monkeypatch):
    monkeypatch.setattr(api, "WORKERS", 1)
    session = Mock()
    factory = Mock(return_value=session)
    monkeypatch.setattr(api.requests, "Session", factory)
    with TestClient(api.app) as client:
        assert post(client).status_code == post(client).status_code == 200
    factory.assert_called_once_with()
    session.close.assert_called_once_with()


def test_model_readiness_recovers(service, monkeypatch):
    loader = Mock(side_effect=[RuntimeError("private model path"), RuntimeError("private model path"), object()])
    monkeypatch.setattr(api, "_get_model", loader)
    with TestClient(api.app) as client:
        assert client.get("/healthz").status_code == 200
        assert post(client).status_code == 503
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json()["embedding_ready"] is False
        assert "private" not in response.text
        assert client.get("/readyz").status_code == 200


def test_quota_shared_by_independent_lifespans(service):
    for _ in range(2):
        with TestClient(api.app) as client:
            for _ in range(15):
                assert post(client).status_code == 200
    with TestClient(api.app) as client:
        response = post(client)
        assert response.status_code == 429
        assert 1 <= int(response.headers["Retry-After"]) <= 60


def test_timed_out_worker_holds_slot(service, monkeypatch):
    index, _ = service
    release = threading.Event()
    monkeypatch.setattr(api, "WORKERS", 1)
    monkeypatch.setattr(api, "REQUEST_SECONDS", 0.15)
    index.retrieve.side_effect = lambda *a, **kw: (release.wait(5), RetrievalResult())[1]
    with TestClient(api.app) as client:
        try:
            assert post(client).status_code == 504
            assert post(client).status_code == 503
        finally:
            release.set()
        for _ in range(20):
            if post(client).status_code == 200:
                break
            time.sleep(0.01)
        else:
            pytest.fail("Worker slot was not released")


@pytest.mark.parametrize("status", [429, 502, 503])
def test_transient_retry_with_remaining_budget(status):
    session = Mock()
    session.post.side_effect = [Mock(status_code=status, headers={"Retry-After": "0"}),
                                Mock(status_code=200)]
    transport = InferenceTransport(session, time.monotonic() + 10)
    assert transport.post("url", timeout=120).status_code == 200
    assert session.post.call_count == 2
    assert all(0 < call.kwargs["timeout"].total <= 10 for call in session.post.call_args_list)


def test_retry_skips_delay_exceeding_budget():
    session = Mock()
    session.post.return_value = Mock(status_code=503, headers={"Retry-After": "60"})
    with pytest.raises(InferenceUnavailable):
        InferenceTransport(session, time.monotonic() + 60).post("url", timeout=120)
    assert session.post.call_count == 1
    assert session.post.call_args.kwargs["timeout"].total <= 45

def test_qdrant_startup_without_local_index_or_pdfs(service, monkeypatch, tmp_path):
    from qdrant_client import QdrantClient, models
    from src import qdrant_store

    client = QdrantClient(":memory:")
    client.create_collection(qdrant_store.LIVE_ALIAS, vectors_config=models.VectorParams(
        size=2, distance=models.Distance.COSINE))
    client.upsert(qdrant_store.LIVE_ALIAS, [models.PointStruct(
        id=1, vector=[1., 0.], payload={"text": "A passage", "metadata": {"farming_approach": "natural_farming"}})])
    monkeypatch.setenv("VECTOR_BACKEND", "qdrant")
    monkeypatch.setattr(qdrant_store, "connect", lambda key: client)
    monkeypatch.setattr(qdrant_store, "embed_query", lambda _: [0., 1.])
    monkeypatch.setattr(api.config, "CHROMA_PERSIST_DIR", tmp_path / "empty-index")
    monkeypatch.setattr(api.config, "CORE_RESOURCES_DIR", tmp_path / "absent-pdfs")
    with TestClient(api.app) as http:
        assert http.get("/readyz").json()["indexed_chunks"] == 1
        assert post(http).json()["status"] == "INSUFFICIENT_EVIDENCE"
    assert list(tmp_path.iterdir()) == []


def test_agent_advisory_endpoint(service, monkeypatch):
    index, _ = service
    index.retrieve.return_value = RetrievalResult([
        Evidence(
            "Apply Jeevamrutha @ 500 L/ha.",
            {"document_id": "gujarat_natural_farming_science_univ", "document_title": "Gujarat Manual", "page": 18, "section": "Soil"},
            0.20,
        )
    ])
    provider = Mock()
    provider.generate_with_tools.side_effect = [
        {
            "content": None,
            "tool_calls": [{"id": "call_1", "name": "filter_sources_by_metadata", "arguments": '{"region": "Gujarat"}'}],
        },
        {
            "content": None,
            "tool_calls": [{"id": "call_2", "name": "search_knowledge_base", "arguments": '{"query": "Jeevamrutha", "document_id": "gujarat_natural_farming_science_univ"}'}],
        },
        {
            "content": '{"possible_issue": "Soil depletion", "evidence_based_practices": ["Apply Jeevamrutha"], "why_relevant": "Microbial boost", "precautions": ["Use fresh"]}',
            "tool_calls": [],
        },
    ]
    monkeypatch.setattr(api, "get_llm_provider", lambda: provider)

    with TestClient(api.app) as client:
        resp = client.post(
            "/v1/agent-advisory",
            json={"query": "Gujarat soil enrichment"},
            headers={"Authorization": "Bearer test-token"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "SUCCESS"
        assert body["steps"] == 3
        assert body["sources"] == [{"title": "Gujarat Manual", "page": 18, "section": "Soil"}]
        assert isinstance(provider.transport, InferenceTransport)


def test_server_minimum_for_both_advisory_routes(service, monkeypatch):
    monkeypatch.setattr(api.config, "MIN_COSINE_SIMILARITY", 0.7)
    with TestClient(api.app) as client:
        health = client.get("/readyz").json()
        assert health["min_similarity"] == 0.7 and health["default_threshold"] == 0.3
        for route in ("/v1/advisory", "/v1/agent-advisory"):
            for fields in ({"threshold": 2}, {"min_similarity": 0.69},
                           {"threshold": 0.2, "min_similarity": 0.8}):
                response = client.post(route, json={"query": "test", **fields},
                                       headers={"Authorization": "Bearer test-token"})
                assert response.status_code == 422
    assert api.AdvisoryRequest(query="test", threshold=0.2).effective_minimum == 0.8
    assert api.AdvisoryRequest(query="test", min_similarity=0.8).effective_minimum == 0.8
