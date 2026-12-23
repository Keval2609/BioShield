import os
from unittest.mock import Mock

import pytest
from qdrant_client import QdrantClient, models

from src import publish_index as publisher
from src import qdrant_store
from src.chunking import Chunk
from src.document_catalog import CORE_DOCUMENTS
from src.qdrant_store import LIVE_ALIAS, QdrantRetriever
from src.retriever import ChromaRetriever
from src.rag_pipeline import extract_verified_sources


def test_publication_lifecycle(monkeypatch):
    client = QdrantClient(":memory:")
    chunks = {name: Chunk(name, dict(meta, page=1, section="Test"))
              for name, meta in CORE_DOCUMENTS.items()}
    monkeypatch.setattr(publisher, "collect_chunks", lambda _: chunks)
    monkeypatch.setattr(publisher, "embed_texts", lambda texts: [[1., 0.] for _ in texts])
    monkeypatch.setattr(qdrant_store, "embed_query", lambda q: [1., 0.] if q == publisher.SMOKE_QUERY else [0., 1.])
    publisher.publish(client)
    first = publisher.aliases(client)[LIVE_ALIAS]
    first_ids = {point.id for point in client.scroll(first)[0]}
    foreign = publisher.PREFIX + "unrelated"
    client.create_collection(foreign, vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    with monkeypatch.context() as patch:
        patch.setattr(publisher, "validate", Mock(side_effect=ValueError("invalid candidate")))
        with pytest.raises(ValueError, match="invalid candidate"):
            publisher.publish(client)
    assert publisher.aliases(client) == {LIVE_ALIAS: first}
    publisher.publish(client)
    second = publisher.aliases(client)[LIVE_ALIAS]
    with monkeypatch.context() as patch:
        patch.setattr(client, "delete_collection", Mock(return_value=False))
        with pytest.raises(RuntimeError, match="Could not prune"):
            publisher.publish(client)
    # The promotion completed before cleanup failed. Retrying cleanup is safe.
    publisher.prune(client)
    current = publisher.aliases(client)
    assert first_ids == {point.id for point in client.scroll(second)[0]}
    assert set(current.values()) | {foreign} == {row.name for row in client.get_collections().collections}
    assert current[publisher.PREVIOUS] == second
    assert not client.collection_exists(first)
    publisher.switch(client, second, current)
    assert publisher.aliases(client) == {LIVE_ALIAS: second, publisher.PREVIOUS: current[LIVE_ALIAS]}


def test_filter_applied_before_top_k(monkeypatch):
    client = QdrantClient(":memory:")
    client.create_collection("test", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    for i, (approach, vector) in enumerate([("conventional", [1., 0.]), ("natural_farming", [.8, .6])]):
        client.upsert("test", [models.PointStruct(id=i, vector=vector,
            payload={"text": approach, "metadata": {"farming_approach": approach}})])
    monkeypatch.setattr(qdrant_store, "embed_query", lambda _: [1., 0.])
    retriever = QdrantRetriever(client, "test")
    natural = retriever.retrieve("query", top_k=1).evidence[0]
    assert natural.text == "natural_farming"
    assert natural.similarity_score == pytest.approx(.8)
    assert natural.distance == pytest.approx(.2)
    assert retriever.retrieve("query", top_k=1, preference="conventional").evidence[0].text == "conventional"


def test_cosine_gate_near_cutoff(monkeypatch):
    client = QdrantClient(":memory:")
    client.create_collection("edge", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE))
    for page, similarity in enumerate((.651, .649), start=1):
        point = models.PointStruct(id=page, vector=[similarity, (1 - similarity ** 2) ** .5],
                                   payload={"text": "passage", "metadata": {"page": page}})
        client.upsert("edge", [point])
    monkeypatch.setattr(qdrant_store, "embed_query", lambda _: [1., 0.])
    retriever = QdrantRetriever(client, "edge")
    for exact in (False, True):
        result = retriever.retrieve("query", preference="conventional", exact=exact)
        assert [item.page for item in result.filtered(.65)] == [1]


def test_core_index_parity(tmp_path):
    chroma = ChromaRetriever()
    if not chroma.indexed_count():
        from src.ingest import ingest_documents
        ingest_documents(persist_dir=tmp_path / "chroma")
        chroma = ChromaRetriever(persist_directory=str(tmp_path / "chroma"))
    # The workflow starts a disposable server for this test on the runner.
    if os.getenv("BIOSHIELD_CI_QDRANT") == "1":
        client = QdrantClient(url="http://127.0.0.1:6333")
    else:
        client = QdrantClient(":memory:")
    publisher.publish(client)
    retriever = QdrantRetriever(client, LIVE_ALIAS)
    assert retriever.indexed_count() == chroma.indexed_count()
    for query in (publisher.SMOKE_QUERY, "Cotton: How to manage bollworms and aphids using botanical extracts in Cotton?",
                  "Quantum chromodynamics gluon plasma hadronization"):
        reference = chroma.retrieve(query).filtered(.65)
        normal = retriever.retrieve(query)
        exact = retriever.retrieve(query, exact=True)
        distances = {mode: [e.distance for e in result.evidence]
                     for mode, result in (("normal", normal), ("exact", exact))}
        for result in (exact, normal):
            evidence = result.filtered(.65)
            assert bool(reference) == bool(evidence), (query, distances)
            assert extract_verified_sources(reference) == extract_verified_sources(evidence), (query, distances)
