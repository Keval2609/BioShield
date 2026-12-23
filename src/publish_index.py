"""Build, verify and promote the advisory index under a serialized workflow."""

import argparse
from collections import Counter
import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from qdrant_client import models

from src import config
from src.document_catalog import CORE_DOCUMENTS
from src.embeddings import embed_texts
from src.ingest import collect_chunks
from src.qdrant_store import LIVE_ALIAS, QdrantRetriever, connect, matches

PREVIOUS = LIVE_ALIAS + "_previous"
PREFIX = LIVE_ALIAS + "_build_"
OWNER = "bioshield/publish-index"
SMOKE_QUERY = "What natural farming practices can help manage sucking pests?"


def aliases(client):
    return {row.alias_name: row.collection_name for row in client.get_aliases().aliases}


def switch(client, target, current):
    actions = [models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=name))
               for name in (LIVE_ALIAS, PREVIOUS) if name in current]
    destinations = {LIVE_ALIAS: target}
    if LIVE_ALIAS in current:
        destinations[PREVIOUS] = current[LIVE_ALIAS]
    for name, collection in destinations.items():
        actions.append(models.CreateAliasOperation(create_alias=models.CreateAlias(
            alias_name=name, collection_name=collection)))
    if not client.update_collection_aliases(actions):
        raise RuntimeError("Alias update failed")


def validate(client, collection, chunks):
    deadline = time.monotonic() + 120
    while client.get_collection(collection).status != models.CollectionStatus.GREEN:
        if time.monotonic() >= deadline:
            raise RuntimeError("Candidate collection did not become healthy")
        time.sleep(2)
    retriever = QdrantRetriever(client, collection)
    if retriever.indexed_count() != len(chunks):
        raise ValueError("Candidate point count mismatch")
    counts = Counter(chunk.metadata["document_id"] for chunk in chunks.values())
    for meta in CORE_DOCUMENTS.values():
        doc = meta["document_id"]
        count = client.count(collection, count_filter=matches("metadata.document_id", doc), exact=True).count
        if not count or count != counts[doc]:
            raise ValueError(f"Candidate coverage mismatch for {doc}")
    smoke_cases = [(SMOKE_QUERY, True), ("Quantum chromodynamics gluon plasma hadronization", False)]
    for query, expected in smoke_cases:
        for exact in (False, True):
            result = retriever.retrieve(query, exact=exact)
            if result.has_sufficient_evidence(config.MIN_COSINE_SIMILARITY) != expected:
                raise ValueError(f"Candidate smoke query failed (exact={exact}): {query}")


def prune(client):
    protected = set(aliases(client).values())
    for row in client.get_collections().collections:
        if row.name.startswith(PREFIX) and row.name not in protected:
            metadata = client.get_collection(row.name).config.metadata or {}
            if metadata.get("owner") == OWNER and not client.delete_collection(row.name):
                raise RuntimeError(f"Could not prune {row.name}")


def publish(client):
    chunks = collect_chunks(config.CORE_RESOURCES_DIR)
    collection = PREFIX + uuid4().hex
    items = list(chunks.items())
    for offset in range(0, len(items), 64):
        batch = items[offset:offset + 64]
        vectors = embed_texts([chunk.text for _, chunk in batch])
        if offset == 0:
            client.create_collection(collection, metadata={"owner": OWNER},
                vectors_config=models.VectorParams(size=len(vectors[0]), distance=models.Distance.COSINE))
            for field in ("metadata.document_id", "metadata.farming_approach"):
                client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD, wait=True)
        points = [models.PointStruct(id=str(uuid5(NAMESPACE_URL, "bioshield/" + key)), vector=vector,
                                     payload={"text": chunk.text, "metadata": chunk.metadata})
                  for (key, chunk), vector in zip(batch, vectors, strict=True)]
        client.upsert(collection, points, wait=True)
    validate(client, collection, chunks)
    switch(client, collection, aliases(client))
    print(f"Promoted {collection} with {len(items)} points", flush=True)
    prune(client)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollback", action="store_true")
    args = parser.parse_args()
    client = connect("QDRANT_PUBLISH_KEY")
    try:
        if args.rollback:
            current = aliases(client)
            switch(client, current[PREVIOUS], current)
        else:
            publish(client)
    finally:
        client.close()


if __name__ == "__main__":
    main()
