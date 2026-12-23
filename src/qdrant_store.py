"""Qdrant serving client for the BioShield collection alias."""

import os

from qdrant_client import QdrantClient, models

from src import config
from src.embeddings import embed_query
from src.retriever import Evidence, RetrievalResult

LIVE_ALIAS = "bioshield_advisory"


def connect(key_name: str) -> QdrantClient:
    url = os.environ["QDRANT_URL"].strip()
    key = os.environ[key_name].strip()
    if not url.startswith("https://") or not key:
        raise ValueError(f"Configure an HTTPS QDRANT_URL and {key_name}")
    return QdrantClient(url=url, api_key=key, timeout=15)


def matches(field, value):
    return models.Filter(must=[
        models.FieldCondition(key=field, match=models.MatchValue(value=value))
    ])


class QdrantRetriever:
    def __init__(self, client, collection):
        self.client = client
        self.collection = collection

    def indexed_count(self):
        return self.client.count(self.collection, exact=True).count

    def retrieve(self, query, top_k=None, preference="", *, exact=False):
        query_filter = None
        if preference.lower() != "conventional":
            query_filter = matches("metadata.farming_approach", "natural_farming")
        points = self.client.query_points(
            self.collection, query=embed_query(query),
            query_filter=query_filter,
            limit=config.TOP_K if top_k is None else top_k,
            search_params=models.SearchParams(exact=exact),
            with_payload=True, with_vectors=False,
        ).points
        evidence = [
            Evidence(point.payload["text"], point.payload["metadata"], similarity_score=point.score)
            for point in points if point.score is not None and -1 <= point.score <= 1
        ]
        return RetrievalResult(RetrievalResult(evidence).prioritized())
