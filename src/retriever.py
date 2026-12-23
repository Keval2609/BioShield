"""Retriever module for semantic search in ChromaDB with natural farming prioritization."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from src import config
from src.embeddings import embed_query


@dataclass(init=False)
class Evidence:
    """A passage scored by raw cosine similarity, with legacy distance access."""
    text: str
    metadata: Dict[str, Any]
    similarity_score: float

    def __init__(self, text, metadata=None, distance=None, *, similarity_score=None):
        if distance is None and similarity_score is None:
            raise ValueError("Evidence requires a score")
        self.text = text
        self.metadata = metadata if metadata is not None else {}
        if distance is not None:
            if similarity_score is not None:
                raise ValueError("Specify only one evidence score")
            similarity_score = config.cosine_complement(distance)
        self.similarity_score = config.checked_similarity(similarity_score)

    @property
    def distance(self) -> float:
        return config.cosine_complement(self.similarity_score)

    @property
    def document_id(self) -> str:
        return str(self.metadata.get("document_id", ""))

    @property
    def document_title(self) -> str:
        return str(self.metadata.get("document_title", self.metadata.get("title", "Unknown Source")))

    @property
    def source_file(self) -> str:
        return str(self.metadata.get("source_file", self.metadata.get("filename", "")))

    @property
    def page(self) -> int:
        try:
            return int(self.metadata.get("page", 1))
        except (ValueError, TypeError):
            return 1

    @property
    def section(self) -> str:
        return str(self.metadata.get("section", "General Advisory"))

    @property
    def source_type(self) -> str:
        return str(self.metadata.get("source_type", ""))

    @property
    def farming_approach(self) -> str:
        return str(self.metadata.get("farming_approach", "natural_farming"))

    @property
    def region(self) -> str:
        return str(self.metadata.get("region", "India"))

    @property
    def topic(self) -> str:
        return str(self.metadata.get("topic", ""))


@dataclass
class RetrievalResult:
    """Holds a collection of retrieved evidence items with filtering and priority ranking."""
    evidence: List[Evidence] = field(default_factory=list)

    def filtered(self, min_similarity: float) -> List[Evidence]:
        """Filter evidence items where similarity meets the minimum."""
        return [item for item in self.evidence if item.similarity_score >= min_similarity]

    def has_sufficient_evidence(self, min_similarity: float) -> bool:
        """Check if at least one evidence item satisfies the similarity cutoff."""
        return len(self.filtered(min_similarity)) > 0

    def get_status(self, min_similarity: float) -> str:
        """Return status string: 'SUFFICIENT' or 'INSUFFICIENT_EVIDENCE'."""
        return "SUFFICIENT" if self.has_sufficient_evidence(min_similarity) else "INSUFFICIENT_EVIDENCE"

    def prioritized(self) -> List[Evidence]:
        """Sort evidence items giving priority to natural farming practices over conventional/IPM."""
        def rank(e: Evidence) -> tuple:
            approach_score = 0 if e.farming_approach == "natural_farming" else 1
            
            topic = e.topic.lower()
            topic_score = 99
            if "biological" in topic:
                topic_score = 1
            elif "cultural" in topic or "preventive" in topic:
                topic_score = 2
            elif "mechanical" in topic or "physical" in topic:
                topic_score = 3
            elif "ecological" in topic:
                topic_score = 4
            elif "botanical" in topic:
                topic_score = 5
            elif "organic" in topic or "ipm" in topic:
                topic_score = 6
                
            return (approach_score, topic_score, -e.similarity_score)
            
        return sorted(self.evidence, key=rank)

    def get_sources(self, min_similarity: Optional[float] = None) -> List[Dict[str, Any]]:
        """Return unique source citations for the evidence."""
        items = self.filtered(min_similarity) if min_similarity is not None else self.evidence
        seen = set()
        sources = []
        for item in items:
            key = (item.document_title, item.page)
            if key not in seen:
                seen.add(key)
                sources.append({
                    "document_title": item.document_title,
                    "source_file": item.source_file,
                    "page": item.page,
                    "section": item.section,
                    "farming_approach": item.farming_approach,
                    "similarity_score": item.similarity_score,
                })
        return sources


def has_sufficient_evidence(result: RetrievalResult, min_similarity: float) -> bool:
    """Determine whether the retrieval result contains at least one evidence item meeting the min_similarity."""
    if not result or not result.evidence:
        return False
    return result.has_sufficient_evidence(min_similarity)


class ChromaRetriever:
    """Retrieves relevant agricultural documents from local ChromaDB."""

    def __init__(
        self,
        persist_directory: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model_name: Optional[str] = None,
    ):
        self.persist_dir = persist_directory or str(config.CHROMA_PERSIST_DIR)
        self.collection_name = collection_name or config.CHROMA_COLLECTION_NAME
        self.embedding_model_name = embedding_model_name
        self._client = None
        self._collection = None

    def _get_client(self):
        if self._client is None:
            import chromadb
            from chromadb.config import Settings

            self._client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=Settings(anonymized_telemetry=False),
            )
        return self._client

    def _get_collection(self):
        if self._collection is None:
            try:
                client = self._get_client()
                self._collection = client.get_collection(name=self.collection_name)
            except Exception:
                # Collection may not be initialized yet if ingest has not run
                return None
        return self._collection

    def indexed_count(self) -> int:
        collection = self._get_collection()
        return collection.count() if collection is not None else 0

    def retrieve(self, query: str, top_k: Optional[int] = None, preference: str = "") -> RetrievalResult:
        """Embed the query and retrieve top_k evidence items from ChromaDB."""
        k = top_k if top_k is not None else config.TOP_K
        collection = self._get_collection()

        if collection is None or collection.count() == 0:
            return RetrievalResult(evidence=[])

        query_embedding = embed_query(query, self.embedding_model_name)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=min(k, collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        evidence_items: List[Evidence] = []
        if results and "documents" in results and results["documents"]:
            docs = results["documents"][0]
            metas = results.get("metadatas", [[]])[0] if results.get("metadatas") else []
            dists = results.get("distances", [[]])[0] if results.get("distances") else []

            for i, doc in enumerate(docs):
                meta = metas[i] if i < len(metas) and metas[i] is not None else {}
                if not dists or i >= len(dists):
                    continue
                dist = dists[i]
                if isinstance(dist, bool) or not isinstance(dist, (float, int)) or not 0 <= dist <= 2:
                    continue

                ev = Evidence(text=doc, metadata=meta, distance=dist)
                
                # Strict scope filtering: prevent conventional evidence from becoming natural-farming advice
                if preference.lower() != "conventional" and ev.farming_approach != "natural_farming":
                    continue
                    
                evidence_items.append(ev)

        # Prioritize natural farming evidence
        result = RetrievalResult(evidence=evidence_items)
        result.evidence = result.prioritized()
        return result
