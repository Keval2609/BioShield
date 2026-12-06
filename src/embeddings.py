"""Encode questions and passages using the configured MiniLM runtime."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional
from src import config

# Keep the published vectors and the Render build artifact in the same vector space.
CORE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CORE_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"


@lru_cache(maxsize=1)
def _get_model(model_name: str):
    if config.EMBEDDING_BACKEND == "fastembed":
        from fastembed import TextEmbedding

        model_path = Path(model_name)
        if not (model_path / "model.onnx").is_file():
            raise FileNotFoundError(f"Missing FastEmbed artifact in {model_path}")
        return TextEmbedding(
            model_name=CORE_MODEL,
            specific_model_path=str(model_path.resolve()),
            local_files_only=True,
            threads=1,
        )
    if config.EMBEDDING_BACKEND != "sentence-transformers":
        raise ValueError(f"Unknown embedding backend: {config.EMBEDDING_BACKEND}")
    from sentence_transformers import SentenceTransformer
    if model_name == CORE_MODEL:
        return SentenceTransformer(model_name, revision=CORE_REVISION)
    return SentenceTransformer(model_name, local_files_only=Path(model_name).is_dir())

def embed_texts(texts: List[str], model_name: Optional[str] = None) -> List[List[float]]:
    """Compute embeddings for a list of strings."""
    if not texts:
        return []
    name = model_name or config.EMBEDDING_MODEL
    model = _get_model(name)
    if config.EMBEDDING_BACKEND == "fastembed":
        embeddings = model.embed(texts)
    else:
        embeddings = model.encode(texts, convert_to_numpy=True)
    return [emb.tolist() for emb in embeddings]

def embed_query(text: str, model_name: Optional[str] = None) -> List[float]:
    """Compute embedding for a single query string."""
    return embed_texts([text], model_name)[0]
