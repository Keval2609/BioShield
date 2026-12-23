"""Encode questions and passages with the same MiniLM ONNX export as Render."""

from functools import lru_cache
from pathlib import Path
from typing import List, Optional
from src import config

# Keep the published vectors and the Render build artifact in the same vector space.
CORE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ONNX_REPO = "Qdrant/all-MiniLM-L6-v2-onnx"
ONNX_REVISION = "d13954661f83248295ba75c1ed411eef3b7b936e"


@lru_cache(maxsize=1)
def _get_model(model_name: str):
    if model_name == CORE_MODEL:
        from huggingface_hub import snapshot_download

        model_name = snapshot_download(
            ONNX_REPO,
            revision=ONNX_REVISION,
            allow_patterns=["model.onnx", "*.json", "vocab.txt"],
        )

    model_path = Path(model_name).resolve()
    if not (model_path / "model.onnx").is_file():
        raise FileNotFoundError(f"Missing FastEmbed artifact in {model_path}")

    from fastembed import TextEmbedding

    return TextEmbedding(
        model_name=CORE_MODEL,
        specific_model_path=str(model_path),
        local_files_only=True,
        threads=1,
    )


def embed_texts(texts: List[str], model_name: Optional[str] = None) -> List[List[float]]:
    """Compute embeddings for a list of strings."""
    if not texts:
        return []
    name = model_name or config.EMBEDDING_MODEL
    model = _get_model(name)
    return [emb.tolist() for emb in model.embed(texts)]


def embed_query(text: str, model_name: Optional[str] = None) -> List[float]:
    """Compute embedding for a single query string."""
    return embed_texts([text], model_name)[0]
