"""Configuration loader for BioShield AI."""

import os
from decimal import Decimal
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables from .env if present
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

def get_config_val(key: str, default: str = "") -> str:
    return os.environ.get(key, default)

# LLM Configuration
LLM_PROVIDER = get_config_val("LLM_PROVIDER", "ollama").lower()
LLM_TEMPERATURE = float(get_config_val("LLM_TEMPERATURE", "0.1"))

# Local Ollama Provider
OLLAMA_BASE_URL = get_config_val("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = get_config_val("OLLAMA_MODEL", "granite3.3:2b")

# Cloud Groq Provider
GROQ_API_KEY = get_config_val("GROQ_API_KEY", "")
GROQ_MODEL = get_config_val("GROQ_MODEL", "")

# Embeddings & Vector DB Configuration
EMBEDDING_MODEL = get_config_val("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = int(get_config_val("TOP_K", "4"))


def cosine_complement(value: float) -> float:
    """Convert between similarity and distance without decimal boundary drift."""
    return float(Decimal(1) - Decimal(str(value)))


def checked_similarity(value: float) -> float:
    if isinstance(value, bool) or not -1 <= value <= 1:
        raise ValueError("Cosine similarity must be between -1 and 1")
    return value


def configured_minimum() -> float:
    if "MIN_COSINE_SIMILARITY" in os.environ:
        return checked_similarity(float(os.environ["MIN_COSINE_SIMILARITY"]))
    # Legacy deployments configured a maximum distance.
    return checked_similarity(cosine_complement(float(get_config_val("SIMILARITY_THRESHOLD", "0.35"))))


MIN_COSINE_SIMILARITY = configured_minimum()
HIGH_CONFIDENCE_SIMILARITY = checked_similarity(float(get_config_val("HIGH_CONFIDENCE_SIMILARITY", "0.72")))


def resolve_similarity(min_similarity: float | None = None, threshold: float | None = None) -> float:
    """Accept the legacy distance override only at caller boundaries."""
    if threshold is not None:
        if min_similarity is not None:
            raise ValueError("Specify only one of min_similarity and threshold")
        min_similarity = cosine_complement(threshold)
    return MIN_COSINE_SIMILARITY if min_similarity is None else checked_similarity(min_similarity)


# Storage Directories
CHROMA_PERSIST_DIR = Path(get_config_val("CHROMA_PERSIST_DIR", str(PROJECT_ROOT / "chroma_db")))
DATA_RAW_DIR = Path(get_config_val("DATA_RAW_DIR", str(PROJECT_ROOT / "data" / "raw")))
DATA_PROCESSED_DIR = Path(get_config_val("DATA_PROCESSED_DIR", str(PROJECT_ROOT / "data" / "processed")))
CORE_RESOURCES_DIR = Path(get_config_val("CORE_RESOURCES_DIR", str(PROJECT_ROOT / "resources")))
DATA_SECONDARY_DIR = Path(get_config_val("DATA_SECONDARY_DIR", str(PROJECT_ROOT / "data" / "secondary")))

# Collection Name in ChromaDB
CHROMA_COLLECTION_NAME = "agricultural_advisory"


def validate_config() -> None:
    """Validate required configuration values on startup."""
    if LLM_PROVIDER == "groq" and not GROQ_MODEL.strip():
        raise ValueError(
            "GROQ_MODEL must be set when LLM_PROVIDER=groq. "
            "Please configure GROQ_MODEL in the API environment."
        )
