"""Tests for configuration settings and paths."""

from pathlib import Path
import pytest
from src import config


def test_config_paths_and_defaults():
    assert config.EMBEDDING_MODEL == "sentence-transformers/all-MiniLM-L6-v2"
    assert config.TOP_K >= 1
    assert 0.0 < config.MIN_COSINE_SIMILARITY < 1.0
    assert config.CORE_RESOURCES_DIR.exists()
    assert config.DATA_SECONDARY_DIR.exists()
    assert config.CHROMA_COLLECTION_NAME == "agricultural_advisory"


def test_validate_config_fails_when_groq_without_model(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_MODEL", "")
    with pytest.raises(ValueError, match="GROQ_MODEL must be set"):
        config.validate_config()


def test_validate_config_passes_when_groq_has_model(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(config, "GROQ_MODEL", "llama-3.1-8b-instant")
    config.validate_config()


def test_similarity_config_migration(monkeypatch):
    monkeypatch.delenv("MIN_COSINE_SIMILARITY", raising=False)
    monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.35")
    assert config.configured_minimum() == 0.65
    monkeypatch.setenv("MIN_COSINE_SIMILARITY", "0.77")
    assert config.configured_minimum() == 0.77
    for invalid in ("nan", "inf", "1.1", "-1.1"):
        monkeypatch.setenv("MIN_COSINE_SIMILARITY", invalid)
        with pytest.raises(ValueError):
            config.configured_minimum()
