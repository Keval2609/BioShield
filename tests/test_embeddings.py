"""Embedding runtime and artifact selection, without downloads."""

import sys
from unittest.mock import Mock

import pytest

from src import embeddings


@pytest.fixture
def runtime(monkeypatch, tmp_path):
    embeddings._get_model.cache_clear()
    hub = Mock()
    hub.snapshot_download.return_value = str(tmp_path)
    fastembed = Mock()
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "fastembed", fastembed)
    monkeypatch.setattr(embeddings.config, "EMBEDDING_MODEL", embeddings.CORE_MODEL)
    yield hub, fastembed.TextEmbedding
    embeddings._get_model.cache_clear()


def test_queries_and_documents_share_pinned_model(runtime, tmp_path):
    hub, constructor = runtime
    (tmp_path / "model.onnx").touch()
    vector = Mock()
    vector.tolist.return_value = [0.6, 0.8]
    constructor.return_value.embed.return_value = [vector]

    assert embeddings.embed_texts([]) == []
    hub.snapshot_download.assert_not_called()
    assert embeddings.embed_texts(["passage"]) == [[0.6, 0.8]]
    assert embeddings.embed_query("query") == [0.6, 0.8]
    hub.snapshot_download.assert_called_once_with(
        embeddings.ONNX_REPO, revision=embeddings.ONNX_REVISION,
        allow_patterns=["model.onnx", "*.json", "vocab.txt"],
    )
    constructor.assert_called_once_with(
        model_name=embeddings.CORE_MODEL,
        specific_model_path=str(tmp_path.resolve()),
        local_files_only=True, threads=1,
    )


def test_explicit_model_directory_is_offline(runtime, tmp_path):
    hub, constructor = runtime
    with pytest.raises(FileNotFoundError, match="Missing FastEmbed"):
        embeddings._get_model(str(tmp_path))
    (tmp_path / "model.onnx").touch()
    assert embeddings._get_model(str(tmp_path)) is constructor.return_value
    hub.snapshot_download.assert_not_called()
