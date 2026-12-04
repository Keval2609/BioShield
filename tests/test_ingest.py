"""Tests for ChromaDB ingestion and idempotency."""

from pathlib import Path
import pytest
from src.ingest import get_chroma_client, ingest_documents


def test_ingest_is_idempotent_and_preserves_metadata(tmp_path):
    chroma_dir = tmp_path / "chroma_test"
    test_files = ["GujaratNaturalFarmingScienceUniversityGujarat.pdf"]

    sample_pdf = Path("resources") / test_files[0]
    if not sample_pdf.exists():
        pytest.skip(f"Test resource {sample_pdf} does not exist")

    # First ingestion run (limited to first 2 pages for fast test execution)
    added_first = ingest_documents(
        resources_dir=Path("resources"),
        persist_dir=chroma_dir,
        collection_name="test_advisory",
        target_files=test_files,
        chunk_size=500,
        overlap=50,
        max_pages=2,
    )
    assert added_first.total_indexed_chunks == added_first.new_chunks > 0

    # Second ingestion run - must be idempotent (0 new chunks)
    added_second = ingest_documents(
        resources_dir=Path("resources"),
        persist_dir=chroma_dir,
        collection_name="test_advisory",
        target_files=test_files,
        chunk_size=500,
        overlap=50,
        max_pages=2,
    )
    assert added_second.new_chunks == 0
    assert added_second.total_indexed_chunks == added_first.total_indexed_chunks

    # Verify persisted metadata in ChromaDB using standardized client
    client = get_chroma_client(str(chroma_dir))
    coll = client.get_collection("test_advisory")
    assert coll.count() == added_first.new_chunks

    sample = coll.get(limit=1, include=["metadatas", "documents"])
    assert len(sample["documents"]) == 1
    meta = sample["metadatas"][0]

    required_keys = [
        "document_id",
        "document_title",
        "source_file",
        "page",
        "section",
        "source_type",
        "farming_approach",
        "region",
        "topic",
    ]
    for key in required_keys:
        assert key in meta, f"Missing required metadata key: {key}"
        assert meta[key] is not None

    assert meta["farming_approach"] == "natural_farming"
    assert meta["source_file"] == test_files[0]
    assert isinstance(meta["page"], int)
    assert meta["page"] >= 1


@pytest.mark.parametrize("failure", ["missing", "unreadable", "empty_chunks"])
def test_invalid_core_pdf_fails_before_index_creation(tmp_path, monkeypatch, failure):
    from src.document_catalog import CORE_DOCUMENTS

    paths = [tmp_path / name for name in CORE_DOCUMENTS]
    for path in paths:
        path.touch()

    if failure == "missing":
        paths[-1].unlink()
        expected = FileNotFoundError
    else:
        expected = ValueError
        if failure == "empty_chunks":
            monkeypatch.setattr("src.ingest.extract_pages_from_pdf", lambda path: [(1, " ")])
        else:
            from src.ingest import extract_pages_from_pdf
            monkeypatch.setattr("src.ingest.extract_pages_from_pdf", lambda path:
                                extract_pages_from_pdf(path) if path == paths[-1] else [(1, "Farm guidance.")])

    index = tmp_path / "index"
    with pytest.raises(expected):
        ingest_documents(resources_dir=tmp_path, persist_dir=index)
    assert not index.exists()
