"""Ingestion pipeline for agricultural documents into ChromaDB."""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
import chromadb
from chromadb.config import Settings

from src import config
from src.chunking import clean_text, chunk_page_text
from src.document_catalog import (
    CORE_DOCUMENTS,
    get_document_metadata,
)
from src.embeddings import embed_texts

logger = logging.getLogger("bioshield.ingest")
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def extract_pages_from_pdf(file_path: Path) -> List[Tuple[int, str]]:
    """Extract non-empty pages from a PDF file with page numbers (1-indexed).
    
    Returns:
        List of (page_number, text) tuples.
    """
    if not file_path.exists():
        logger.warning(f"File not found: {file_path}")
        return []

    if file_path.suffix.lower() != ".pdf":
        logger.warning(f"Expected a PDF file, got: {file_path}")
        return []

    results: List[Tuple[int, str]] = []
    try:
        import pypdf
        reader = pypdf.PdfReader(str(file_path))
        num_pages = len(reader.pages)
        if num_pages == 0:
            logger.warning(f"PDF contains no pages: {file_path}")
            return []

        for page_idx, page in enumerate(reader.pages, start=1):
            try:
                page_text = page.extract_text() or ""
                cleaned = clean_text(page_text)
                if cleaned:
                    results.append((page_idx, page_text))
            except Exception as page_err:
                logger.warning(f"Failed to extract page {page_idx} of {file_path.name}: {page_err}")
                continue

    except Exception as exc:
        logger.error(f"Error opening PDF {file_path}: {exc}")
        return []

    return results


def get_chroma_client(persist_path: str) -> chromadb.ClientAPI:
    """Get or create a PersistentClient with standardized settings."""
    return chromadb.PersistentClient(
        path=persist_path,
        settings=Settings(anonymized_telemetry=False),
    )


@dataclass(frozen=True)
class IngestionResult:
    new_chunks: int
    total_indexed_chunks: int


def collect_chunks(res_path: Path, target_files=None, chunk_size=500, overlap=50, max_pages=None):
    """Validate all selected PDFs and return chunks keyed by stable source position."""
    names = CORE_DOCUMENTS if target_files is None else target_files
    files_to_process = [res_path / name for name in names]
    missing = [str(path) for path in files_to_process if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing ingestion inputs: " + ", ".join(missing))
    if not files_to_process:
        raise ValueError("No PDFs selected for ingestion")

    pending = {}
    logger.info(f"Processing {len(files_to_process)} document(s)...")
    for file_path in files_to_process:
        doc_meta = get_document_metadata(file_path.name)
        doc_id = doc_meta.get("document_id", file_path.stem.lower())
        logger.info(f"Extracting pages for: {file_path.name}")
        pages = extract_pages_from_pdf(file_path)
        if max_pages is not None:
            pages = pages[:max_pages]

        if not pages:
            raise ValueError(f"No extractable pages in {file_path}")

        has_chunks = False
        for page_num, page_text in pages:
            chunks = chunk_page_text(
                page_text=page_text,
                page_number=page_num,
                base_metadata=doc_meta,
                chunk_size=chunk_size,
                overlap=overlap,
            )
            for c_idx, chunk in enumerate(chunks):
                chunk_id = f"{doc_id}_p{page_num}_c{c_idx}"
                has_chunks = True
                pending[chunk_id] = chunk
        if not has_chunks:
            raise ValueError(f"No indexable chunks in {file_path}")

    return pending


def ingest_documents(
    resources_dir: Optional[Path] = None,
    persist_dir: Optional[Path] = None,
    collection_name: Optional[str] = None,
    target_files: Optional[List[str]] = None,
    chunk_size: int = 500,
    overlap: int = 50,
    max_pages: Optional[int] = None,
    embedding_model_name: Optional[str] = None,
) -> IngestionResult:
    """Read core documents, chunk page-by-page, embed, and store idempotently in ChromaDB.

    By default, only ingests the 5 CORE_DOCUMENTS.
    Returns the number of new chunks and the final collection size.
    """
    res_path = resources_dir or config.CORE_RESOURCES_DIR
    persist_path = str(persist_dir or config.CHROMA_PERSIST_DIR)
    coll_name = collection_name or config.CHROMA_COLLECTION_NAME

    pending = collect_chunks(res_path, target_files, chunk_size, overlap, max_pages)

    client = get_chroma_client(persist_path)
    collection = client.get_or_create_collection(name=coll_name, metadata={"hnsw:space": "cosine"})
    existing_count = collection.count()
    if existing_count:
        for indexed_id in collection.get(include=[])["ids"]:
            pending.pop(indexed_id, None)

    all_ids = list(pending)
    all_chunks = [chunk.text for chunk in pending.values()]
    all_metas = [
        {key: value if isinstance(value, (str, int, float, bool)) else str(value)
         for key, value in chunk.metadata.items()}
        for chunk in pending.values()
    ]

    if not all_ids:
        logger.info(
            f"All documents already indexed in collection '{coll_name}' ({existing_count} total chunks). No new chunks to add."
        )
        return IngestionResult(0, existing_count)

    logger.info(f"Generating embeddings for {len(all_chunks)} new chunks...")
    embeddings = embed_texts(all_chunks, embedding_model_name)

    # Ingest into ChromaDB in batches of 100
    batch_size = 100
    for i in range(0, len(all_ids), batch_size):
        end_idx = i + batch_size
        collection.add(
            ids=all_ids[i:end_idx],
            documents=all_chunks[i:end_idx],
            embeddings=embeddings[i:end_idx],
            metadatas=all_metas[i:end_idx],
        )

    total_chunks = collection.count()
    logger.info(
        f"Successfully added {len(all_ids)} new chunk(s). Collection '{coll_name}' now contains {total_chunks} chunks."
    )
    return IngestionResult(len(all_ids), total_chunks)


