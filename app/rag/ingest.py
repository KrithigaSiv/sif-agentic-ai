"""Ingestion module for OSHA standards and Company SOPs into ChromaDB.

Parses structured text documents into semantic section chunks and generates
dense vector embeddings using sentence-transformers (all-MiniLM-L6-v2).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict, Any, Tuple

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.logging_setup import get_logger

logger = get_logger("app.rag.ingest")


def parse_osha_file(file_path: Path) -> List[Dict[str, Any]]:
    """Parse an OSHA standard summary file into structured section chunks."""
    content = file_path.read_text(encoding="utf-8")
    chunks: List[Dict[str, Any]] = []

    # Pattern: [SECTION: 1926.501(b)(1)] Title of Section
    pattern = re.compile(r"\[SECTION:\s*([^\]]+)\]\s*(.*)")
    lines = content.split("\n")

    current_section_id = None
    current_title = None
    current_text_lines: List[str] = []

    for line in lines:
        match = pattern.match(line.strip())
        if match:
            if current_section_id and current_text_lines:
                body = "\n".join(current_text_lines).strip()
                if body:
                    chunks.append({
                        "source_file": file_path.name,
                        "section_id": current_section_id,
                        "title": current_title or current_section_id,
                        "text": f"OSHA Standard {current_section_id} - {current_title}:\n{body}",
                        "doc_type": "OSHA",
                    })
            current_section_id = match.group(1).strip()
            current_title = match.group(2).strip()
            current_text_lines = []
        elif current_section_id:
            current_text_lines.append(line)

    if current_section_id and current_text_lines:
        body = "\n".join(current_text_lines).strip()
        if body:
            chunks.append({
                "source_file": file_path.name,
                "section_id": current_section_id,
                "title": current_title or current_section_id,
                "text": f"OSHA Standard {current_section_id} - {current_title}:\n{body}",
                "doc_type": "OSHA",
            })

    return chunks


def parse_sop_file(file_path: Path) -> List[Dict[str, Any]]:
    """Parse a company SOP file into structured section chunks."""
    content = file_path.read_text(encoding="utf-8")
    chunks: List[Dict[str, Any]] = []

    # Extract SOP ID from header if available: # Document ID: SOP-HSE-001
    doc_id_match = re.search(r"Document ID:\s*([^\s|]+)", content)
    sop_code = doc_id_match.group(1).strip() if doc_id_match else file_path.stem.upper()

    # Pattern: SECTION 1.0 TITLE
    pattern = re.compile(r"^SECTION\s+([0-9\.]+)\s+(.*)", re.IGNORECASE)
    lines = content.split("\n")

    current_section_num = None
    current_title = None
    current_text_lines: List[str] = []

    for line in lines:
        match = pattern.match(line.strip())
        if match:
            if current_section_num and current_text_lines:
                body = "\n".join(current_text_lines).strip()
                if body:
                    sec_id = f"{sop_code} Sec {current_section_num}"
                    chunks.append({
                        "source_file": file_path.name,
                        "section_id": sec_id,
                        "title": current_title or sec_id,
                        "text": f"Company Standard {sec_id} - {current_title}:\n{body}",
                        "doc_type": "SOP",
                    })
            current_section_num = match.group(1).strip()
            current_title = match.group(2).strip()
            current_text_lines = []
        elif current_section_num:
            current_text_lines.append(line)

    if current_section_num and current_text_lines:
        body = "\n".join(current_text_lines).strip()
        if body:
            sec_id = f"{sop_code} Sec {current_section_num}"
            chunks.append({
                "source_file": file_path.name,
                "section_id": sec_id,
                "title": current_title or sec_id,
                "text": f"Company Standard {sec_id} - {current_title}:\n{body}",
                "doc_type": "SOP",
            })

    return chunks


def load_all_documents() -> List[Dict[str, Any]]:
    """Load and chunk all OSHA standards and SOP documents."""
    all_chunks: List[Dict[str, Any]] = []

    # 1. Parse OSHA standards
    osha_files = sorted(list(settings.OSHA_DIR.glob("*.txt")))
    logger.info(f"Found {len(osha_files)} OSHA standard files in {settings.OSHA_DIR}")
    for f in osha_files:
        parsed = parse_osha_file(f)
        logger.info(f"Parsed {len(parsed)} sections from OSHA file {f.name}")
        all_chunks.extend(parsed)

    # 2. Parse Company SOPs
    sop_files = sorted(list(settings.SOPS_DIR.glob("*.txt")))
    logger.info(f"Found {len(sop_files)} SOP files in {settings.SOPS_DIR}")
    for f in sop_files:
        parsed = parse_sop_file(f)
        logger.info(f"Parsed {len(parsed)} sections from SOP file {f.name}")
        all_chunks.extend(parsed)

    logger.info(f"Total structured chunks loaded: {len(all_chunks)}")
    return all_chunks


def ingest_to_chroma(
    chunks: Optional[List[Dict[str, Any]]] = None,
    persist_dir: Optional[str] = None,
    collection_name: Optional[str] = None,
) -> int:
    """Embed chunks with sentence-transformers and store in ChromaDB."""
    persist_path = persist_dir or settings.CHROMA_PERSIST_DIRECTORY
    coll_name = collection_name or settings.CHROMA_COLLECTION_OSHA_SOPS

    Path(persist_path).mkdir(parents=True, exist_ok=True)

    if chunks is None:
        chunks = load_all_documents()

    if not chunks:
        logger.warning("No chunks available to ingest.")
        return 0

    logger.info(f"Loading embedding model: {settings.EMBEDDING_MODEL_NAME}")
    embedder = SentenceTransformer(settings.EMBEDDING_MODEL_NAME, local_files_only=True)

    logger.info(f"Connecting to ChromaDB at: {persist_path}")
    client = chromadb.PersistentClient(path=persist_path)

    # Delete existing collection if present to ensure clean rebuild
    try:
        client.delete_collection(name=coll_name)
        logger.info(f"Deleted existing collection '{coll_name}' for clean rebuild.")
    except Exception:
        pass

    collection = client.create_collection(
        name=coll_name,
        metadata={"hnsw:space": "cosine"},
    )

    texts = [c["text"] for c in chunks]
    ids = [f"doc_{i:04d}_{c['source_file']}_{c['section_id']}" for i, c in enumerate(chunks)]
    metadatas = [
        {
            "source_file": c["source_file"],
            "section_id": c["section_id"],
            "title": c["title"],
            "doc_type": c["doc_type"],
        }
        for c in chunks
    ]

    logger.info(f"Computing embeddings for {len(texts)} document chunks...")
    embeddings = embedder.encode(texts, show_progress_bar=False, normalize_embeddings=True)

    # Add to collection in batch
    collection.add(
        ids=ids,
        embeddings=embeddings.tolist(),
        documents=texts,
        metadatas=metadatas,
    )

    logger.info(f"Successfully indexed {len(ids)} chunks in ChromaDB collection '{coll_name}'.")
    return len(ids)
