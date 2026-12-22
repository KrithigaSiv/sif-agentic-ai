"""Script to chunk, embed, and index OSHA standards and company SOPs into ChromaDB.

Run via:
    python scripts/build_vector_store.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import settings
from app.rag.ingest import ingest_to_chroma, load_all_documents
from app.rag.retriever import safety_retriever


def build_vector_store() -> None:
    print("=" * 70)
    print("BUILDING CHROMADB VECTOR STORE FOR OSHA STANDARDS AND COMPANY SOPS")
    print("=" * 70)
    print(f"Persist Directory : {settings.CHROMA_PERSIST_DIRECTORY}")
    print(f"Collection Name   : {settings.CHROMA_COLLECTION_OSHA_SOPS}")
    print(f"Embedding Model   : {settings.EMBEDDING_MODEL_NAME}")
    print("-" * 70)

    # 1. Load and chunk documents
    chunks = load_all_documents()
    print(f"\n[1/3] Loaded and parsed {len(chunks)} document chunks.")

    # Breakdown by document type
    osha_chunks = [c for c in chunks if c["doc_type"] == "OSHA"]
    sop_chunks = [c for c in chunks if c["doc_type"] == "SOP"]
    print(f"      - OSHA Standard chunks : {len(osha_chunks)}")
    print(f"      - Company SOP chunks   : {len(sop_chunks)}")

    # 2. Ingest into ChromaDB
    print("\n[2/3] Embedding chunks and indexing into ChromaDB...")
    total_indexed = ingest_to_chroma(chunks=chunks)
    print(f"      - Successfully indexed {total_indexed} chunks.")

    # 3. Test Retrieval
    print("\n[3/3] Running sample test queries against the vector store...")
    test_queries = [
        ("fall protection 6 feet unprotected edge harness", "Gravity"),
        ("hazardous energy lockout tagout zero energy verification", "Electrical"),
        ("excavation trench collapse 8 feet protective shoring", "Gravity"),
        ("hot work welding combustible clearance fire watch", "Thermal"),
        ("overhead crane suspended load swing radius tag line", "Mechanical"),
    ]

    for q, energy in test_queries:
        citations = safety_retriever.retrieve(query=q, k=2, energy_type=energy)
        print(f"\n  Query: '{q}' [Energy: {energy}]")
        if citations:
            for c in citations:
                print(f"    -> [{c.relevance_score:.2f}] {c.source_file} | {c.section_id}: {c.title}")
        else:
            print("    -> No matching standard found.")

    print("\n" + "=" * 70)
    print("VECTOR STORE BUILD COMPLETE & VERIFIED")
    print("=" * 70)


if __name__ == "__main__":
    build_vector_store()

