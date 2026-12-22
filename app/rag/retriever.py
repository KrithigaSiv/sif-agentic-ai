"""Vector retriever module for OSHA standards and Company SOPs.

Embeds queries using all-MiniLM-L6-v2 and searches ChromaDB collection
to return relevant regulatory and procedural citations.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.schemas import Citation
from app.logging_setup import get_logger

logger = get_logger("app.rag.retriever")


class SafetyStandardRetriever:
    """Retriever for querying indexed OSHA standards and SOP sections in ChromaDB."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIRECTORY
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_OSHA_SOPS
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME

        self._embedder: Optional[SentenceTransformer] = None
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    def _get_embedder(self) -> SentenceTransformer:
        """Lazy load embedding model."""
        if self._embedder is None:
            logger.info(f"Loading SentenceTransformer embedder: {self.model_name}")
            self._embedder = SentenceTransformer(self.model_name, local_files_only=True)
        return self._embedder

    def _get_collection(self):
        """Lazy load ChromaDB persistent collection."""
        if self._collection is None:
            if not Path(self.persist_dir).is_dir():
                logger.warning(f"ChromaDB persist directory does not exist: {self.persist_dir}")
                return None
            try:
                self._client = chromadb.PersistentClient(path=self.persist_dir)
                self._collection = self._client.get_collection(name=self.collection_name)
                logger.info(f"Connected to ChromaDB collection: {self.collection_name} ({self._collection.count()} chunks)")
            except Exception as e:
                logger.warning(f"Failed to access ChromaDB collection '{self.collection_name}': {e}")
                self._collection = None
        return self._collection

    def retrieve(
        self,
        query: str,
        k: int = 4,
        energy_type: Optional[str] = None,
        doc_type: Optional[str] = None,
        similarity_threshold: float = 0.25,
    ) -> List[Citation]:
        """Retrieve top-k relevant OSHA/SOP citations for a given query or report description."""
        collection = self._get_collection()
        if collection is None or collection.count() == 0:
            logger.info("ChromaDB collection empty or unavailable. Returning empty citations list.")
            return []

        # Enhance query with energy type if provided
        search_query = query.strip()
        if energy_type and energy_type.upper() != "NONE":
            search_query = f"{energy_type} hazard safety regulations: {search_query}"

        embedder = self._get_embedder()
        query_embedding = embedder.encode(search_query, normalize_embeddings=True).tolist()

        # Build optional metadata filter
        where_filter = None
        if doc_type:
            where_filter = {"doc_type": doc_type.upper()}

        try:
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(k, collection.count()),
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error(f"Error querying ChromaDB: {e}")
            return []

        citations: List[Citation] = []
        if not results or not results["documents"] or not results["documents"][0]:
            return citations

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0] if "distances" in results else [0.0] * len(documents)

        for doc_text, meta, dist in zip(documents, metadatas, distances):
            # In Chroma cosine distance: dist = 1 - cosine_similarity
            # So cosine_similarity = 1 - dist
            relevance = max(0.0, min(1.0, 1.0 - float(dist)))

            if relevance < similarity_threshold:
                continue

            # Extract a concise snippet (first 250 characters)
            snippet = doc_text.strip()
            if len(snippet) > 300:
                snippet = snippet[:297] + "..."

            citations.append(
                Citation(
                    source_file=meta.get("source_file", "unknown"),
                    section_id=meta.get("section_id", "General Requirement"),
                    title=meta.get("title", "Standard Requirement"),
                    snippet=snippet,
                    relevance_score=round(relevance, 3),
                )
            )

        logger.info(f"Retrieved {len(citations)} citations for query: '{search_query[:40]}...'")
        return citations

    def format_citations_text(self, citations: List[Citation]) -> str:
        """Format a list of citations into a human-readable string for prompts or UI."""
        if not citations:
            return "No matching standard found."
        formatted = []
        for i, c in enumerate(citations, 1):
            formatted.append(
                f"[{i}] {c.source_file} - Section {c.section_id} ({c.title})\n"
                f"    Snippet: \"{c.snippet}\"\n"
                f"    Relevance: {c.relevance_score:.2f}"
            )
        return "\n\n".join(formatted)


# Global singleton retriever
safety_retriever = SafetyStandardRetriever()
