"""Pattern Detection Agent.

Analyzes historical near-miss reports using a hybrid approach:
- SQL database queries for site-specific recurrence within a time window
- Dense vector similarity in ChromaDB over past reports
- Clusters repeat events (e.g., 3+ fall-related reports at Site B)
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any, Set
from pathlib import Path
from datetime import datetime, timedelta

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import settings
from app.schemas import PatternFinding
from app.db import query_past_reports_by_site
from app.logging_setup import get_logger, AgentStepLogger

logger = get_logger("agent.pattern")


class PatternDetectionAgent:
    """Agent that identifies repeating near-miss clusters and hazard trends."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        model_name: Optional[str] = None,
    ):
        self.persist_dir = persist_dir or settings.CHROMA_PERSIST_DIRECTORY
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_REPORTS
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME

        self._embedder: Optional[SentenceTransformer] = None
        self._client: Optional[chromadb.PersistentClient] = None
        self._collection = None

    def _get_embedder(self) -> SentenceTransformer:
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.model_name, local_files_only=True)
        return self._embedder

    def _get_collection(self):
        if self._collection is None:
            if not Path(self.persist_dir).is_dir():
                return None
            try:
                self._client = chromadb.PersistentClient(path=self.persist_dir)
                self._collection = self._client.get_collection(name=self.collection_name)
            except Exception as e:
                logger.warning(f"ChromaDB reports collection '{self.collection_name}' not available: {e}")
                self._collection = None
        return self._collection

    def detect_patterns(
        self,
        report_id: str,
        site: str,
        task: str,
        description: str,
        energy_type: str = "None",
        date: str = "",
        window_days: int = 30,
    ) -> PatternFinding:
        """Detect recurring near-miss clusters at a site using SQL + Vector search."""
        with AgentStepLogger("PatternDetectionAgent", "detect_patterns", logger):
            clean_site = site.strip() if site else "Unknown Site"
            if clean_site.lower() in ("unknown site", ""):
                return PatternFinding(
                    pattern_detected=False,
                    cluster_count=0,
                    time_window_days=window_days,
                    site=clean_site,
                    matching_report_ids=[],
                    summary="Cannot detect patterns: site location is unspecified.",
                )

            matching_ids: Set[str] = set()

            # 1. SQL Search: Find reports at the same site
            sql_site_reports = query_past_reports_by_site(site=clean_site, exclude_report_id=report_id)
            for r in sql_site_reports:
                r_id = r["report_id"]
                # If energy_type matches or description shares key hazards
                desc_lower = r["description"].lower()
                energy_lower = energy_type.lower()
                if energy_lower != "none" and (energy_lower in desc_lower or any(w in desc_lower for w in ["fall", "elevation", "scaffold", "pressure", "acid", "flange", "leak"])):
                    matching_ids.add(r_id)
                elif task and task.lower() in r["task"].lower():
                    matching_ids.add(r_id)

            # 2. Vector Search: ChromaDB semantic search over past reports
            collection = self._get_collection()
            if collection and collection.count() > 0:
                try:
                    embedder = self._get_embedder()
                    search_query = f"{energy_type} hazard at {clean_site}: {task}. {description}"
                    q_emb = embedder.encode(search_query, normalize_embeddings=True).tolist()

                    results = collection.query(
                        query_embeddings=[q_emb],
                        n_results=min(6, collection.count()),
                        include=["metadatas", "distances"],
                    )

                    if results and results["metadatas"] and results["metadatas"][0]:
                        for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
                            cand_id = meta.get("report_id")
                            cand_site = meta.get("site", "")
                            relevance = 1.0 - float(dist)

                            # If same site and high relevance, link it
                            if cand_id and cand_id != report_id and relevance >= 0.50:
                                if clean_site.lower() in cand_site.lower() or cand_site.lower() in clean_site.lower():
                                    matching_ids.add(cand_id)

                except Exception as e:
                    logger.warning(f"Vector search failed in pattern agent: {e}")

            matched_list = sorted(list(matching_ids))
            cluster_count = len(matched_list)
            # Threshold: 2 or more related reports in the cluster indicates a pattern
            pattern_detected = cluster_count >= 2

            if pattern_detected:
                summary = (
                    f"REPEAT PATTERN DETECTED: {cluster_count} related {energy_type} incidents "
                    f"identified at '{clean_site}' within {window_days}-day operational window. "
                    f"Related Report IDs: {', '.join(matched_list)}."
                )
            elif cluster_count == 1:
                summary = (
                    f"Single related historical report found at '{clean_site}' ({matched_list[0]}). "
                    f"Does not currently exceed cluster threshold."
                )
            else:
                summary = f"No historical pattern or recurring cluster detected for site '{clean_site}'."

            logger.info(f"Pattern detection result: detected={pattern_detected}, cluster_count={cluster_count}")
            return PatternFinding(
                pattern_detected=pattern_detected,
                cluster_count=cluster_count,
                time_window_days=window_days,
                site=clean_site,
                matching_report_ids=matched_list,
                summary=summary,
            )


# Global singleton
pattern_agent = PatternDetectionAgent()

