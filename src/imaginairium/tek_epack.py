"""Replayable Evidence Pack (EPACK) citation cache.

This is a lightweight drop-in extracted from BeaconWise TEK so ImaginAIrium can
cache resolved citations and replay them without re-querying the network.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from dataclasses import dataclass
from typing import Any, Dict, Optional


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


@dataclass
class SQLiteEpackStore:
    """SQLite-backed EPACK store.

    Schema is intentionally minimal and stable:
      - citations: normalized, de-duplicated by citation_id
      - artifacts: optional future extension (not required for this patch)
    """

    path: str = "data/epack.db"

    def __post_init__(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS citations (
                    citation_id TEXT PRIMARY KEY,
                    provider TEXT,
                    title TEXT,
                    url TEXT,
                    doi TEXT,
                    pmid TEXT,
                    year INTEGER,
                    authors TEXT,
                    raw_json TEXT NOT NULL,
                    raw_hash TEXT NOT NULL,
                    created_at TEXT DEFAULT (datetime('now'))
                );
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_citations_doi ON citations(doi);")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_citations_pmid ON citations(pmid);")
            conn.commit()

    def upsert_citation(self, citation: Dict[str, Any], provider: str = "commons") -> str:
        """Insert or update a citation.

        Returns citation_id (stable hash).
        """
        raw = dict(citation)
        # Normalize common fields (best-effort, non-breaking)
        title = raw.get("title") or raw.get("name") or raw.get("paper_title") or ""
        url = raw.get("url") or raw.get("link") or raw.get("landing_page") or ""
        doi = raw.get("doi") or raw.get("DOI") or ""
        pmid = raw.get("pmid") or raw.get("PMID") or ""
        year = raw.get("year") or raw.get("published_year")
        authors = raw.get("authors")
        if isinstance(authors, list):
            authors = "; ".join([str(a) for a in authors][:20])
        authors = str(authors) if authors else ""

        raw_json = _json_dumps(raw)
        raw_hash = _sha256(raw_json)
        # Stable ID: prefer DOI/PMID if present, else hash of title+url
        key = doi.strip().lower() or (f"pmid:{pmid.strip()}" if pmid else "") or _sha256((title + "|" + url).strip())
        citation_id = _sha256(key)

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO citations (citation_id, provider, title, url, doi, pmid, year, authors, raw_json, raw_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(citation_id) DO UPDATE SET
                    provider=excluded.provider,
                    title=excluded.title,
                    url=excluded.url,
                    doi=excluded.doi,
                    pmid=excluded.pmid,
                    year=excluded.year,
                    authors=excluded.authors,
                    raw_json=excluded.raw_json,
                    raw_hash=excluded.raw_hash;
                """,
                (citation_id, provider, title, url, doi, pmid, year, authors, raw_json, raw_hash),
            )
            conn.commit()
        return citation_id


def cache_citation(store: SQLiteEpackStore, citation: Dict[str, Any], provider: str = "commons") -> str:
    """Convenience wrapper used by the orchestrator."""
    return store.upsert_citation(citation, provider=provider)
