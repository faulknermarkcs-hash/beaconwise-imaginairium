"""Deliberation orchestrator (parallel, fast, replayable).

Key behaviors:
- Runs Primary / Challenger / Evidence / Arbiter in parallel (thread pool).
- Evidence role can request citation resolution from Commons (resolve_citations=True).
- Resolved citations are cached into a replayable TEK EPACK SQLite store.
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, Optional

from api_client import CommonsClient
from providers import ProviderRegistry
from tek_epack import SQLiteEpackStore, cache_citation


def build_registry(base_url: str, api_token: str) -> ProviderRegistry:
    commons = CommonsClient(
        base_url=base_url,
        api_token=api_token,
        timeout_s=float(os.getenv("COMMONS_TIMEOUT_S", "18")),
        max_retries=int(os.getenv("COMMONS_MAX_RETRIES", "2")),
    )
    reg = ProviderRegistry(commons)
    reg.default_register_from_env()
    return reg


def run_deliberation(
    *,
    base_url: str,
    api_token: str,
    prompt: str,
    mode: str = "balanced",
    max_workers: int = 4,
) -> Dict[str, Any]:
    """Run a 4-role deliberation and return structured results.

    Returns:
      {
        "primary": {...},
        "challenger": {...},
        "evidence": {..., "citations": [...]},
        "arbiter": {...},
        "meta": {...}
      }
    """
    reg = build_registry(base_url, api_token)

    # Evidence citations toggles
    resolve_citations = True  # ALWAYS ON for Evidence panel in this patch
    citation_max = int(os.getenv("CITATION_MAX", "10"))

    epack_path = os.getenv("EPACK_DB_PATH", "data/epack.db")
    store = SQLiteEpackStore(epack_path)

    roles = ["primary", "challenger", "evidence", "arbiter"]
    results: Dict[str, Any] = {}

    def _call(role: str) -> Dict[str, Any]:
        # Slightly different temperatures per role for diversity
        temp = {"primary": 0.2, "challenger": 0.4, "evidence": 0.1, "arbiter": 0.2}.get(role, 0.2)
        kwargs: Dict[str, Any] = {}
        if role == "evidence":
            kwargs.update({"resolve_citations": resolve_citations, "citation_max": citation_max})
        return reg.complete(role=role, prompt=prompt, temperature=temp, max_tokens=1400, **kwargs)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_call, r): r for r in roles}
        for fut in as_completed(futs):
            role = futs[fut]
            try:
                results[role] = fut.result()
            except Exception as e:
                results[role] = {
                    "content": f"[ERROR] {type(e).__name__}: {e}",
                    "citations": [],
                    "meta": {"role": role, "error": True},
                }

    # Cache citations (replayable) when present
    ev = results.get("evidence") or {}
    citations = ev.get("citations") or []
    cached_ids = []
    for c in citations:
        if isinstance(c, dict):
            try:
                cached_ids.append(cache_citation(store, c, provider="commons"))
            except Exception:
                continue
    ev.setdefault("meta", {})
    ev["meta"]["cached_citation_ids"] = cached_ids
    results["evidence"] = ev

    results["meta"] = {
        "mode": mode,
        "elapsed_s": round(time.time() - t0, 3),
        "citation_max": citation_max,
        "epack_db": epack_path,
    }
    return results
