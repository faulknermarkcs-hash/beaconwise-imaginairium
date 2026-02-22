"""
imaginairium/api_client.py — Async HTTP client for the Commons API.

All methods are synchronous wrappers around async calls so they can be
used in Streamlit (which runs in the main thread) without an extra event
loop harness.  Each method raises CommonsError on non-2xx responses.

Auth model (GW-03): every call passes the bearer token from the token
store; principal_id is never injected from the frontend body.
"""
from __future__ import annotations

import asyncio
import json
import random
from typing import Any, Dict, List, Optional

import httpx


class CommonsError(Exception):
    """Raised when a Commons API call fails (non-2xx or network error)."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _run(coro):
    """Run an async coroutine from sync context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            import nest_asyncio  # type: ignore
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


class CommonsClient:
    def __init__(self, base_url: str, bearer_token: str, timeout_s: float = 30.0):
        self.base_url = base_url.rstrip("/")
        self.bearer_token = bearer_token
        self.timeout_s = timeout_s

    async def _request_async(
        self,
        method: str,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
        params: Optional[Dict[str, Any]] = None,
        raw: bool = False,
    ) -> Any:
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.bearer_token}"} if self.bearer_token else {}
        timeout = httpx.Timeout(self.timeout_s)
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.request(method, url, headers=headers, json=json_body, params=params)
            if resp.status_code < 200 or resp.status_code >= 300:
                raise CommonsError(f"{method} {path} failed: {resp.status_code} {resp.text}", resp.status_code)
            if raw:
                return resp.content
            if resp.headers.get("content-type", "").startswith("application/json"):
                return resp.json()
            # best-effort
            try:
                return resp.json()
            except Exception:
                return {"text": resp.text}

    def post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return _run(self._request_async("POST", path, json_body=body))

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return _run(self._request_async("GET", path, params=params))

    async def _get_async(self, path: str, params: Optional[Dict[str, Any]] = None, raw: bool = False) -> Any:
        return await self._request_async("GET", path, params=params, raw=raw)

    # ---------------------------------------------------------------------
    # Core session methods
    # ---------------------------------------------------------------------

    def start_session(self, init: Dict[str, Any]) -> Dict[str, Any]:
        return self.post("/sessions", init)

    def post_message(self, session_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.post(f"/sessions/{session_id}/messages", body)

    def list_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        return self.get(f"/sessions/{session_id}/messages")

    # ---------------------------------------------------------------------
    # Inference (Commons router)
    # ---------------------------------------------------------------------

    def infer(self, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.post("/infer", body)

    # ---------------------------------------------------------------------
    # Audit exports
    # ---------------------------------------------------------------------

    def audit_export_chain(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/audit/export/chain/{session_id}")

    def audit_export_keys(self) -> Dict[str, Any]:
        return self.get("/audit/export/keys")

    def get_auditor_bundle(self, session_id: str) -> bytes:
        return _run(self._get_async(f"/audit/bundle/{session_id}", raw=True))

    def get_tecl_bundle(self, epack_id: str) -> bytes:
        return _run(self._get_async(f"/tecl/bundle/{epack_id}", raw=True))

    def get_tecl_events(self, epack_id: str, limit: int = 200) -> Dict[str, Any]:
        try:
            return self.get(f"/tecl/events/{epack_id}", params={"limit": limit})
        except CommonsError:
            return {"events": []}

    # ---------------------------------------------------------------------
    # Brick 3 helper
    # ---------------------------------------------------------------------

    def get_decision_commitments(self, session_id: str) -> Dict[str, Any]:
        """Return Decision Object commitments from the EPACK chain.

        Brick 3 semantics (Commons):
          - EPACK block payload_hash == Decision canonical hash.

        Extracts:
          - decision_hashes: list of committed decision hashes (payload_hash values)
          - latest_decision_hash: last commitment (or None)
          - mismatches: blocks where payload.decision_hash exists but differs from payload_hash
        """
        chain = self.audit_export_chain(session_id)
        blocks = chain.get("blocks") or []
        decision_hashes: List[str] = []
        mismatches: List[Dict[str, Any]] = []

        for b in blocks:
            if not isinstance(b, dict):
                continue
            payload_hash = b.get("payload_hash")
            payload = b.get("payload") or {}
            claimed = payload.get("decision_hash")
            if isinstance(payload_hash, str) and len(payload_hash) == 64:
                decision_hashes.append(payload_hash)
                if isinstance(claimed, str) and claimed and claimed != payload_hash:
                    mismatches.append(
                        {
                            "block_hash": b.get("block_hash"),
                            "payload_hash": payload_hash,
                            "claimed_decision_hash": claimed,
                        }
                    )

        return {
            "decision_hashes": decision_hashes,
            "latest_decision_hash": decision_hashes[-1] if decision_hashes else None,
            "mismatches": mismatches,
        }


    # ------------------------------------------------------------------
    # Brick 7 — Policy registry
    # ------------------------------------------------------------------

    def policies_list(self) -> Dict[str, Any]:
        return self.get("/policies")

    def policies_active(self) -> Dict[str, Any]:
        return self.get("/policies/active")

    def policies_set_active(self, policy_id: str, policy_version: str | None = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {"policy_id": policy_id}
        if policy_version is not None:
            body["policy_version"] = policy_version
        return self.post("/policies/active", body)

    def policies_validate(self, policy_id: str | None = None, policy_version: str | None = None) -> Dict[str, Any]:
        body: Dict[str, Any] = {}
        if policy_id is not None:
            body["policy_id"] = policy_id
        if policy_version is not None:
            body["policy_version"] = policy_version
        return self.post("/policies/validate", body)

    def policies_mapping(self) -> Dict[str, Any]:
        return self.get("/policies/mapping")
