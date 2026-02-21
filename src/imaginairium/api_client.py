"""
imaginairium/api_client.py — Async HTTP client for Commons API
Brick 5 compatible
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

import httpx


class CommonsError(Exception):
    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _run(coro):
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

        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
            resp = await client.request(method, url, headers=headers, json=json_body, params=params)

            if resp.status_code < 200 or resp.status_code >= 300:
                raise CommonsError(
                    f"{method} {path} failed: {resp.status_code} {resp.text}",
                    resp.status_code,
                )

            if raw:
                return resp.content

            if resp.headers.get("content-type", "").startswith("application/json"):
                return resp.json()

            try:
                return resp.json()
            except Exception:
                return {"text": resp.text}

    def post(self, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return _run(self._request_async("POST", path, json_body=body))

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return _run(self._request_async("GET", path, params=params))

    async def _get_async(self, path: str, params: Optional[Dict[str, Any]] = None, raw: bool = False):
        return await self._request_async("GET", path, params=params, raw=raw)

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def start_session(self, space_id: str, title: str = "") -> Dict[str, Any]:
        body = {
            "workspace_id": space_id,
            "title": title,
        }
        return self.post("/sessions/", body)

    def post_message(
        self,
        session_id: str,
        body: Optional[Dict[str, Any]] = None,
        *,
        content: Optional[str] = None,
        role: str = "Contributor",
        provider: str = "human",
        model: str = "unknown",
        message_type: str = "comment",
        citations: Optional[List[Dict[str, Any]]] = None,
        reply_to: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Supports both:
          - post_message(session_id, body={...})
          - post_message(session_id, content="...", role="...", provider="...", message_type="...")
        """
        if body is None:
            body = {
                "content": content or "",
                "role": role,
                "provider": provider,
                "model": model,
                "message_type": message_type,
                "citations": citations or [],
                "reply_to": reply_to or [],
            }
        return self.post(f"/sessions/{session_id}/messages", body)

    def list_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        return self.get(f"/sessions/{session_id}/messages")

    # ------------------------------------------------------------------
    # Audit exports
    # ------------------------------------------------------------------

    def audit_export_chain(self, session_id: str) -> Dict[str, Any]:
        try:
            return self.get(f"/audit/chain/{session_id}")
        except CommonsError:
            return self.get(f"/audit/export/chain/{session_id}")

    def audit_replay_verify(self, session_id: str) -> Dict[str, Any]:
        try:
            return self.get(f"/audit/replay/{session_id}")
        except CommonsError:
            return self.get(f"/audit/export/replay/{session_id}")

    def audit_export_trace(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/audit/export/trace/{session_id}")

    def audit_export_keys(self) -> Dict[str, Any]:
        try:
            return self.get("/audit/keys")
        except CommonsError:
            return self.get("/audit/export/keys")

    def get_auditor_bundle(self, session_id: str) -> bytes:
        return _run(self._get_async(f"/audit/bundle/{session_id}", raw=True))

    # ------------------------------------------------------------------
    # Brick 3 helper
    # ------------------------------------------------------------------

    def get_decision_commitments(self, session_id: str) -> Dict[str, Any]:
        chain = self.audit_export_chain(session_id)
        blocks = chain.get("blocks") or []

        decision_hashes: List[str] = []
        for b in blocks:
            if isinstance(b, dict):
                payload_hash = b.get("payload_hash")
                if isinstance(payload_hash, str) and len(payload_hash) == 64:
                    decision_hashes.append(payload_hash)

        return {
            "decision_hashes": decision_hashes,
            "latest_decision_hash": decision_hashes[-1] if decision_hashes else None,
        }
