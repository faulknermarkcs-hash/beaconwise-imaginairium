"""
imaginairium/api_client.py — Async HTTP client for Commons API
Brick 7 compatible (policy runtime) + backward compatible session creation.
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
    # Sessions (Brick 7 compatible)
    # ------------------------------------------------------------------

    def start_session(
        self,
        space_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        title: str = "",
    ) -> Dict[str, Any]:
        """
        Backwards/forwards compatible session creation.

        Supports BOTH:
            start_session(space_id=...)
            start_session(workspace_id=...)
        """

        ws = workspace_id or space_id
        if not ws:
            raise ValueError("workspace_id or space_id must be provided")

        body = {
            "workspace_id": ws,
            "title": title,
        }

        # Commons canonical endpoint
        return self.post("/sessions/", body)

    def post_message(self, session_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        return self.post(f"/sessions/{session_id}/messages", body)

    def list_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        return self.get(f"/sessions/{session_id}/messages")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def infer(self, session_id: str, **kwargs) -> Dict[str, Any]:
        body = {"session_id": session_id}
        body.update(kwargs)

        # Current Commons canonical endpoint
        try:
            return self.post(f"/sessions/{session_id}/inference", body)
        except CommonsError:
            # fallback legacy
            return self.post("/infer", body)

    # ------------------------------------------------------------------
    # Policy runtime (Brick 7)
    # ------------------------------------------------------------------

    def policy_active(self) -> Dict[str, Any]:
        return self.get("/policies/active")

    def policies_list(self) -> Dict[str, Any]:
        return self.get("/policies")

    def policy_validate(self, policy_yaml: str) -> Dict[str, Any]:
        return self.post("/policies/validate", {"policy": policy_yaml})

    def policy_set_active(self, policy_id: str) -> Dict[str, Any]:
        return self.post("/policies/active", {"policy_id": policy_id})

    # ------------------------------------------------------------------
    # Audit helpers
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

    def get_auditor_bundle(self, session_id: str) -> bytes:
        return _run(self._get_async(f"/audit/bundle/{session_id}", raw=True))
