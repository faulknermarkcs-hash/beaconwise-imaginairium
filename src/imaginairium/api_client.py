"""imaginairium/api_client.py — Sync-friendly HTTP client for Commons API.

Brick 8 compatible:
  - Evidence supply chain endpoints (/evidence/resolve, /evidence/drift)

Compatibility goals:
  - keep Streamlit call sites stable even when earlier bricks used different
    signatures (space_id vs workspace_id; post_message kwargs, etc.).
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
                raise CommonsError(f"{method} {path} failed: {resp.status_code} {resp.text}", resp.status_code)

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

    def start_session(
        self,
        space_id: Optional[str] = None,
        workspace_id: Optional[str] = None,
        title: str = "",
        **_ignored,
    ) -> Dict[str, Any]:
        """Back/forward compatible session creation.

        UI call sites historically used:
            start_session(space_id=ws, title=title)

        Commons expects:
            POST /sessions/  {"workspace_id": "...", "title": "..."}
        """
        ws = (workspace_id or space_id or "").strip()
        if not ws:
            raise ValueError("workspace_id (or space_id) is required")
        return self.post("/sessions/", {"workspace_id": ws, "title": title})

    def post_message(
        self,
        session_id: str,
        body: Optional[Dict[str, Any]] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Post a message.

        Supports both:
            post_message(session_id, { ... })
        and legacy keyword calls:
            post_message(session_id=sid, content=..., role=..., provider=..., message_type=...)
        """
        if body is None:
            body = {}
        if kwargs:
            # allow content/role/provider/message_type shorthand
            if "content" in kwargs and "content" not in body:
                body["content"] = kwargs["content"]
            for k in ("role", "provider", "message_type"):
                if k in kwargs and k not in body:
                    body[k] = kwargs[k]
        return self.post(f"/sessions/{session_id}/messages", body)

    def list_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        return self.get(f"/sessions/{session_id}/messages")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def infer(self, session_id: Optional[str] = None, body: Optional[Dict[str, Any]] = None, **kwargs) -> Dict[str, Any]:
        body = dict(body or {})
        if kwargs:
            body.update(kwargs)
        if session_id:
            body.setdefault("session_id", session_id)
            # Preferred endpoint
            try:
                return self.post(f"/sessions/{session_id}/inference", body)
            except CommonsError:
                pass
        # Legacy endpoint
        return self.post("/infer", body)

    # ------------------------------------------------------------------
    # Audit
    # ------------------------------------------------------------------

    def audit_export_chain(self, session_id: str) -> Dict[str, Any]:
        for p in (f"/audit/chain/{session_id}", f"/audit/export/chain/{session_id}"):
            try:
                return self.get(p)
            except CommonsError:
                continue
        raise CommonsError("audit_export_chain failed")

    def get_auditor_bundle(self, session_id: str) -> bytes:
        return _run(self._get_async(f"/audit/bundle/{session_id}", raw=True))

    # ------------------------------------------------------------------
    # Brick 8 — Evidence integrity
    # ------------------------------------------------------------------

    def evidence_resolve(self, text: str = "", candidates: Optional[List[Dict[str, str]]] = None, max_items: int = 12) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"max_items": int(max_items)}
        if candidates:
            payload["candidates"] = candidates
        if text:
            payload["text"] = text
        return self.post("/evidence/resolve", payload)

    def evidence_drift(self, limit: int = 50) -> Dict[str, Any]:
        return self.get("/evidence/drift", params={"limit": int(limit)})

    # ------------------------------------------------------------------
    # Brick 9 — Telemetry
    # ------------------------------------------------------------------

    def telemetry_events(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/telemetry/events/{session_id}")

    def telemetry_summary(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/telemetry/summary/{session_id}")

    # ------------------------------------------------------------------
    # Brick 10 — Oversight
    # ------------------------------------------------------------------

    def oversight_queue(self) -> Dict[str, Any]:
        return self.get("/oversight/queue")

    def oversight_enqueue(self, session_id: str, reason: str = "manual_review", severity: str = "MEDIUM", note: str = "") -> Dict[str, Any]:
        return self.post(f"/oversight/queue/{session_id}", {"reason": reason, "severity": severity, "note": note})

    def oversight_resolve(self, review_id: str, status: str, note: str = "") -> Dict[str, Any]:
        return self.post(f"/oversight/queue/resolve/{review_id}", {"status": status, "note": note})

    # ------------------------------------------------------------------
    # Brick 11 — Deployment
    # ------------------------------------------------------------------

    def deployment_status(self) -> Dict[str, Any]:
        return self.get("/deployment/status")

    # ------------------------------------------------------------------
    # Brick 12 — Liability
    # ------------------------------------------------------------------

    def liability_log(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/liability/log/{session_id}")

    def liability_add(self, session_id: str, decision_hash: str = "", domain: str = "GENERAL", risk_level: str = "UNKNOWN", responsibility: str = "human", note: str = "") -> Dict[str, Any]:
        return self.post(f"/liability/log/{session_id}", {
            "decision_hash": decision_hash,
            "domain": domain,
            "risk_level": risk_level,
            "responsibility": responsibility,
            "note": note,
        })

    def liability_disclaimer(self, domain: str = "GENERAL", risk_level: str = "UNKNOWN") -> Dict[str, Any]:
        return self.get("/liability/disclaimer", params={"domain": domain, "risk_level": risk_level})
