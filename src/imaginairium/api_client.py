"""
imaginairium/api_client.py — Async HTTP client for Commons API
Brick 8–12 + Two-stage compatible

Fixes:
- start_session(space_id=...) supported (Commons expects space_id in body for /sessions)
- post_message(session_id=..., content=..., role=..., provider=..., message_type=...) supported
- infer(...) hits POST /sessions/{id}/inference (INF-01)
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
    """Run an async coroutine from sync Streamlit code (works even if a loop is running)."""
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
        timeout_s: Optional[float] = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.bearer_token}"} if self.bearer_token else {}
        timeout = httpx.Timeout(timeout_s or self.timeout_s)

        async with httpx.AsyncClient(timeout=timeout) as client:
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

    def post(self, path: str, body: Dict[str, Any], *, timeout_s: Optional[float] = None) -> Dict[str, Any]:
        return _run(self._request_async("POST", path, json_body=body, timeout_s=timeout_s))

    def get(self, path: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        return _run(self._request_async("GET", path, params=params))

    async def _get_async(self, path: str, params: Optional[Dict[str, Any]] = None, raw: bool = False):
        return await self._request_async("GET", path, params=params, raw=raw)

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def start_session(self, space_id: str, title: str = "") -> Dict[str, Any]:
        """
        Commons expects:
            POST /sessions/
            { "space_id": "...", "title": "..." }
        """
        body = {"space_id": space_id, "title": title}
        return self.post("/sessions/", body)

    def post_message(
        self,
        session_id: str,
        *,
        content: str,
        role: str,
        provider: str,
        message_type: str = "comment",
        reply_to: Optional[List[str]] = None,
        meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        UI-friendly wrapper.

        Commons expects:
            POST /sessions/{id}/messages
            { role, provider, message_type, content, reply_to, meta }
        """
        body = {
            "role": role,
            "provider": provider,
            "message_type": message_type,
            "content": content,
            "reply_to": reply_to or [],
            "meta": meta or {},
        }
        return self.post(f"/sessions/{session_id}/messages", body)

    def list_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        out = self.get(f"/sessions/{session_id}/messages")
        # Commons returns list; keep defensive
        if isinstance(out, list):
            return out
        if isinstance(out, dict) and isinstance(out.get("messages"), list):
            return out["messages"]
        return []

    # ------------------------------------------------------------------
    # Inference (INF-01)
    # ------------------------------------------------------------------

    def infer(
        self,
        *,
        session_id: str,
        role: str,
        prompt: str,
        system: str,
        provider: str,
        model: str,
        timeout_s: float = 55.0,
        resolve_citations: bool = False,
        citation_max: int = 10,
    ) -> Dict[str, Any]:
        """
        POST /sessions/{id}/inference
        """
        body = {
            "role": role,
            "prompt": prompt,
            "system": system,
            "provider": provider,
            "model": model,
            "timeout_s": timeout_s,
            "resolve_citations": resolve_citations,
            "citation_max": citation_max,
        }
        return self.post(f"/sessions/{session_id}/inference", body, timeout_s=timeout_s)

    # ------------------------------------------------------------------
    # Audit exports
    # ------------------------------------------------------------------

    def audit_export_chain(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/audit/chain/{session_id}")

    def audit_replay_verify(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/audit/replay/{session_id}")

    def audit_export_trace(self, session_id: str) -> Dict[str, Any]:
        return self.get(f"/audit/export/trace/{session_id}")

    def audit_export_keys(self) -> Dict[str, Any]:
        return self.get("/audit/keys")


    def finalize_session(self, session_id: str, *, note: str = "") -> dict:
        """POST /sessions/{session_id}/finalize — record human sign-off."""
        from datetime import datetime, timezone
        return self.post(f"/sessions/{session_id}/finalize", {
            "finalized_at": datetime.now(timezone.utc).isoformat(),
            "finalized_by": "human-operator",
            "note": note,
        })

    def get_auditor_bundle(self, session_id: str) -> bytes:
        return _run(self._get_async(f"/audit/bundle/{session_id}", raw=True))

    # ------------------------------------------------------------------
    # TE-CL (optional telemetry)
    # ------------------------------------------------------------------

    def get_tecl_events(self, epack_id: str, limit: int = 200) -> Dict[str, Any]:
        return self.get(f"/tecl/events/{epack_id}", params={"limit": limit})

    # ------------------------------------------------------------------
    # TE-CL bundle
    # ------------------------------------------------------------------

    def get_tecl_bundle(self, epack_id: str) -> Optional[bytes]:
        try:
            return _run(self._get_async(f"/tecl/bundle/{epack_id}", raw=True))
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Evidence (Brick 8)
    # ------------------------------------------------------------------

    def evidence_resolve(
        self,
        *,
        text: str = "",
        candidates: Optional[list] = None,
        max_items: int = 12,
    ) -> dict:
        body: dict = {"max_items": max_items}
        if candidates:
            body["candidates"] = candidates
        elif text:
            body["text"] = text
        return self.post("/evidence/resolve", body)

    def evidence_drift(self, limit: int = 50) -> dict:
        return self.get("/evidence/drift", params={"limit": limit})

    # ------------------------------------------------------------------
    # Telemetry (Brick 9)
    # ------------------------------------------------------------------

    def telemetry_summary(self, session_id: str) -> dict:
        try:
            return self.get(f"/telemetry/{session_id}/summary")
        except Exception:
            return {"ok": False, "error": "telemetry unavailable"}

    # ------------------------------------------------------------------
    # Oversight queue (Brick 10)
    # ------------------------------------------------------------------

    def oversight_queue(self) -> dict:
        try:
            return self.get("/oversight/queue")
        except Exception:
            return {"items": []}

    def oversight_enqueue(
        self,
        session_id: str,
        reason: str = "manual_review",
        severity: str = "MEDIUM",
        note: str = "",
    ) -> dict:
        return self.post("/oversight/enqueue", {
            "session_id": session_id,
            "reason": reason,
            "severity": severity,
            "note": note,
        })

    # ------------------------------------------------------------------
    # Deployment status (Brick 11)
    # ------------------------------------------------------------------

    def deployment_status(self) -> dict:
        try:
            return self.get("/deployment/status")
        except Exception:
            return {"ok": False, "error": "deployment status unavailable"}

    # ------------------------------------------------------------------
    # Liability log (Brick 12)
    # ------------------------------------------------------------------

    def liability_log(self, session_id: str) -> dict:
        try:
            return self.get(f"/liability/{session_id}")
        except Exception:
            return {"count": 0, "items": []}

    def liability_add(
        self,
        session_id: str,
        *,
        decision_hash: str = "",
        domain: str = "GENERAL",
        risk_level: str = "UNKNOWN",
        responsibility: str = "human",
    ) -> dict:
        return self.post("/liability/log", {
            "session_id":      session_id,
            "decision_hash":   decision_hash,
            "domain":          domain,
            "risk_level":      risk_level,
            "responsibility":  responsibility,
        })
