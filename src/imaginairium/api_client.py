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


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class CommonsError(Exception):
    """Raised when a Commons API call fails (non-2xx or network error)."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Internal sync-runner helper
# ---------------------------------------------------------------------------

def _run(coro):
    """Run an async coroutine from sync context."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Inside an existing event loop (e.g. some test harnesses) — use nest_asyncio.
            import nest_asyncio  # type: ignore
            nest_asyncio.apply()
            return loop.run_until_complete(coro)
        return loop.run_until_complete(coro)
    except RuntimeError:
        return asyncio.run(coro)


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

class CommonsClient:
    """
    HTTP client to the Commons (imaginairium-commons) backend.

    Constructor accepts both ``bearer_token`` and the legacy ``api_token``
    keyword; ``bearer_token`` wins when both are supplied.
    """

    def __init__(
        self,
        base_url: str,
        bearer_token: str = "",
        api_token: str = "",        # legacy alias — bearer_token takes precedence
        timeout_s: float = 20.0,
        max_retries: int = 2,
    ):
        self.base_url    = base_url.rstrip("/")
        self.api_token   = bearer_token or api_token   # bearer_token wins
        self.timeout_s   = timeout_s
        self.max_retries = max_retries

    # ── low-level async helpers ───────────────────────────────────────────────

    async def _post_async(
        self,
        path: str,
        payload: Dict[str, Any],
        *,
        max_retries: Optional[int] = None,
        raw: bool = False,
        httpx_timeout: Optional[float] = None,
    ):
        """POST to *path*. Returns parsed JSON dict, or raw bytes if raw=True.
        httpx_timeout overrides self.timeout_s — use for inference calls where
        the provider response time exceeds the default client timeout.
        """
        url     = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        retries = self.max_retries if max_retries is None else max_retries

        backoff   = 0.35
        last_exc: Optional[Exception] = None

        _eff_timeout = httpx_timeout if httpx_timeout is not None else self.timeout_s
        async with httpx.AsyncClient(timeout=_eff_timeout) as client:
            for attempt in range(retries + 1):
                try:
                    r = await client.post(url, headers=headers, json=payload)
                    if r.status_code in (429, 502, 503, 504) and attempt < retries:
                        await asyncio.sleep(backoff + random.random() * 0.15)
                        backoff *= 1.7
                        continue
                    if not r.is_success:
                        raise CommonsError(
                            f"Commons {r.status_code}: {r.text[:300]}",
                            status_code=r.status_code,
                        )
                    return r.content if raw else r.json()
                except CommonsError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    # Give meaningful names to opaque httpx exceptions
                    exc_type = type(exc).__name__
                    exc_msg  = str(exc) or exc_type
                    if "Timeout" in exc_type or "timeout" in exc_type.lower():
                        exc_msg = f"{exc_type} waiting for Commons response on {path}"
                    elif "Connect" in exc_type:
                        exc_msg = f"Cannot connect to Commons at {self.base_url}{path}: {exc_msg}"
                    if attempt >= retries:
                        raise CommonsError(exc_msg) from exc
                    await asyncio.sleep(backoff + random.random() * 0.15)
                    backoff *= 1.7

        raise CommonsError(str(last_exc) if last_exc else "commons post failed")

    async def _get_async(
        self,
        path: str,
        *,
        params: Optional[Dict[str, Any]] = None,
        max_retries: Optional[int] = None,
        raw: bool = False,
    ):
        """GET *path*. Returns parsed JSON dict, or raw bytes if raw=True."""
        url     = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        retries = self.max_retries if max_retries is None else max_retries

        backoff   = 0.35
        last_exc: Optional[Exception] = None

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(retries + 1):
                try:
                    r = await client.get(url, headers=headers, params=params or {})
                    if r.status_code in (429, 502, 503, 504) and attempt < retries:
                        await asyncio.sleep(backoff + random.random() * 0.15)
                        backoff *= 1.7
                        continue
                    if not r.is_success:
                        raise CommonsError(
                            f"Commons {r.status_code}: {r.text[:300]}",
                            status_code=r.status_code,
                        )
                    return r.content if raw else r.json()
                except CommonsError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt >= retries:
                        raise CommonsError(str(exc)) from exc
                    await asyncio.sleep(backoff + random.random() * 0.15)
                    backoff *= 1.7

        raise CommonsError(str(last_exc) if last_exc else "commons get failed")

    # ── public sync API ───────────────────────────────────────────────────────

    def post(self, path: str, payload: Dict[str, Any], max_retries: Optional[int] = None, httpx_timeout: Optional[float] = None) -> Dict[str, Any]:
        """Generic POST — returns JSON dict."""
        return _run(self._post_async(path, payload, max_retries=max_retries, httpx_timeout=httpx_timeout))

    def get(self, path: str, params: Optional[Dict[str, Any]] = None, max_retries: Optional[int] = None) -> Dict[str, Any]:
        """Generic GET — returns JSON dict."""
        return _run(self._get_async(path, params=params, max_retries=max_retries))

    # ── Session lifecycle ─────────────────────────────────────────────────────

    def start_session(self, space_id: str, title: str = "") -> Dict[str, Any]:
        """
        POST /sessions/ — create a new deliberation session.
        Returns dict with at least {"session_id": "..."}.
        """
        return self.post("/sessions/", {"space_id": space_id, "title": title})

    def post_message(
        self,
        session_id: str,
        content: str,
        role: str,
        provider: str = "human",
        message_type: str = "comment",
        model: Optional[str] = None,
        reply_to: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """POST /sessions/{id}/messages — post a freeform thread message."""
        payload: Dict[str, Any] = {
            "role":         role,
            "provider":     provider,
            "message_type": message_type,
            "content":      content,
        }
        if model:
            payload["model"] = model
        if reply_to:
            payload["reply_to"] = reply_to
        return self.post(f"/sessions/{session_id}/messages", payload)

    def list_session_messages(self, session_id: str) -> Any:
        """GET /sessions/{id}/messages — returns list of message dicts."""
        return self.get(f"/sessions/{session_id}/messages")

    # ── Governed inference ────────────────────────────────────────────────────

    def infer(
        self,
        session_id: str,
        role: str,
        prompt: str,
        system: str = "",
        provider: str = "groq",
        model: Optional[str] = None,
        message_type: Optional[str] = None,
        resolve_citations: bool = False,
        citation_max: int = 10,
        timeout_s: Optional[float] = None,
        max_retries: int = 1,
    ) -> Dict[str, Any]:
        """
        POST /sessions/{id}/inference — governed model call.
        Returns dict with 'text', 'provider', 'model', 'role', 'epack', etc.
        The caller should read result['text'] for the response body.
        """
        payload: Dict[str, Any] = {
            "role":              role,
            "provider":          provider,
            "prompt":            prompt,
            "system":            system,
            "message_type":      message_type,
            "resolve_citations": resolve_citations,
            "citation_max":      citation_max,
            "max_retries":       max_retries,
        }
        if model:
            payload["model"] = model
        if timeout_s is not None:
            payload["timeout_s"] = timeout_s

        # httpx connection must outlive the provider call inside Commons
        # Formula: provider_timeout + 15s for Commons processing + network round-trip
        _prov_t  = timeout_s if timeout_s is not None else 60.0
        _http_t  = _prov_t + 15.0
        result = self.post(f"/sessions/{session_id}/inference", payload, httpx_timeout=_http_t)
        # Normalise: app.py reads result["response"], inference route returns "text"
        if "response" not in result and "text" in result:
            result["response"] = result["text"]
        return result

    # ── Legacy governed_inference (async, for any callers that await it) ──────

    async def governed_inference(
        self,
        session_id: str,
        role: str,
        provider: str,
        model: str,
        prompt: str,
        system: str = "",
        message_type: Optional[str] = None,
        resolve_citations: bool = False,
        citation_max: int = 10,
    ) -> Dict[str, Any]:
        """Async variant kept for backward-compatibility."""
        return await self._post_async(
            f"/sessions/{session_id}/inference",
            {
                "role":              role,
                "provider":          provider,
                "model":             model,
                "prompt":            prompt,
                "system":            system,
                "message_type":      message_type,
                "resolve_citations": resolve_citations,
                "citation_max":      citation_max,
                "max_retries":       1,
            },
        )

    # ── Audit / EPACK export ──────────────────────────────────────────────────

    def audit_export_chain(self, session_id: str) -> Dict[str, Any]:
        """GET /audit/chain/{session_id} — EPACK block chain for a session."""
        return self.get(f"/audit/chain/{session_id}")

    def audit_export_keys(self) -> Dict[str, Any]:
        """GET /audit/keys — public key registry for signature verification."""
        return self.get("/audit/keys")

    def get_auditor_bundle(self, session_id: str) -> bytes:
        """
        GET /audit/bundle/{session_id} — download full audit ZIP bundle.
        Returns raw bytes (application/zip).
        Falls back to assembling a JSON bundle from chain + keys if the
        Commons version doesn't yet expose /audit/bundle/*.
        """
        try:
            return _run(self._get_async(f"/audit/bundle/{session_id}", raw=True))
        except CommonsError as e:
            if e.status_code == 404:
                # Commons doesn't have the bundle endpoint yet — build a
                # lightweight JSON stand-in so the caller still gets bytes.
                chain = self.audit_export_chain(session_id)
                try:
                    keys = self.audit_export_keys()
                except Exception:
                    keys = {}
                bundle = json.dumps({"chain": chain, "keys": keys}, indent=2)
                return bundle.encode("utf-8")
            raise

    # ── TE-CL server telemetry ────────────────────────────────────────────────

    def get_tecl_bundle(self, epack_id: str) -> bytes:
        """
        GET /tecl/bundle/{epack_id} — download TE-CL artifact ZIP.
        Returns raw bytes, or raises CommonsError (caller should catch).
        """
        return _run(self._get_async(f"/tecl/bundle/{epack_id}", raw=True))

    def get_tecl_events(
        self,
        epack_id: str,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """
        GET /tecl/events/{epack_id} — stream of TE-CL stage events.
        Returns dict with 'events' list (may be empty if endpoint not implemented).
        """
        try:
            return self.get(f"/tecl/events/{epack_id}", params={"limit": limit})
        except CommonsError:
            return {"events": []}

