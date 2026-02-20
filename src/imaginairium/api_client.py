from __future__ import annotations

from typing import Any, Dict, Optional
import asyncio
import random

import httpx


class CommonsError(Exception):
    """Raised when a Commons API call fails (non-2xx or network error)."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


class CommonsClient:
    """
    Async client to Commons with:
    ✅ retry w/ exponential backoff + jitter
    ✅ sane timeouts
    ✅ supports resolve_citations to populate Evidence pane w/ links
    """

    def __init__(
        self,
        base_url: str,
        bearer_token: str = "",
        api_token: str = "",          # legacy alias — bearer_token takes precedence
        timeout_s: float = 10.0,
        max_retries: int = 2,
    ):
        self.base_url    = base_url.rstrip("/")
        # Accept either kwarg; bearer_token wins if both supplied
        self.api_token   = bearer_token or api_token
        self.timeout_s   = timeout_s
        self.max_retries = max_retries

    async def post(self, path: str, payload: Dict[str, Any], max_retries: Optional[int] = None) -> Dict[str, Any]:
        url     = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        retries = self.max_retries if max_retries is None else max_retries

        backoff  = 0.35
        last_exc: Optional[Exception] = None

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(retries + 1):
                try:
                    r = await client.post(url, headers=headers, json=payload)
                    if r.status_code in (429, 502, 503, 504) and attempt < retries:
                        await asyncio.sleep(backoff + random.random() * 0.15)
                        backoff *= 1.7
                        continue
                    if not r.is_success:
                        raise CommonsError(
                            f"Commons returned HTTP {r.status_code}: {r.text[:300]}",
                            status_code=r.status_code,
                        )
                    return r.json()
                except CommonsError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt >= retries:
                        raise CommonsError(str(exc)) from exc
                    await asyncio.sleep(backoff + random.random() * 0.15)
                    backoff *= 1.7

        raise CommonsError(str(last_exc) if last_exc else "commons post failed")

    async def get(self, path: str, max_retries: Optional[int] = None) -> Dict[str, Any]:
        """GET helper — mirrors post() retry logic."""
        url     = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_token}"}
        retries = self.max_retries if max_retries is None else max_retries

        backoff  = 0.35
        last_exc: Optional[Exception] = None

        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(retries + 1):
                try:
                    r = await client.get(url, headers=headers)
                    if r.status_code in (429, 502, 503, 504) and attempt < retries:
                        await asyncio.sleep(backoff + random.random() * 0.15)
                        backoff *= 1.7
                        continue
                    if not r.is_success:
                        raise CommonsError(
                            f"Commons returned HTTP {r.status_code}: {r.text[:300]}",
                            status_code=r.status_code,
                        )
                    return r.json()
                except CommonsError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt >= retries:
                        raise CommonsError(str(exc)) from exc
                    await asyncio.sleep(backoff + random.random() * 0.15)
                    backoff *= 1.7

        raise CommonsError(str(last_exc) if last_exc else "commons get failed")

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
        return await self.post(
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
