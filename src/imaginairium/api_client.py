from __future__ import annotations

from typing import Any, Dict, Optional
import asyncio
import random
import time

import httpx

class CommonsClient:
    """
    Async client to Commons with:
    ✅ retry w/ exponential backoff + jitter
    ✅ sane timeouts
    ✅ supports resolve_citations to populate Evidence pane w/ links
    """
    def __init__(self, base_url: str, api_token: str, timeout_s: float = 10.0):
        self.base_url = base_url.rstrip("/")
        self.api_token = api_token
        self.timeout_s = timeout_s

    async def post(self, path: str, payload: Dict[str, Any], max_retries: int = 2) -> Dict[str, Any]:
        url = f"{self.base_url}{path}"
        headers = {"Authorization": f"Bearer {self.api_token}"}

        backoff = 0.35
        last_err: Optional[str] = None
        async with httpx.AsyncClient(timeout=self.timeout_s) as client:
            for attempt in range(max_retries + 1):
                try:
                    r = await client.post(url, headers=headers, json=payload)
                    if r.status_code in (429, 502, 503, 504) and attempt < max_retries:
                        await asyncio.sleep(backoff + random.random() * 0.15)
                        backoff *= 1.7
                        continue
                    r.raise_for_status()
                    return r.json()
                except Exception as e:
                    last_err = str(e)
                    if attempt >= max_retries:
                        raise
                    await asyncio.sleep(backoff + random.random() * 0.15)
                    backoff *= 1.7
        raise RuntimeError(last_err or "commons post failed")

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
                "role": role,
                "provider": provider,
                "model": model,
                "prompt": prompt,
                "system": system,
                "message_type": message_type,
                "resolve_citations": resolve_citations,
                "citation_max": citation_max,
                "max_retries": 1,
            },
        )
