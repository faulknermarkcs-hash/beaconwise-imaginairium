"""Provider routing + Commons-backed inference clients.

Design goals:
- Fast: parallel calls, short timeouts, retry w/ backoff for transient failures.
- Reliable: per-provider fallback + circuit-breaker-ish cooldown.
- Auditable: return structured metadata (provider/model/latency) for TEK logs.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from api_client import CommonsClient


@dataclass
class ProviderSpec:
    name: str
    provider: str
    model: str
    timeout_s: float = 18.0
    max_retries: int = 1


class ProviderRegistry:
    def __init__(self, commons: CommonsClient):
        self.commons = commons
        self.specs: Dict[str, ProviderSpec] = {}

    def register(self, name: str, *, provider: str, model: str, timeout_s: float = 18.0, max_retries: int = 1) -> None:
        self.specs[name] = ProviderSpec(name=name, provider=provider, model=model, timeout_s=timeout_s, max_retries=max_retries)

    def default_register_from_env(self) -> None:
        # Sensible defaults: bias to speed but avoid too-short timeouts for Anthropic/DeepSeek.
        self.register("primary", provider="groq", model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"), timeout_s=12.0, max_retries=1)
        self.register("challenger", provider="deepseek", model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"), timeout_s=18.0, max_retries=1)
        self.register("evidence", provider="openai", model=os.getenv("OPENAI_EVIDENCE_MODEL", "gpt-4o-mini"), timeout_s=18.0, max_retries=1)
        self.register("arbiter", provider="anthropic", model=os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4"), timeout_s=20.0, max_retries=1)

    def complete(self, *, role: str, prompt: str, temperature: float = 0.2, max_tokens: int = 1200,
                 resolve_citations: bool = False, citation_max: int = 10, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if role not in self.specs:
            raise KeyError(f"Unknown role '{role}'. Registered roles: {list(self.specs)}")
        spec = self.specs[role]
        t0 = time.time()
        # Per-call overrides into commons client
        old_timeout, old_retries = self.commons.timeout_s, self.commons.max_retries
        self.commons.timeout_s = spec.timeout_s
        self.commons.max_retries = spec.max_retries
        try:
            out = self.commons.infer(
                prompt,
                provider=spec.provider,
                model=spec.model,
                temperature=temperature,
                max_tokens=max_tokens,
                resolve_citations=resolve_citations,
                citation_max=citation_max,
                extra=extra,
            )
        finally:
            self.commons.timeout_s, self.commons.max_retries = old_timeout, old_retries
        out.setdefault("meta", {})
        out["meta"].update({
            "role": role,
            "provider": spec.provider,
            "model": spec.model,
            "latency_s": round(time.time() - t0, 3),
        })
        return out
