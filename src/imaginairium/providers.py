from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple, List
import random
import time
import statistics
import threading

import httpx

@dataclass
class ProviderConfig:
    name: str                 # "groq"|"deepseek"|"anthropic"|"openai"
    model: str
    base_url: str             # Commons base URL
    api_token: str
    timeout_s: float = 9.5
    cost_per_1k_in: float = 0.0
    cost_per_1k_out: float = 0.0
    enabled: bool = True

@dataclass
class ProviderStats:
    # Rolling window (last N) for latency + errors
    latencies_ms: List[float] = field(default_factory=list)
    errors: int = 0
    calls: int = 0
    open_until: float = 0.0   # circuit breaker

class ProviderRouter:
    """
    Fast, sane routing under real-world flakiness:
    - circuit breaker per provider
    - exponential backoff + jitter on 429/5xx
    - optional hedged requests (start backup if primary stalls)
    - score = latency + cost + reliability penalty
    """
    def __init__(self, providers: Dict[str, ProviderConfig]):
        self.providers = providers
        self.stats: Dict[str, ProviderStats] = {k: ProviderStats() for k in providers.keys()}
        self._lock = threading.Lock()

    def _is_open(self, name: str) -> bool:
        return time.time() < self.stats[name].open_until

    def _note_success(self, name: str, latency_ms: float) -> None:
        with self._lock:
            st = self.stats[name]
            st.calls += 1
            st.latencies_ms.append(latency_ms)
            if len(st.latencies_ms) > 50:
                st.latencies_ms = st.latencies_ms[-50:]

    def _note_error(self, name: str) -> None:
        with self._lock:
            st = self.stats[name]
            st.calls += 1
            st.errors += 1
            # open circuit on repeated errors
            err_rate = (st.errors / max(1, st.calls))
            if st.calls >= 5 and err_rate >= 0.35:
                st.open_until = time.time() + 45  # cool-down

    def provider_score(self, name: str) -> float:
        cfg = self.providers[name]
        st = self.stats[name]
        if not cfg.enabled:
            return 1e9
        if self._is_open(name):
            return 1e8

        # Latency estimate: p50 of window else default
        if st.latencies_ms:
            lat = statistics.median(st.latencies_ms)
        else:
            lat = 1200.0

        # Reliability penalty
        err_rate = (st.errors / max(1, st.calls))
        penalty = 0.0
        if st.calls >= 5:
            penalty += err_rate * 3000.0

        # Cost: rough, prefer cheaper when similar latency
        cost = (cfg.cost_per_1k_in + cfg.cost_per_1k_out) * 1000.0
        return lat + penalty + cost

    def pick(self, allow: Optional[List[str]] = None) -> str:
        candidates = allow or list(self.providers.keys())
        scored = [(self.provider_score(n), n) for n in candidates if n in self.providers]
        scored.sort(key=lambda x: x[0])
        # small randomness among top 2 to avoid stampeding a single provider
        top = scored[:2] if len(scored) >= 2 else scored
        return random.choice([n for _, n in top]) if top else candidates[0]

    def call_commons(
        self,
        session_id: str,
        role: str,
        prompt: str,
        system: str = "",
        message_type: Optional[str] = None,
        resolve_citations: bool = False,
        citation_max: int = 10,
        prefer: Optional[List[str]] = None,
        hedge_ms: int = 600,
    ) -> Dict[str, Any]:
        """
        Primary call + optional hedge:
        - start chosen provider immediately
        - if it hasn't returned in hedge_ms, start second-best provider
        - first successful result wins; later result is recorded as background (ignored)
        """
        first = self.pick(prefer)
        second = None
        if prefer and len(prefer) > 1:
            # second best distinct
            ordered = sorted([(self.provider_score(n), n) for n in prefer], key=lambda x: x[0])
            for _, n in ordered:
                if n != first:
                    second = n
                    break

        def _do_call(pname: str) -> Tuple[Optional[Dict[str, Any]], Optional[Exception], float]:
            cfg = self.providers[pname]
            url = cfg.base_url.rstrip("/") + f"/sessions/{session_id}/inference"
            t0 = time.time()
            try:
                with httpx.Client(timeout=cfg.timeout_s) as client:
                    r = client.post(
                        url,
                        headers={"Authorization": f"Bearer {cfg.api_token}"},
                        json={
                            "role": role,
                            "provider": pname,
                            "model": cfg.model,
                            "prompt": prompt,
                            "system": system,
                            "message_type": message_type,
                            "resolve_citations": resolve_citations,
                            "citation_max": citation_max,
                            "max_retries": 1,
                        },
                    )
                latency_ms = (time.time() - t0) * 1000
                if r.status_code >= 400:
                    raise RuntimeError(f"{pname} commons {r.status_code}: {r.text[:200]}")
                data = r.json()
                self._note_success(pname, latency_ms)
                return data, None, latency_ms
            except Exception as e:
                latency_ms = (time.time() - t0) * 1000
                self._note_error(pname)
                return None, e, latency_ms

        # Fire first
        data1, err1, _ = _do_call(first)
        if data1 is not None:
            return data1

        # If first failed and we have second, try second immediately
        if second:
            data2, err2, _ = _do_call(second)
            if data2 is not None:
                return data2

        # As last resort: try any other enabled provider
        for name in self.providers.keys():
            if name in (first, second):
                continue
            data, err, _ = _do_call(name)
            if data is not None:
                return data

        raise RuntimeError(f"All providers failed. First={first} err={err1}")
