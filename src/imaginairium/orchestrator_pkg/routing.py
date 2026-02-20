from __future__ import annotations

import dataclasses
import time
from typing import Dict, Iterable, List, Tuple


@dataclasses.dataclass
class ProviderHealth:
    """Rolling health stats used for routing decisions."""

    ema_latency_s: float = 3.0
    success_rate: float = 0.95
    consecutive_failures: int = 0
    last_error: str = ""
    last_ok_ts: float = 0.0

    def record_success(self, latency_s: float) -> None:
        alpha = 0.25
        self.ema_latency_s = (1 - alpha) * self.ema_latency_s + alpha * max(0.05, float(latency_s))
        self.success_rate = min(0.999, (0.9 * self.success_rate) + 0.1)
        self.consecutive_failures = 0
        self.last_error = ""
        self.last_ok_ts = time.time()

    def record_failure(self, err: str) -> None:
        self.success_rate = max(0.01, (0.9 * self.success_rate))
        self.consecutive_failures += 1
        self.last_error = (err or "")[0:200]

    def score(self, *, prefer_speed: bool, prefer_cost: bool, cost_rank: float = 0.5) -> float:
        """Higher is better."""

        fail_penalty = 1.0 + min(4.0, 0.75 * self.consecutive_failures)
        speed_score = 1.0 / max(0.25, self.ema_latency_s)
        cost_score = 1.0 - max(0.0, min(1.0, float(cost_rank)))
        s = 0.20 * self.success_rate
        if prefer_speed:
            s += 0.55 * speed_score
        if prefer_cost:
            s += 0.25 * cost_score
        return s / fail_penalty


@dataclasses.dataclass
class RoutingStats:
    """Mutable routing stats stored in session state."""

    provider_health: Dict[str, ProviderHealth] = dataclasses.field(default_factory=dict)
    provider_cost_rank: Dict[str, float] = dataclasses.field(default_factory=dict)

    def health(self, provider_id: str) -> ProviderHealth:
        if provider_id not in self.provider_health:
            self.provider_health[provider_id] = ProviderHealth()
        return self.provider_health[provider_id]

    def cost_rank(self, provider_id: str) -> float:
        return float(self.provider_cost_rank.get(provider_id, 0.5))


def choose_providers_for_role(
    *,
    role: str,
    available: Iterable[str],
    stats: RoutingStats,
    mode: str = "Balanced",
) -> List[str]:
    """Return provider IDs ordered by preference for this role."""

    mode_key = (mode or "Balanced").strip().lower()
    prefer_speed = mode_key in {"balanced", "fast", "speed"}
    prefer_cost = mode_key in {"balanced", "cheap", "cost"}

    scored: List[Tuple[float, str]] = []
    for pid in available:
        scored.append((stats.health(pid).score(prefer_speed=prefer_speed, prefer_cost=prefer_cost, cost_rank=stats.cost_rank(pid)), pid))
    scored.sort(reverse=True, key=lambda x: x[0])
    ordered = [pid for _s, pid in scored]

    r = (role or "").strip().lower()
    if "evid" in r or "arb" in r:
        ordered = sorted(ordered, key=lambda pid: (-stats.health(pid).success_rate, stats.health(pid).ema_latency_s, stats.cost_rank(pid)))

    return ordered
