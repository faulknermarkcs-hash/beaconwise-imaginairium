from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List

from .routing import RoutingStats, choose_providers_for_role


@dataclass
class CallResult:
    role: str
    provider_id: str
    ok: bool
    text: str
    latency_s: float
    error: str = ""


class OrchestratorRunner:
    """Fast, reliability-aware orchestration using parallel + hedged calls."""

    def __init__(
        self,
        *,
        provider_call: Callable[..., Any],
        available_providers: List[str],
        stats: RoutingStats,
        mode: str = "Balanced",
        role_timeout_s: float = 8.0,
        hedge_after_s: float = 2.0,
        max_hedges: int = 1,
    ):
        self._provider_call = provider_call
        self._available = list(available_providers)
        self._stats = stats
        self._mode = mode
        self._role_timeout_s = float(role_timeout_s)
        self._hedge_after_s = float(hedge_after_s)
        self._max_hedges = int(max_hedges)

    async def _invoke(self, provider_id: str, role: str, prompt: str, timeout_s: float) -> CallResult:
        t0 = time.time()
        try:
            res = self._provider_call(provider_id=provider_id, role=role, prompt=prompt, timeout_s=timeout_s)
            if asyncio.iscoroutine(res):
                text = await asyncio.wait_for(res, timeout=timeout_s)
            else:
                text = await asyncio.wait_for(asyncio.to_thread(lambda: res), timeout=timeout_s)
            dt = time.time() - t0
            self._stats.health(provider_id).record_success(dt)
            return CallResult(role=role, provider_id=provider_id, ok=True, text=str(text), latency_s=dt)
        except Exception as e:
            dt = time.time() - t0
            self._stats.health(provider_id).record_failure(str(e))
            return CallResult(role=role, provider_id=provider_id, ok=False, text="", latency_s=dt, error=str(e))

    async def _hedged(self, role: str, prompt: str) -> CallResult:
        ordered = choose_providers_for_role(role=role, available=self._available, stats=self._stats, mode=self._mode)
        if not ordered:
            return CallResult(role=role, provider_id="", ok=False, text="", latency_s=0.0, error="no providers")

        base_timeout = self._role_timeout_s
        tasks: List[asyncio.Task] = [asyncio.create_task(self._invoke(ordered[0], role, prompt, base_timeout))]
        hedges_started = 0
        next_idx = 1

        while True:
            done, pending = await asyncio.wait(
                tasks,
                timeout=self._hedge_after_s if hedges_started < self._max_hedges and next_idx < len(ordered) else base_timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )

            if done:
                finished = [t.result() for t in done]
                ok = next((r for r in finished if r.ok and r.text.strip()), None)
                if ok is not None:
                    for t in pending:
                        t.cancel()
                    return ok

                tasks = list(pending)
                if not tasks and next_idx < len(ordered):
                    tasks.append(asyncio.create_task(self._invoke(ordered[next_idx], role, prompt, base_timeout)))
                    next_idx += 1
                    continue
                if not tasks:
                    return finished[-1]
                continue

            if hedges_started < self._max_hedges and next_idx < len(ordered):
                tasks.append(asyncio.create_task(self._invoke(ordered[next_idx], role, prompt, base_timeout)))
                next_idx += 1
                hedges_started += 1
                continue

            done2, pending2 = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            finished2 = [t.result() for t in done2]
            ok2 = next((r for r in finished2 if r.ok and r.text.strip()), None)
            if ok2 is not None:
                for t in pending2:
                    t.cancel()
                return ok2
            tasks = list(pending2)
            if not tasks:
                return finished2[-1]

    async def run_panel(self, *, prompt: str, roles: List[str], overall_deadline_s: float = 9.5) -> Dict[str, CallResult]:
        t0 = time.time()
        tasks: Dict[str, asyncio.Task] = {role: asyncio.create_task(self._hedged(role, prompt)) for role in roles}
        out: Dict[str, CallResult] = {}
        for role, task in tasks.items():
            remaining = max(0.1, overall_deadline_s - (time.time() - t0))
            try:
                out[role] = await asyncio.wait_for(task, timeout=remaining)
            except Exception as e:
                task.cancel()
                out[role] = CallResult(role=role, provider_id="", ok=False, text="", latency_s=time.time() - t0, error=str(e))
        return out
