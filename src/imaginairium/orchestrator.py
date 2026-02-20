# orchestrator.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple
import time
import uuid
import concurrent.futures

from state import RunContext, RoutingState, RunState, StageResult, StageStatus, ProviderSpec
from providers import ProviderRegistry


@dataclass
class OrchestratorConfig:
    # stage defaults / budgets
    preflight_timeout_s: float = 2.0
    decision_timeout_s: float = 2.0


class Orchestrator:
    """
    Thread-safe orchestration pattern:
    - snapshot routing/config BEFORE launching threads
    - never touches streamlit session_state inside worker threads
    - can run partial lanes and late-bind evidence
    """
    def __init__(self, registry: ProviderRegistry, config: Optional[OrchestratorConfig] = None):
        self.registry = registry
        self.cfg = config or OrchestratorConfig()

    def new_run(self, *, prompt: str, ctx: RunContext, routing: RoutingState) -> RunState:
        run_id = str(uuid.uuid4())
        ph = RunState.compute_prompt_hash(prompt, routing)
        return RunState(run_id=run_id, prompt=prompt, prompt_hash=ph, ctx=ctx, routing=routing)

    def run(self, state: RunState) -> RunState:
        # ---- Preflight ----
        self._mark_running(state.preflight)
        try:
            # add any prompt normalization / policy tagging here
            state.preflight.output_text = "ok"
            self._mark_done(state.preflight)
        except Exception as e:
            self._mark_error(state.preflight, str(e))
            state.errors.append(f"preflight: {e}")
            return state

        # ---- Build role->spec map (enabled only) ----
        role_specs: Dict[str, ProviderSpec] = {}
        for spec in state.routing.providers:
            if spec.enabled:
                role_specs[spec.role] = spec

        # helper to call a provider in a thread
        def _call_provider(role: str, spec: ProviderSpec) -> Tuple[str, str]:
            client = self.registry.get(spec.name)
            return role, client.complete(model=spec.model, prompt=state.prompt, timeout_s=spec.timeout_s, meta=spec.meta)

        # ---- Parallel lanes: primary + challenger + evidence ----
        # Note: you can switch to asyncio if your provider libs are async.
        futures: Dict[str, concurrent.futures.Future] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            for role in ("primary", "challenger", "evidence"):
                if role in role_specs:
                    fut = ex.submit(_call_provider, role, role_specs[role])
                    futures[role] = fut
                    self._stage_set_running(state, role, role_specs[role])

            # collect primary + challenger first (so arbiter can start early)
            self._collect_one(state, "primary", futures.get("primary"), role_specs.get("primary"))
            self._collect_one(state, "challenger", futures.get("challenger"), role_specs.get("challenger"))

            # start arbiter ASAP (don’t wait on evidence unless configured)
            if "arbiter" in role_specs:
                if state.routing.arbiter_waits_for_evidence and "evidence" in futures:
                    self._collect_one(state, "evidence", futures.get("evidence"), role_specs.get("evidence"))
                arb_fut = ex.submit(_call_provider, "arbiter", role_specs["arbiter"])
                futures["arbiter"] = arb_fut
                self._stage_set_running(state, "arbiter", role_specs["arbiter"])

            # now collect evidence if still pending
            if "evidence" in futures and state.evidence.status in (StageStatus.RUNNING, StageStatus.PENDING):
                self._collect_one(state, "evidence", futures.get("evidence"), role_specs.get("evidence"))

            # collect arbiter
            self._collect_one(state, "arbiter", futures.get("arbiter"), role_specs.get("arbiter"))

        # ---- Evidence gating (Strict mode) ----
        if state.routing.evidence_required and state.evidence.status not in (StageStatus.DONE,):
            state.decision.status = StageStatus.SKIPPED
            state.decision.output_text = "Decision withheld: evidence stage did not complete."
            return state

        # ---- Decision assembly (local, fast) ----
        self._mark_running(state.decision)
        try:
            state.decision.output_text = self._assemble_decision(state)
            self._mark_done(state.decision)
        except Exception as e:
            self._mark_error(state.decision, str(e))
            state.errors.append(f"decision: {e}")

        return state

    # ---------------- internals ----------------

    def _assemble_decision(self, state: RunState) -> str:
        # Keep it dumb/simple here; your UI already formats the decision record.
        parts = []
        for role in ("primary", "challenger", "evidence", "arbiter"):
            sr: StageResult = getattr(state, role)
            if sr.status == StageStatus.DONE and sr.output_text:
                parts.append(f"## {role.upper()} ({sr.provider}/{sr.model})\n{sr.output_text}")
            elif sr.status in (StageStatus.TIMEOUT, StageStatus.ERROR):
                parts.append(f"## {role.upper()}\n[{sr.status}] {sr.error or ''}".strip())
        return "\n\n".join(parts).strip()

    def _stage_set_running(self, state: RunState, role: str, spec: ProviderSpec) -> None:
        sr: StageResult = getattr(state, role)
        sr.status = StageStatus.RUNNING
        sr.started_at = time.time()
        sr.provider = spec.name
        sr.model = spec.model

    def _collect_one(
        self,
        state: RunState,
        role: str,
        fut: Optional[concurrent.futures.Future],
        spec: Optional[ProviderSpec],
    ) -> None:
        if fut is None:
            # role not enabled
            sr: StageResult = getattr(state, role)
            if sr.status == StageStatus.PENDING:
                sr.status = StageStatus.SKIPPED
            return

        sr: StageResult = getattr(state, role)
        timeout_s = spec.timeout_s if spec else 10.0
        try:
            role_name, text = fut.result(timeout=timeout_s)
            sr.output_text = text
            sr.ended_at = time.time()
            sr.status = StageStatus.DONE
        except concurrent.futures.TimeoutError:
            sr.ended_at = time.time()
            sr.status = StageStatus.TIMEOUT
            sr.error = f"Timed out after {timeout_s:.1f}s"
        except Exception as e:
            sr.ended_at = time.time()
            sr.status = StageStatus.ERROR
            sr.error = str(e)

    def _mark_running(self, stage: StageResult) -> None:
        stage.status = StageStatus.RUNNING
        stage.started_at = time.time()

    def _mark_done(self, stage: StageResult) -> None:
        stage.status = StageStatus.DONE
        stage.ended_at = time.time()

    def _mark_error(self, stage: StageResult, msg: str) -> None:
        stage.status = StageStatus.ERROR
        stage.error = msg
        stage.ended_at = time.time()
