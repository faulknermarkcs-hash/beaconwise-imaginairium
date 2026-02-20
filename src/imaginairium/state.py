# state.py
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional
import time
import hashlib
import json


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    ERROR = "error"
    TIMEOUT = "timeout"
    SKIPPED = "skipped"


@dataclass
class ProviderSpec:
    name: str                 # "openai" | "groq" | "deepseek" | "anthropic" | etc.
    model: str                # model id in your provider adapter
    role: str                 # "primary" | "challenger" | "evidence" | "arbiter"
    timeout_s: float = 15.0
    enabled: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RoutingState:
    """
    Snapshot of routing configuration. IMPORTANT: pass this into worker threads.
    Do NOT read st.session_state inside threads.
    """
    mode: str = "Balanced"              # Fast | Balanced | Strict
    strategy: str = "parallel"          # parallel | sequential | etc.
    providers: List[ProviderSpec] = field(default_factory=list)
    evidence_required: bool = False     # Strict mode True
    arbiter_waits_for_evidence: bool = False  # recommended False
    max_retries: int = 1


@dataclass
class RunContext:
    session_id: str
    workspace_id: str
    user_id: Optional[str] = None
    created_at: float = field(default_factory=time.time)


@dataclass
class StageResult:
    status: StageStatus = StageStatus.PENDING
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    output_text: Optional[str] = None
    error: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration_s(self) -> Optional[float]:
        if self.started_at is None or self.ended_at is None:
            return None
        return max(0.0, self.ended_at - self.started_at)


@dataclass
class RunState:
    """
    UI reads from this. Orchestrator updates this on the main thread
    (or under a lock if you do background updates).
    """
    run_id: str
    prompt: str
    prompt_hash: str
    ctx: RunContext
    routing: RoutingState

    # stage results
    preflight: StageResult = field(default_factory=StageResult)
    primary: StageResult = field(default_factory=StageResult)
    challenger: StageResult = field(default_factory=StageResult)
    evidence: StageResult = field(default_factory=StageResult)
    arbiter: StageResult = field(default_factory=StageResult)
    decision: StageResult = field(default_factory=StageResult)

    telemetry: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)

    def to_json(self) -> str:
        # safe-ish serialization for logs
        def _ser(obj: Any):
            if hasattr(obj, "__dict__"):
                return obj.__dict__
            return str(obj)
        return json.dumps(self, default=_ser, ensure_ascii=False)

    @staticmethod
    def compute_prompt_hash(prompt: str, routing: RoutingState) -> str:
        # include routing knobs so cache keys are stable across config
        payload = {
            "prompt": prompt.strip(),
            "mode": routing.mode,
            "strategy": routing.strategy,
            "providers": [
                {"name": p.name, "model": p.model, "role": p.role, "enabled": p.enabled}
                for p in routing.providers
            ],
            "evidence_required": routing.evidence_required,
            "arbiter_waits_for_evidence": routing.arbiter_waits_for_evidence,
        }
        raw = json.dumps(payload, sort_keys=True).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()
