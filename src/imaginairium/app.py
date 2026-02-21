from __future__ import annotations

"""
  UX goals:
- Make governance state obvious at all times (context bar).
- Keep primary workflow simple (ask → governed turn → review).
- Progressive disclosure for transparency (events/audit details when needed).
- One-click auditor handoff (demo bundle + copy instructions).
"""

import io
import json
import os
import time
from datetime import datetime, timezone
import zipfile
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from imaginairium.role_utils import normalize_messages, select_by_role, latest_by_role

# ── Timestamp parsing (robust run filtering) ──────────────────────────────────
def _parse_ts(val: Any) -> Optional[float]:
    """Return unix seconds from ISO8601 or epoch seconds/ms; None if unknown."""
    if val is None:
        return None
    if isinstance(val, (int, float)):
        # heuristics: ms vs s
        return float(val) / 1000.0 if float(val) > 1e12 else float(val)
    s = str(val).strip()
    if not s:
        return None
    # epoch in string
    if s.isdigit():
        f = float(s)
        return f / 1000.0 if f > 1e12 else f
    # ISO normalize Z
    try:
        if s.endswith("Z"):
            s2 = s[:-1] + "+00:00"
        else:
            s2 = s
        from datetime import datetime
        dt = datetime.fromisoformat(s2)
        if dt.tzinfo is None:
            # assume UTC
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except Exception:
        return None

def _ts_ge(a: Any, b: Any) -> bool:
    pa = _parse_ts(a)
    pb = _parse_ts(b)
    if pa is None or pb is None:
        # fall back to lex compare as last resort
        return str(a or "") >= str(b or "")
    return pa >= pb

# ── Disagreement Telemetry Engine ─────────────────────────────────────────────

def _compute_telemetry(role_responses: Dict[str, str]) -> Dict[str, Any]:
    """
    Compute disagreement and consensus metrics from role response texts.
    Pure text-signal analysis — no additional LLM calls required.

    Metrics produced:
      divergence_score   0-100  Primary vs Challenger semantic opposition
      evidence_confidence       weighted mean of [HIGH/MOD/LOW] tags in Evidence
      consensus_score    0-100  How strongly Arbiter converged vs stayed uncertain
      reasoning_entropy         Lexical diversity across all 4 responses (0-1)
      flags                     List of governance alerts
    """
    import re, math

    primary   = role_responses.get("Primary", "")
    challenger = role_responses.get("Challenger", "")
    evidence  = role_responses.get("Evidence", "")
    arbiter   = role_responses.get("Arbiter", "")

    flags: List[str] = []

    # ── Divergence: Challenger opposition strength ──────────────────────────
    # Signals: adversarial keywords, negation density, explicit refutations
    opposition_patterns = [
        r"\bincorrect\b", r"\bmissed\b", r"\bfails to\b", r"\bignores\b",
        r"\bcritical gap\b", r"\bweak\w*\b", r"\boverlook\w*\b",
        r"\bdisagree\w*\b", r"\bcontradicts\b", r"\brefut\w*\b",
        r"\bnot supported\b", r"\bflawed\b", r"\berror\b",
        r"\balternative hypothesis\b", r"\bcompeting diagnosis\b",
    ]
    opp_hits = sum(
        len(re.findall(p, challenger.lower()))
        for p in opposition_patterns
    )
    # Normalise: 0 hits → 0, 15+ hits → 100
    divergence_score = min(100, int((opp_hits / 15) * 100))
    if divergence_score >= 70:
        flags.append("⚠ High Primary-Challenger divergence — competing diagnoses present")
    elif divergence_score <= 15:
        flags.append("ℹ Low Challenger opposition — possible echo-chamber risk")

    # ── Evidence confidence distribution ───────────────────────────────────
    high_n = len(re.findall(r"\[HIGH\]", evidence, re.IGNORECASE))
    mod_n  = len(re.findall(r"\[MOD\]",  evidence, re.IGNORECASE))
    low_n  = len(re.findall(r"\[LOW\]",  evidence, re.IGNORECASE))
    total_tags = high_n + mod_n + low_n or 1
    evidence_confidence = round((high_n * 1.0 + mod_n * 0.5 + low_n * 0.1) / total_tags, 2)
    recalled_n  = len(re.findall(r"\[RECALLED\]",  evidence, re.IGNORECASE))
    verified_n  = len(re.findall(r"\[VERIFIED\]",  evidence, re.IGNORECASE))
    if recalled_n > verified_n:
        flags.append("⚠ Evidence leans on RECALLED citations — verification recommended")

    # ── Consensus score: Arbiter decisiveness ──────────────────────────────
    uncertainty_patterns = [
        r"\buncertain\w*\b", r"\bunclear\b", r"\bcannot exclude\b",
        r"\bmay\b", r"\bmight\b", r"\bcould\b", r"\bpossibly\b",
        r"\bpotentially\b", r"\bmore information\b", r"\bfurther testing\b",
        r"\bremains unclear\b",
    ]
    confidence_patterns = [
        r"\bdefinitively\b", r"\bclearly\b", r"\bstrongly\b",
        r"\bmost likely\b", r"\bevidence supports\b", r"\bconclusion\b",
        r"\bfinal answer\b", r"\bmandate\b", r"\bconfirm\w*\b",
    ]
    unc_hits = sum(len(re.findall(p, arbiter.lower())) for p in uncertainty_patterns)
    conf_hits = sum(len(re.findall(p, arbiter.lower())) for p in confidence_patterns)
    total_signals = unc_hits + conf_hits or 1
    consensus_score = min(100, int((conf_hits / total_signals) * 100))
    if consensus_score < 35:
        flags.append("⚠ Low Arbiter consensus — deliberation unresolved, human review critical")
    elif consensus_score >= 75:
        flags.append("✓ Strong Arbiter consensus reached")

    # ── Reasoning entropy: lexical diversity across all roles ──────────────
    def _token_set(text: str) -> set:
        return set(re.findall(r"\b[a-z]{4,}\b", text.lower()))

    sets = [_token_set(t) for t in [primary, challenger, evidence, arbiter] if t]
    if len(sets) >= 2:
        all_tokens = set.union(*sets)
        intersection = set.intersection(*sets)
        entropy = round(1.0 - (len(intersection) / len(all_tokens)), 3) if all_tokens else 0.0
    else:
        entropy = 0.0

    if entropy < 0.5:
        flags.append("ℹ Low reasoning diversity — models may share similar training priors")

    # ── Arbiter confidence label extraction ────────────────────────────────
    conf_match = re.search(r"CONFIDENCE LEVEL[:\s]+\[?(HIGH|MOD|LOW)\]?", arbiter, re.IGNORECASE)
    arbiter_confidence_label = conf_match.group(1).upper() if conf_match else "UNKNOWN"

    return {
        "divergence_score":        divergence_score,
        "evidence_confidence":     evidence_confidence,
        "consensus_score":         consensus_score,
        "reasoning_entropy":       entropy,
        "arbiter_confidence_label": arbiter_confidence_label,
        "evidence_tags":           {"HIGH": high_n, "MOD": mod_n, "LOW": low_n},
        "citation_tags":           {"VERIFIED": verified_n, "RECALLED": recalled_n},
        "flags":                   flags,
    }


def _render_telemetry_bar(tel: Dict[str, Any]) -> None:
    """Render disagreement telemetry inline after deliberation completes."""
    div  = tel["divergence_score"]
    cons = tel["consensus_score"]
    ent  = tel["reasoning_entropy"]
    conf_label = tel["arbiter_confidence_label"]
    ev_tags = tel["evidence_tags"]
    cite_tags = tel["citation_tags"]
    flags = tel["flags"]

    def _bar_color(score: int, invert: bool = False) -> str:
        if invert:
            score = 100 - score
        if score >= 70: return "#e05c5c"
        if score >= 40: return "#f0a500"
        return "#5bc45b"

    def _gauge(label: str, value: int, color: str, suffix: str = "") -> str:
        return (
            f'<div style="margin-bottom:8px;">'            f'<div style="display:flex;justify-content:space-between;font-size:0.78em;margin-bottom:3px;">'            f'<span style="color:#aaa;">{label}</span>'            f'<span style="color:{color};font-weight:600;">{value}{suffix}</span></div>'            f'<div style="background:#1a1a1a;border-radius:4px;height:6px;">'            f'<div style="background:{color};width:{value}%;height:6px;border-radius:4px;transition:width 0.4s;"></div>'            f'</div></div>'
        )

    div_color  = _bar_color(div)
    cons_color = _bar_color(cons, invert=False) if cons >= 40 else "#e05c5c"
    ent_pct    = int(ent * 100)

    conf_colors = {"HIGH": "#5bc45b", "MOD": "#f0a500", "LOW": "#e05c5c", "UNKNOWN": "#666"}
    conf_color  = conf_colors.get(conf_label, "#666")

    st.markdown("---")
    st.markdown(
        '<div style="font-size:0.82em;font-weight:700;color:#888;letter-spacing:0.08em;margin-bottom:8px;">'
        '📊 DELIBERATION TELEMETRY</div>',
        unsafe_allow_html=True,
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(
            _gauge("Challenger Opposition Signal ⓘ", div, div_color, "%") +
            _gauge("Arbiter Decisiveness Signal ⓘ", cons, cons_color, "%"),
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            _gauge("Lexical Diversity (4 roles) ⓘ", ent_pct, "#5b9bd5", "%") +
            f'<div style="font-size:0.78em;color:#aaa;margin-top:4px;">'
            f'Evidence tags: <span style="color:#5bc45b;">{ev_tags["HIGH"]}×HIGH</span> · '
            f'<span style="color:#f0a500;">{ev_tags["MOD"]}×MOD</span> · '
            f'<span style="color:#e05c5c;">{ev_tags["LOW"]}×LOW</span></div>',
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f'<div style="font-size:0.78em;color:#aaa;margin-bottom:6px;">Arbiter Self-Reported ⓘ</div>'            f'<div style="font-size:1.6em;font-weight:800;color:{conf_color};margin-bottom:4px;">{conf_label}</div>'            f'<div style="font-size:0.75em;color:#555;">'
            f'✓ {cite_tags["VERIFIED"]} verified · ⚡ {cite_tags["RECALLED"]} recalled</div>',
            unsafe_allow_html=True,
        )

    if flags:
        for flag in flags:
            color = "#e05c5c" if "⚠" in flag else ("#5bc45b" if "✓" in flag else "#888")
            st.markdown(
                f'<div style="font-size:0.78em;color:{color};margin-top:4px;padding:4px 8px;'
                f'background:rgba(255,255,255,0.03);border-left:2px solid {color};border-radius:0 4px 4px 0;">'                f'{flag}</div>',
                unsafe_allow_html=True,
            )


import streamlit as st
import streamlit.components.v1 as components

from imaginairium.api_client import CommonsClient, CommonsError




def _try_download_full_bundle_via_commons(client, session_id: str) -> Optional[bytes]:
    """Prefer server-side bundle to avoid assembly differences."""
    try:
        if hasattr(client, "get_auditor_bundle"):
            return client.get_auditor_bundle(session_id)
    except Exception:
        return None
    return None


def _fetch_tecl_bundle_bytes(client: CommonsClient, epack_id: str) -> bytes | None:
    """Try to fetch TE-CL artifacts as a ZIP from Commons. Returns None if unavailable."""
    try:
        return client.get_tecl_bundle(epack_id)
    except Exception:
        return None
APP_VERSION = os.environ.get("IMAGINAIRIUM_UI_VERSION", "v12-uxlayout")


# ═══════════════════════════════════════════════════════════════════════════
# MODEL ROUTING INFRASTRUCTURE — regulator-grade model selection + failover
# ═══════════════════════════════════════════════════════════════════════════

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
import random

@dataclass(frozen=True)
class ModelSpec:
    """Immutable model specification with cost/latency/reliability tiers."""
    provider: str              # "groq" | "openai" | "deepseek" | "anthropic"
    model: str                 # "llama-3.3-70b-versatile" etc.
    version: str = ""          # optional: "2026-01-15"
    cost_tier: int = 2         # 1=cheapest ... 5=most expensive
    latency_tier: int = 2      # 1=fastest ... 5=slowest
    reliability: int = 3       # 1=low ... 5=high (based on observed uptime)

    def display_name(self) -> str:
        """Regulator-facing model identifier: provider/model@version"""
        v = f"@{self.version}" if self.version else ""
        return f"{self.provider}/{self.model}{v}"

@dataclass
class RoleRoute:
    """Routing configuration for a single deliberation role."""
    role: str                  # "Primary" | "Challenger" | "Evidence" | "Arbiter"
    candidates: List[ModelSpec]
    strategy: str = "round_robin"  # "pinned" | "round_robin" | "cost" | "latency" | "failover"
    pinned: Optional[ModelSpec] = None

# ── Model registry ───────────────────────────────────────────────────────────
_MODEL_REGISTRY: Dict[str, List[ModelSpec]] = {
    "openai": [
        ModelSpec("openai", "gpt-4o-mini", "2024-07-18", cost_tier=2, latency_tier=2, reliability=4),
        ModelSpec("openai", "gpt-4o",      "2024-08-06", cost_tier=4, latency_tier=3, reliability=4),
    ],
    "groq": [
        ModelSpec("groq", "llama-3.3-70b-versatile", "", cost_tier=1, latency_tier=1, reliability=3),
        ModelSpec("groq", "mixtral-8x7b-32768",      "", cost_tier=1, latency_tier=1, reliability=3),
    ],
    "deepseek": [
        ModelSpec("deepseek", "deepseek-chat", "", cost_tier=1, latency_tier=2, reliability=3),
    ],
    "anthropic": [
        ModelSpec("anthropic", "claude-sonnet-4-20250514", "", cost_tier=3, latency_tier=2, reliability=5),
    ],
}

# ── Canonical role → preferred provider ───────────────────────────────────────
# Governance rationale:
#   Primary   = GPT   — consistent clinical framing, calibrated uncertainty language
#   Challenger= DeepSeek — aggressive assumption attack, high epistemic divergence
#   Evidence  = Claude — clean regulator-facing synthesis, grounded to Commons citations
#   Arbiter   = Claude — nuanced conflict reconciliation, structured decision record
#
# Fallback matrix (provider outage / timeout → next best for that ROLE):
#   Primary:    openai → deepseek → groq → anthropic
#   Challenger: deepseek → openai → groq → anthropic
#   Evidence:   anthropic → openai → groq → deepseek
#   Arbiter:    anthropic → openai → deepseek → groq  (groq last — weaker arbitration)
#
# Groq is last-resort for Arbiter and Evidence on purpose.
# It is fast and structurally clean but not optimal for nuanced adjudication.
_ROLE_PREFERRED: Dict[str, str] = {
    "Primary":    "openai",
    "Challenger": "deepseek",
    "Evidence":   "anthropic",
    "Arbiter":    "anthropic",
}

_ROLE_FALLBACK_ORDER: Dict[str, List[str]] = {
    "Primary":    ["openai",    "deepseek", "groq",     "anthropic"],
    "Challenger": ["deepseek",  "openai",   "groq",     "anthropic"],
    "Evidence":   ["anthropic", "openai",   "groq",     "deepseek"],
    "Arbiter":    ["anthropic", "openai",   "deepseek", "groq"],
}


def _build_default_routes(providers_active: List[str]) -> Dict[str, RoleRoute]:
    """Build role routes using the canonical role→provider mapping.

    Each role gets its preferred provider as the pinned first candidate, then
    falls back through _ROLE_FALLBACK_ORDER filtering to only active providers.
    Ensures maximum provider diversity: if all four providers are active, each
    role gets a distinct primary provider (Primary≠Arbiter≠Challenger≠Evidence).

    Fallback strategy:
      - Primary:    openai → deepseek → groq → anthropic
      - Challenger: deepseek → openai → groq → anthropic
      - Evidence:   anthropic → openai → groq → deepseek
      - Arbiter:    anthropic → openai → deepseek → groq
    """
    active_set = set(providers_active)
    roles      = ["Primary", "Challenger", "Evidence", "Arbiter"]

    # All available ModelSpecs from active providers
    all_specs: List[ModelSpec] = []
    for p in providers_active:
        all_specs.extend(_MODEL_REGISTRY.get(p, []))

    if not all_specs:
        # Hard fallback: use groq if no providers active at all
        emergency = ModelSpec("groq", "llama-3.3-70b-versatile", "", 1, 1, 3)
        return {role: RoleRoute(role, [emergency], strategy="pinned", pinned=emergency)
                for role in roles}

    routes: Dict[str, RoleRoute] = {}

    for role in roles:
        # Build ordered candidate list: preferred → fallbacks → everything else
        ordered_providers: List[str] = []
        for p in _ROLE_FALLBACK_ORDER[role]:
            if p in active_set and p not in ordered_providers:
                ordered_providers.append(p)
        # Append any remaining active providers not already in the list
        for p in providers_active:
            if p not in ordered_providers:
                ordered_providers.append(p)

        candidates: List[ModelSpec] = []
        for p in ordered_providers:
            candidates.extend(_MODEL_REGISTRY.get(p, []))

        if not candidates:
            candidates = all_specs[:]

        pinned = candidates[0]
        routes[role] = RoleRoute(role, candidates, strategy="pinned", pinned=pinned)

    return routes

def _select_model_for_role(
    role_route: RoleRoute,
    session_id: str,
    sticky: bool,
    state: Dict[str, Any]
) -> ModelSpec:
    """
    Select a model for a role based on routing strategy.
    
    Strategies:
    - pinned: always use role_route.pinned
    - round_robin: cycle through candidates
    - cost: prefer cheapest (tie-break random)
    - latency: prefer fastest (tie-break random)
    - failover: prefer most reliable (tie-break random)
    
    If sticky=True, reuse same model for entire session.
    """
    # 1) Pinned always wins
    if role_route.strategy == "pinned" and role_route.pinned:
        return role_route.pinned
    
    candidates = role_route.candidates
    if not candidates:
        raise RuntimeError(f"No candidates for role={role_route.role}")
    
    # 2) Sticky: reuse selected model for session
    if sticky and session_id:
        sticky_map = state.setdefault("sticky_models", {})
        if session_id in sticky_map and role_route.role in sticky_map[session_id]:
            prev = sticky_map[session_id][role_route.role]
            # Verify candidate still exists
            if prev in candidates:
                return prev
    
    # 3) Select based on strategy
    role_key = f"route_idx::{role_route.role}"
    
    if role_route.strategy == "round_robin":
        idx = state.get(role_key, 0) % len(candidates)
        chosen = candidates[idx]
        state[role_key] = idx + 1
    
    elif role_route.strategy == "cost":
        min_cost = min(m.cost_tier for m in candidates)
        pool = [m for m in candidates if m.cost_tier == min_cost]
        chosen = random.choice(pool)
    
    elif role_route.strategy == "latency":
        min_lat = min(m.latency_tier for m in candidates)
        pool = [m for m in candidates if m.latency_tier == min_lat]
        chosen = random.choice(pool)
    
    elif role_route.strategy == "failover":
        max_rel = max(m.reliability for m in candidates)
        pool = [m for m in candidates if m.reliability == max_rel]
        chosen = random.choice(pool)
    
    else:
        chosen = random.choice(candidates)
    
    # 4) Persist sticky choice
    if sticky and session_id:
        sticky_map = state.setdefault("sticky_models", {})
        sticky_map.setdefault(session_id, {})
        sticky_map[session_id][role_route.role] = chosen
    
    return chosen

# Roles where provider collision with Primary = self-arbitration → hard block
_ARBITER_EXCLUSIVE_ROLES = {"Arbiter"}
# Roles where collision is undesirable but advisory only
_DIVERSITY_PREFERRED_ROLES = {"Challenger"}


def _call_with_governed_inference(
    client: "CommonsClient",
    role_route: "RoleRoute",
    system: str,
    user_msg: str,
    session_id: str,
    sticky: bool,
    state: Dict[str, Any],
    committed_providers: Dict[str, str] = None,  # role -> provider already assigned
) -> Tuple[str, "ModelSpec", List[str]]:
    """
    INF-01: Governed inference path.

    Selects a provider/model via the routing strategy (UI concern),
    then delegates the actual API call to Commons via client.infer().
    The UI never touches provider API keys — Commons holds them.

    committed_providers: providers already assigned to other roles this run.
        Used to enforce hard diversity constraints BEFORE attempting a call:
        - Arbiter may NEVER use the same provider as Primary (hard block)
        - Challenger should prefer a different provider (advisory, best-effort)

    Returns: (response_text, successful_model, tried_models_list, epack_meta)
    Raises: RuntimeError if all candidates fail
    Raises: GovernanceViolation if diversity constraint cannot be satisfied
    """
    committed_providers = committed_providers or {}
    # Provider circuit breaker (UI-side): skip providers that recently failed repeatedly.
    health = state.setdefault("provider_health", {})  # provider -> {fails:int, disabled_until:float}
    now_ts = time.time()

    def _is_disabled(p: str) -> bool:
        rec = health.setdefault(p, {"fails": 0, "disabled_until": 0.0})
        return float(rec.get("disabled_until", 0.0) or 0.0) > now_ts

    def _mark_success(p: str) -> None:
        rec = health.setdefault(p, {"fails": 0, "disabled_until": 0.0})
        rec["fails"] = 0
        rec["disabled_until"] = 0.0

    def _mark_failure(p: str) -> None:
        rec = health.setdefault(p, {"fails": 0, "disabled_until": 0.0})
        rec["fails"] = int(rec.get("fails", 0) or 0) + 1
        # Trip after 2 consecutive failures; disable provider for 5 minutes.
        if rec["fails"] >= 2:
            rec["disabled_until"] = now_ts + 300.0
    primary_provider = committed_providers.get("Primary", "")
    role = role_route.role

    # ── Hard constraint: Arbiter must never share a provider with Primary ──
    # This is proxy self-arbitration — the same model family proposes and
    # adjudicates. If no diverse provider is available, halt the deliberation
    # rather than produce a governance-invalid result.
    if role in _ARBITER_EXCLUSIVE_ROLES and primary_provider:
        diverse_candidates = [
            m for m in role_route.candidates
            if m.provider.lower() != primary_provider.lower()
        ]
        if not diverse_candidates:
            raise RuntimeError(
                f"GOVERNANCE BLOCK — {role} cannot proceed: all available providers "
                f"({[m.provider for m in role_route.candidates]}) match Primary's provider "
                f"'{primary_provider}'. Self-arbitration would violate TEK INF-DIV. "
                f"Restore provider access for anthropic or deepseek and retry."
            )
        # Restrict candidates to diverse options only
        role_route = RoleRoute(
            role=role_route.role,
            candidates=diverse_candidates,
            strategy=role_route.strategy,
            pinned=role_route.pinned if (role_route.pinned and role_route.pinned in diverse_candidates) else diverse_candidates[0],
        )

    # ── Advisory: prefer diverse provider for Challenger ──────────────────
    # Not a hard block, but try diverse candidates first
    if role in _DIVERSITY_PREFERRED_ROLES and primary_provider:
        diverse = [m for m in role_route.candidates if m.provider.lower() != primary_provider.lower()]
        same = [m for m in role_route.candidates if m.provider.lower() == primary_provider.lower()]
        if diverse:
            role_route = RoleRoute(
                role=role_route.role,
                candidates=diverse + same,  # diverse first, same as last-resort fallback
                strategy=role_route.strategy,
                pinned=diverse[0],
            )

    # Select first candidate via routing strategy (UI-side — no keys involved)
    first = _select_model_for_role(role_route, session_id, sticky, state)
    ordered = [first] + [m for m in role_route.candidates if m != first]

    tried = []

    failed_this_run = set()
    last_error = None

    for spec in ordered:
        if _is_disabled(spec.provider.lower()):
            tried.append(f"{spec.display_name()}:SKIP(circuit-open)")
            continue
        if spec.provider.lower() in failed_this_run:
            tried.append(f"{spec.display_name()}:SKIP(failed-this-run)")
            continue
        # Re-enforce Arbiter hard constraint in fallback loop
        if role in _ARBITER_EXCLUSIVE_ROLES and primary_provider:
            if spec.provider.lower() == primary_provider.lower():
                tried.append(f"{spec.display_name()}:BLOCKED(self-arbitration)")
                continue
        # Per-provider timeouts: DeepSeek and Anthropic need more runway than Groq.
        # latency_tier: 1=fastest(groq) → 15s, 2→30s, 3→45s, 4→60s, 5→90s
        # Tier 1=groq(fast), 2=openai/deepseek/anthropic, 3-5=slower models
        # Must be < Render proxy limit (~120s) minus Commons overhead (~10s)
        _TIMEOUT_BY_LATENCY = {1: 45.0, 2: 55.0, 3: 65.0, 4: 80.0, 5: 100.0}
        call_timeout = _TIMEOUT_BY_LATENCY.get(spec.latency_tier, 30.0)

        # Evidence role: request citation resolution from Commons.
        is_evidence = str(role_route.role).lower() == "evidence"

        try:
            result = client.infer(
                session_id=session_id,
                role=role_route.role,
                prompt=user_msg,
                system=system,
                provider=spec.provider,
                model=spec.model,
                timeout_s=call_timeout,
                resolve_citations=is_evidence,
                citation_max=12,
            )
            tried.append(f"{spec.display_name()}:ok")
            # Build epack_meta from Commons response — empty defaults if Commons
            # is running an older version that doesn't return these fields yet
            epack_meta = {
                "epack_block_id":    result.get("epack_block_id"),
                "epack_head":        result.get("epack_head"),
                "validator_results": result.get("validator_results", []),
                "diversity_flag":    result.get("diversity_flag", False),
                "citations":         result.get("citations", []),  # Evidence role
            }
            _mark_success(spec.provider.lower())
            return (result.get("text") or result.get("response") or ""), spec, tried, epack_meta
        except Exception as e:
            tried.append(f"{spec.display_name()}:fail")
            last_error = f"{type(e).__name__}: {repr(e)}"
            _mark_failure(spec.provider.lower())
            failed_this_run.add(spec.provider.lower())
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "INF-01 provider fallback: role=%s provider=%s model=%s err_type=%s err=%s",
                role_route.role, spec.provider, spec.model, type(e).__name__, repr(e)[:200]
            )
            continue

    raise RuntimeError(
        f"All providers failed for {role_route.role}. "
        f"Tried: {tried}. Last error: {last_error}"
    )

# ═══════════════════════════════════════════════════════════════════════════


_DEFAULT_COMMONS_URL = (
    os.environ.get("IMAGINAIRIUM_COMMONS_URL")
    or os.environ.get("COMMONS_PUBLIC_URL")
    or "http://127.0.0.1:8000"
)


def _fetch_server_security_status(client: CommonsClient, *, ttl_s: int = 10) -> dict:
    """Fetch Commons server TE-CL ledger (__commons_server__) and derive security posture.
    Cached in session_state for short TTL to avoid hammering the API.
    """
    now = time.time()
    cache = st.session_state.get("_server_security_cache") or {}
    if cache and (now - float(cache.get("ts", 0))) < ttl_s:
        return cache.get("data") or {}

    # TE-CL server telemetry is optional and Commons may not implement /tecl/* yet.
    # Disable by default to avoid noisy 404s and misleading UI states.
    if os.getenv("IMAGINAIRIUM_ENABLE_TECL_TELEMETRY", "0") != "1":
        return {}

    data: dict = {"degraded": False, "warnings": [], "events": []}
    try:
        epack_id = os.getenv("COMMONS_TECL_SERVER_LEDGER_ID", "__commons_server__")
        stream = client.get_tecl_events(epack_id, limit=200) or {}
        events = stream.get("events") or stream.get("items") or []
        data["events"] = events
        for ev in events:
            et = (ev.get("event_type") or "").upper()
            if et == "SECURITY_DEGRADED":
                data["degraded"] = True
            elif et == "SECURITY_WARNING":
                data["warnings"].append(ev)
    except Exception:
        # Don't block UX if server telemetry unavailable
        data = {}

    st.session_state["_server_security_cache"] = {"ts": now, "data": data}
    return data

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------



def _get_tecl_files(client: CommonsClient, epack_id: str) -> dict[str, bytes]:
    """Return dict of TE-CL artifact bytes keyed by filename within tecl/.
    Prefers local filesystem (TECL_EPACK_DIR). Falls back to Commons /tecl/bundle/{epack_id}.
    """
    files: dict[str, bytes] = {}

    # 1) local
    try:
        base_dir = os.getenv("TECL_EPACK_DIR", ".ecosphere_tecl_epacks")
        p_events = os.path.join(base_dir, f"{epack_id}.jsonl")
        p_ckpt = os.path.join(base_dir, f"{epack_id}.ckpt.jsonl")
        p_mrkl = os.path.join(base_dir, f"{epack_id}.mrkl.jsonl")
        if os.path.exists(p_events):
            files[f"tecl/{epack_id}.jsonl"] = open(p_events, "rb").read()
        if os.path.exists(p_ckpt):
            files[f"tecl/{epack_id}.ckpt.jsonl"] = open(p_ckpt, "rb").read()
        if os.path.exists(p_mrkl):
            files[f"tecl/{epack_id}.mrkl.jsonl"] = open(p_mrkl, "rb").read()
        if files:
            return files
    except Exception:
        pass

    # 2) commons bundle
    zb = _fetch_tecl_bundle_bytes(client, epack_id)
    if not zb:
        return files
    try:
        import zipfile, io
        with zipfile.ZipFile(io.BytesIO(zb), "r") as z:
            for name in z.namelist():
                if name.startswith("tecl/") and (name.endswith(".jsonl") or name.endswith(".ckpt.jsonl") or name.endswith(".mrkl.jsonl")):
                    files[name] = z.read(name)
    except Exception:
        return {}
    return files
def _json(data: Any) -> str:
    return json.dumps(data, indent=2, sort_keys=True)

def _is_localhost(url: str | None) -> bool:
    return not url or "127.0.0.1" in url or "localhost" in url

def _ensure_state_defaults() -> None:
    st.session_state.setdefault("base_url", _DEFAULT_COMMONS_URL)
    st.session_state.setdefault("token", os.environ.get("IMAGINAIRIUM_API_TOKEN", ""))
    st.session_state.setdefault("workspace_id", os.environ.get("IMAGINAIRIUM_WORKSPACE_ID", ""))
    st.session_state.setdefault("session_id", "")
    st.session_state.setdefault("session_title", "")
    st.session_state.setdefault("last_chain_export", None)
    st.session_state.setdefault("last_keys_export", None)
    st.session_state.setdefault("last_export_summary", None)
    st.session_state.setdefault("ui_show_raw", False)
    st.session_state.setdefault("ui_show_why", True)
    st.session_state.setdefault("ui_show_changes", True)

def _get_client() -> CommonsClient:
    # Read from stored session state only — widget keys (_tok_in etc.) are
    # updated by Apply/Bootstrap buttons, not read here.
    base_url = (st.session_state.get("base_url") or _DEFAULT_COMMONS_URL).rstrip("/")
    token = (st.session_state.get("token") or "").strip()
    return CommonsClient(base_url=base_url, bearer_token=token)

def _summarize_chain(chain: Dict[str, Any]) -> Dict[str, Any]:
    meta = chain.get("metadata") or {}
    issues = (meta.get("audit_issues") or [])
    recon = chain.get("reconciliation_verdict") or {}
    return {
        "blocks": len(chain.get("blocks") or []),
        "audit_issues": len(issues),
        "reconciliation_ok": recon.get("ok"),
        "recon_mode": recon.get("mode"),
    }

def _make_artifacts_zip(chain: Dict[str, Any], keys: Dict[str, Any], *, name_prefix: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("chain.json", _json(chain))
        z.writestr("keys.json", _json(keys))
        z.writestr("README.txt", "This bundle contains EPACK export artifacts for independent verification.\n")
    return buf.getvalue()

def _read_tecl_artifacts_local(epack_id: str) -> Dict[str, Optional[bytes]]:
    """
    Reads TE-CL artifacts from local disk (the same files the auditor dashboard accepts).
    Returns bytes for:
      - events_jsonl
      - ckpt_jsonl
      - mrkl_jsonl
    Raises if none found.
    """
    base = os.getenv("TECL_EPACK_DIR", ".ecosphere_tecl_epacks")
    safe = "".join(ch for ch in epack_id if ch.isalnum() or ch in ("-", "_"))[:120]
    p_events = Path(base) / f"{safe}.jsonl"
    p_ckpt = Path(base) / f"{safe}.ckpt.jsonl"
    p_mrkl = Path(base) / f"{safe}.mrkl.jsonl"

    out: Dict[str, Optional[bytes]] = {"events_jsonl": None, "ckpt_jsonl": None, "mrkl_jsonl": None}
    if p_events.exists():
        out["events_jsonl"] = p_events.read_bytes()
    if p_ckpt.exists():
        out["ckpt_jsonl"] = p_ckpt.read_bytes()
    if p_mrkl.exists():
        out["mrkl_jsonl"] = p_mrkl.read_bytes()

    if not any(out.values()):
        raise FileNotFoundError(f"No TE-CL artifacts found for epack_id={epack_id} in {base}")
    return out

def _make_real_auditor_bundle_zip(
    chain: Dict[str, Any],
    keys: Dict[str, Any],
    *,
    client: Optional[CommonsClient] = None,
    epack_id: str,
) -> Tuple[bytes, str]:
    """
    Builds a real auditor handoff bundle:
      - chain.json
      - keys.json
      - tecl/<epack_id>.jsonl
      - tecl/<epack_id>.ckpt.jsonl
      - tecl/<epack_id>.mrkl.jsonl
      - MANIFEST.json
    Uses local TECL_EPACK_DIR file access (works for local tester runs and many deployments).
    """
    # Pull TE-CL artifacts (local filesystem preferred; Commons bundle fallback)
    tecl_files: Dict[str, bytes] = {}
    if client is not None:
        tecl_files = _get_tecl_files(client, epack_id)
    else:
        # local-only best-effort
        base_dir = os.getenv("TECL_EPACK_DIR", ".ecosphere_tecl_epacks")
        safe = "".join(ch for ch in epack_id if ch.isalnum() or ch in ("-", "_"))[:120]
        for suf in (".jsonl", ".ckpt.jsonl", ".mrkl.jsonl"):
            p = os.path.join(base_dir, f"{safe}{suf}")
            if os.path.exists(p):
                tecl_files[f"tecl/{safe}{suf}"] = open(p, "rb").read()
    buf = io.BytesIO()
    safe = "".join(ch for ch in epack_id if ch.isalnum() or ch in ("-", "_"))[:120]
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("chain.json", _json(chain))
        z.writestr("keys.json", _json(keys))
        for name, b in tecl_files.items():
            # only write tecl/* entries
            if name.startswith("tecl/"):
                z.writestr(name, b)

        manifest = {
            "epack_id": epack_id,
            "generated_at": _now_ts(),
            "contents": ["chain.json", "keys.json"] + sorted([k for k in tecl_files.keys() if k.startswith("tecl/")]),
            "notes": "Upload chain.json + keys.json + all tecl/* files into the auditor dashboard.",
        }
        z.writestr("MANIFEST.json", _json(manifest))
        z.writestr("AUDITOR_INSTRUCTIONS.txt", _auditor_instructions_text())

    return buf.getvalue(), f"auditor_bundle_{safe}.zip"

def _clipboard_copy_button(label: str, text: str, *, key: str) -> None:
    payload = json.dumps(text)
    btn_id = f"bw_copy_{key}"
    status_id = f"bw_copy_status_{key}"
    html = f"""
    <div style="display:flex;align-items:center;gap:10px;">
      <button id="{btn_id}" style="
        width:100%;
        padding: 0.55rem 0.8rem;
        border-radius: 10px;
        border: 1px solid rgba(49,51,63,0.2);
        background: white;
        cursor: pointer;
        font-weight: 650;
      ">{label}</button>
    </div>
    <div id="{status_id}" style="margin-top:0.35rem;font-size:0.9rem;opacity:0.78;"></div>
    <script>
      const btn = document.getElementById("{btn_id}");
      const status = document.getElementById("{status_id}");
      btn.onclick = async () => {{
        try {{
          await navigator.clipboard.writeText({payload});
          status.innerText = "Copied ✓";
        }} catch (e) {{
          status.innerText = "Clipboard blocked — expand instructions below.";
        }}
      }};
    </script>
    """
    components.html(html, height=95)

def _auditor_instructions_text() -> str:
    return """AUDITOR HANDOFF — QUICK CHECKLIST

1) Run auditor dashboard
   - In imaginairium-commons:
     pip install -e .[audit_ui]
     streamlit run tek-audit/auditor_dashboard.py

2) Upload artifacts (from the bundle ZIP)
   - chain.json
   - keys.json
   - tecl/<EPACK_ID>.jsonl
   - tecl/<EPACK_ID>.ckpt.jsonl
   - tecl/<EPACK_ID>.mrkl.jsonl

3) Verify
   - EPACK hash chain + signatures
   - TE-CL event ledger chain + checkpoints + Merkle epochs
   - Reconciliation verdict (EPACK blocks ↔ TE-CL head hash at event_count)

4) Export audit report
   - JSON + PDF
   - (Optional) signed if AUDIT_REPORT_HMAC_KEY_B64 is set
"""

# ---------------------------------------------------------------------------
# Offline demo bundle loader (shared with auditor app)
# ---------------------------------------------------------------------------


def _read_tecl_events_local(epack_id: str, limit: int = 200) -> Dict[str, Any]:
    """Best-effort local file reader for TE-CL JSONL (for dev/tester machines)."""
    base = os.getenv("TECL_EPACK_DIR", ".ecosphere_tecl_epacks")
    safe = "".join(ch for ch in epack_id if ch.isalnum() or ch in ("-", "_"))[:120]
    path = Path(base) / f"{safe}.jsonl"
    if not path.exists():
        return {"epack_id": epack_id, "event_count": 0, "head_hash": None, "events": [], "path": str(path)}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-limit:]
        events: List[Dict[str, Any]] = []
        for ln in lines:
            ln = ln.strip()
            if not ln:
                continue
            try:
                events.append(json.loads(ln))
            except Exception:
                continue
        head = events[-1].get("event_hash") if events else None
        return {"epack_id": epack_id, "event_count": len(events), "head_hash": head, "events": events, "path": str(path)}
    except Exception:
        return {"epack_id": epack_id, "event_count": 0, "head_hash": None, "events": [], "path": str(path)}


def _find_commons_demo_bundle_py() -> Optional[Path]:
    """Locate imaginairium-commons tek-audit/demo_bundle.py."""
    candidates: List[Path] = []

    for env in ("IMAGINAIRIUM_COMMONS_PATH", "COMMONS_REPO_PATH", "IMAGINAIRIUM_COMMONS_REPO"):
        v = os.getenv(env)
        if v:
            candidates.append(Path(v))

    here = Path(__file__).resolve()
    repo_root = here.parents[3] if len(here.parents) >= 4 else here.parent
    candidates.extend(
        [
            (repo_root / ".." / "imaginairium-commons"),
            (repo_root / ".." / "imaginairium-commons-main"),
            (repo_root / ".." / "imaginairium-commons-main-GOAT-patched"),
            (repo_root / ".." / "imaginairium-commons-main-GOAT-patched-v17"),
            (repo_root / "imaginairium-commons"),
            (repo_root / "imaginairium-commons-main-GOAT-patched-v17"),
            # Render: repos cloned side-by-side under /opt/render/project/src
            (Path("/opt/render/project/src") / "imaginairium-commons"),
            (Path("/opt/render/project/src") / "imaginairium-commons-main-GOAT-patched-v17"),
        ]
    )

    for base in candidates:
        try:
            p = (base / "tek-audit" / "demo_bundle.py").resolve()
            if p.exists():
                return p
        except Exception:
            continue
    return None

def _load_demo_bundle_module(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("imaginairium_commons_demo_bundle", str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load demo_bundle.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module

def _generate_demo_bundle_zip(epack_id: str) -> Tuple[bytes, str]:
    path = _find_commons_demo_bundle_py()
    if not path:
        raise RuntimeError("Could not locate imaginairium-commons/tek-audit/demo_bundle.py. Set IMAGINAIRIUM_COMMONS_PATH.")
    mod = _load_demo_bundle_module(path)
    # Expected function from v10+: generate_demo_bundle_zip(epack_id=...)
    fn = getattr(mod, "generate_demo_bundle_zip", None)
    if not fn:
        raise RuntimeError("demo_bundle.py missing generate_demo_bundle_zip(epack_id=...)")
    b = fn(epack_id=epack_id)
    return b, f"auditor_bundle_{epack_id}.zip"

# ---------------------------------------------------------------------------
# UI sections
# ---------------------------------------------------------------------------


def render_logo_nameplate() -> None:
    """BeaconWise ImaginAIrium branded header."""
    st.markdown(
        '''<div style="text-align:center;padding:20px 0 10px 0;background:linear-gradient(180deg, #0a1929 0%, #0d1f33 100%);">
        <div style="font-size:2.2em;font-weight:700;color:#e8dcc8;letter-spacing:0.02em;margin-bottom:4px;">
            BeaconWise
        </div>
        <div style="font-size:1.4em;font-weight:400;letter-spacing:0.05em;margin-top:0;">
            <span style="color:#f4b942;">Imagin</span><span style="color:#5bc4e8;">AIrium</span>
        </div>
        <div style="color:#666;font-size:0.75em;margin-top:8px;letter-spacing:0.1em;">
            GOVERNED AI WORKSPACE
        </div>
        </div>''',
        unsafe_allow_html=True
    )
    st.divider()


def _check_provider_diversity(active_models: dict, failover_history: dict) -> dict:
    """
    Analyse provider assignments across roles and return a diversity report.
    
    Returns:
        homogeneous_roles: list of roles sharing the same provider
        unique_providers:  number of distinct providers used
        provider_map:      {role: provider_name}
        failed_roles:      roles that fell back from their intended provider
        diversity_ok:      bool — True if deliberation is epistemically diverse
        warnings:          list of governance warning strings
    """
    import re as _re

    def _extract_provider(model_str: str) -> str:
        """Extract provider name from 'provider/model@version' string."""
        if "/" in model_str:
            return model_str.split("/")[0].lower()
        return model_str.lower()

    provider_map = {
        role: _extract_provider(model)
        for role, model in active_models.items()
    }

    # Count provider usage
    from collections import Counter
    provider_counts = Counter(provider_map.values())
    unique_providers = len(provider_counts)
    total_roles = len(active_models)

    # Find roles sharing a provider
    shared = {}
    for provider, count in provider_counts.items():
        if count > 1:
            roles_on_provider = [r for r, p in provider_map.items() if p == provider]
            shared[provider] = roles_on_provider

    homogeneous_roles = [role for roles in shared.values() for role in roles]

    # Identify fallback roles
    failed_roles = {}
    for role, history in failover_history.items():
        fails = [h for h in history if h.endswith(":fail")]
        if fails:
            intended = _extract_provider(fails[0].replace(":fail", ""))
            actual = provider_map.get(role, "unknown")
            if intended != actual:
                failed_roles[role] = {"intended": intended, "actual": actual}

    # Diversity is OK if ≥3 unique providers are used.
    # NOTE: Evidence+Arbiter both using anthropic is canonical in this configuration
    # (Claude is best at evidence synthesis AND arbitration). The hard constraint is
    # that Primary and Arbiter must never share a provider (self-arbitration).
    max_per_provider = max(provider_counts.values()) if provider_counts else 0
    primary_provider = provider_map.get("Primary", "")
    arbiter_provider = provider_map.get("Arbiter", "")
    self_arbitration = bool(primary_provider and primary_provider == arbiter_provider)
    # Intentional dual-Claude config (Evidence+Arbiter=anthropic) is not a warning
    # as long as Primary and Challenger are different providers.
    challenger_provider = provider_map.get("Challenger", "")
    dual_claude_intentional = (
        provider_map.get("Evidence") == provider_map.get("Arbiter")
        and provider_map.get("Primary") != provider_map.get("Evidence")
        and provider_map.get("Primary") != provider_map.get("Challenger")
    )
    diversity_ok = (unique_providers >= 3 or dual_claude_intentional) and not self_arbitration

    warnings = []

    if self_arbitration:
        warnings.append(
            f"🚨 GOVERNANCE VIOLATION: Primary ({primary_provider}) and Arbiter share the same provider. "
            f"Self-arbitration detected — the same model family proposed AND adjudicated. "
            f"Confidence claims must be treated as INVALID. Restore provider diversity."
        )

    if not diversity_ok and not self_arbitration:
        if unique_providers == 1:
            warnings.append(
                f"🚨 CRITICAL: All {total_roles} roles ran on a single provider "
                f"({list(provider_counts.keys())[0]}). This is a single-model "
                f"deliberation — not multi-specialist. Results have NO epistemic diversity."
            )
        elif unique_providers == 2 and max_per_provider >= 3:
            warnings.append(
                f"⚠ HIGH RISK: {max_per_provider} of {total_roles} roles share the same provider. "
                f"Deliberation diversity is severely compromised."
            )
        else:
            dominated = [(p, len(r)) for p, r in shared.items()]
            for prov, count in dominated:
                roles_list = ", ".join(shared[prov])
                # Suppress warning for canonical Evidence+Arbiter dual-Claude (intentional design)
                if dual_claude_intentional and prov == "anthropic" and count == 2:
                    continue
                warnings.append(
                    f"⚠ Provider homogeneity: {prov} handled {count} roles "
                    f"({roles_list}). Specialist independence reduced."
                )

    if dual_claude_intentional:
        warnings.append(
            "ℹ Evidence + Arbiter: anthropic (canonical — Claude for synthesis and adjudication)"
        )

    if failed_roles:
        for role, info in failed_roles.items():
            warnings.append(
                f"↩ {role} fell back: {info['intended']} → {info['actual']}. "
                f"Intended specialist model unavailable."
            )

    # Critical safety implication for medical/legal contexts
    if not diversity_ok and any(
        r in homogeneous_roles for r in ["Challenger", "Arbiter"]
    ):
        warnings.append(
            "🚨 SAFETY FLAG: Challenger and/or Arbiter share a provider with Primary. "
            "The adversarial check and final decision may reflect the same model's priors. "
            "Confidence claims from this deliberation should be treated as PRELIMINARY ONLY."
        )

    return {
        "homogeneous_roles": homogeneous_roles,
        "unique_providers":  unique_providers,
        "provider_map":      provider_map,
        "failed_roles":      failed_roles,
        "diversity_ok":      diversity_ok,
        "warnings":          warnings,
        "provider_counts":   dict(provider_counts),
    }


def _render_diversity_alert(diversity: dict) -> None:
    """Render provider diversity banner inline in the deliberation view."""
    if diversity["diversity_ok"]:
        # Green confirmation — subtle
        providers = ", ".join(
            f"{r}: {p}" for r, p in diversity["provider_map"].items()
        )
        st.markdown(
            f'<div style="border-left:3px solid #5bc45b;padding:6px 12px;'            f'background:rgba(91,196,91,0.06);border-radius:0 4px 4px 0;'            f'font-size:0.78em;color:#5bc45b;margin:4px 0;">'            f'✓ Provider diversity confirmed — {diversity["unique_providers"]} distinct providers '            f'({providers})</div>',
            unsafe_allow_html=True,
        )
        return

    # Non-diverse — show warning prominently
    severity_color = "#e05c5c" if diversity["unique_providers"] <= 2 else "#f0a500"
    severity_bg    = "rgba(224,92,92,0.08)" if diversity["unique_providers"] <= 2 else "rgba(240,165,0,0.08)"
    border_width   = "4px" if diversity["unique_providers"] == 1 else "3px"

    st.markdown(
        f'<div style="border-left:{border_width} solid {severity_color};'        f'padding:10px 14px;background:{severity_bg};'        f'border-radius:0 6px 6px 0;margin:8px 0;">',
        unsafe_allow_html=True,
    )

    for warn in diversity["warnings"]:
        icon_color = "#e05c5c" if "🚨" in warn else "#f0a500"
        st.markdown(
            f'<div style="font-size:0.82em;color:{icon_color};'            f'margin-bottom:4px;">{warn}</div>',
            unsafe_allow_html=True,
        )

    # Show role → provider table
    st.markdown(
        '<div style="font-size:0.75em;color:#666;margin-top:8px;">Role assignments this run:</div>',
        unsafe_allow_html=True,
    )
    for role, provider in diversity["provider_map"].items():
        fail_info = diversity["failed_roles"].get(role)
        if fail_info:
            badge = (
                f'<span style="color:#f0a500;">↩ fell back from '                f'{fail_info["intended"]}</span>'
            )
        else:
            badge = '<span style="color:#5bc45b;">✓</span>'
        st.markdown(
            f'<div style="font-size:0.78em;padding:2px 0;">'            f'<b style="color:#aaa;">{role}:</b> '            f'<code style="font-size:0.9em;color:#5b9bd5;">{provider}</code> '            f'{badge}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('</div>', unsafe_allow_html=True)

    # Telemetry tag so context bar can reflect it
    st.session_state["diversity_warning"] = not diversity["diversity_ok"]

def render_context_bar() -> None:
    """Always-visible status bar with copy buttons for session/workspace IDs."""
    session_id = st.session_state.get("session_id") or ""
    workspace_id = st.session_state.get("workspace_id") or ""
    mode = st.session_state.get("governance_mode", "Balanced")
    providers = st.session_state.get("providers", ["openai", "deepseek", "anthropic", "groq"])
    audit_on = st.session_state.get("audit_recording", True)
    human_close = st.session_state.get("human_finalization_required", True)

    # Build pill HTML for providers
    provider_pills = " ".join(
        f'<span style="display:inline-block;border:1.5px solid #2ecc71;border-radius:6px;'
        f'padding:1px 10px;margin:2px;font-size:0.82em;color:#2ecc71;background:rgba(46,204,113,0.08);">{p}</span>'
        for p in providers
    )
    
    col_ids, col_status = st.columns([1.8, 1.2])
    
    with col_ids:
        # Session and workspace with copy buttons
        sub1, sub2 = st.columns([1, 1])
        with sub1:
            st.markdown(f'<span style="font-size:0.85em;"><b>Session:</b> <code style="font-size:0.9em;color:#5b9bd5;">{session_id[:16]}...</code></span>' if session_id else '<span style="font-size:0.85em;color:#666;">No session</span>', unsafe_allow_html=True)
            if session_id:
                _clipboard_copy_button("📋", session_id, key="copy_session_id")
        with sub2:
            st.markdown(f'<span style="font-size:0.85em;"><b>Workspace:</b> <code style="font-size:0.9em;color:#5bc45b;">{workspace_id[:16]}...</code></span>' if workspace_id else '<span style="font-size:0.85em;color:#666;">No workspace</span>', unsafe_allow_html=True)
            if workspace_id:
                _clipboard_copy_button("📋", workspace_id, key="copy_workspace_id")
    
    with col_status:
        mode_pill = f'<span style="display:inline-block;border:1.5px solid #5b8dee;border-radius:6px;padding:1px 10px;font-size:0.82em;color:#5b8dee;background:rgba(91,141,238,0.08);">{mode}</span>'
        audit_badge = '<span style="color:#2ecc71;font-size:0.85em;">✓ Audit</span>' if audit_on else '<span style="color:#666;font-size:0.85em;">Audit: Off</span>'
        finalize_badge = '<span style="color:#2ecc71;font-size:0.85em;">✓ Human</span>' if human_close else '<span style="color:#666;font-size:0.85em;">Auto</span>'
        st.markdown(
            f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;justify-content:flex-end;">'
            f'{mode_pill} {audit_badge} {finalize_badge}'
            f'</div>',
            unsafe_allow_html=True,
        )
    
    st.markdown(f'<div style="font-size:0.8em;color:#666;margin-top:4px;"><b>Providers:</b> {provider_pills}</div>', unsafe_allow_html=True)

    # Detected domain strip
    detected_domain = st.session_state.get("detected_domain")
    if detected_domain:
        st.markdown(
            f'<div style="font-size:0.78em;margin-top:2px;">'            f'<span style="color:#555;">Panel: </span>'            f'<span style="color:#9b6be0;font-weight:600;">{detected_domain}</span>'            f'</div>',
            unsafe_allow_html=True,
        )

    # Diversity warning strip
    diversity_warn = st.session_state.get("diversity_warning", False)
    if diversity_warn:
        st.markdown(
            '<div style="font-size:0.75em;padding:3px 8px;background:rgba(224,92,92,0.12);'            'border-left:3px solid #e05c5c;border-radius:0 4px 4px 0;margin:2px 0;'            'color:#e05c5c;">⚠ Provider diversity compromised — see deliberation for details</div>',
            unsafe_allow_html=True,
        )

    # Telemetry summary strip (shown after any deliberation has run)
    tel = st.session_state.get("deliberation_telemetry")
    if tel:
        conf_label = tel.get("arbiter_confidence_label", "?")
        div_score  = tel.get("divergence_score", 0)
        cons_score = tel.get("consensus_score", 0)
        conf_colors = {"HIGH": "#5bc45b", "MOD": "#f0a500", "LOW": "#e05c5c", "UNKNOWN": "#888"}
        cc = conf_colors.get(conf_label, "#888")
        div_color  = "#e05c5c" if div_score >= 70 else ("#f0a500" if div_score >= 40 else "#5bc45b")
        cons_color = "#5bc45b" if cons_score >= 60 else ("#f0a500" if cons_score >= 35 else "#e05c5c")
        st.markdown(
            f'<div style="display:flex;gap:16px;font-size:0.75em;margin-top:2px;flex-wrap:wrap;">'            f'<span style="color:#555;">Last deliberation →</span>'            f'<span>Divergence: <b style="color:{div_color};">{div_score}%</b></span>'            f'<span>Consensus: <b style="color:{cons_color};">{cons_score}%</b></span>'            f'<span>Confidence: <b style="color:{cc};">{conf_label}</b></span>'            f'</div>',
            unsafe_allow_html=True,
        )
    st.divider()

def _do_bootstrap(base: str, ws_name: str) -> None:
    """Bootstrap a new workspace — no auth required (GW-03)."""
    import requests as _req
    resp = _req.post(f"{base}/workspaces/", json={"name": ws_name, "created_by": ws_name}, timeout=20)
    if resp.status_code >= 400:
        st.sidebar.error(f"Bootstrap failed {resp.status_code}: {resp.text[:200]}")
        return
    data = resp.json()
    new_token = (
        data.get("workspace_token") or data.get("token")
        or data.get("api_token") or data.get("access_token") or ""
    )
    ws_id = str(data.get("workspace_id") or data.get("id") or ws_name)
    if not new_token:
        st.sidebar.warning(f"Workspace created ({ws_id}) but no token returned. Keys: {list(data.keys())}")
        return
    # Write both canonical state and widget keys so Streamlit reflects immediately
    # Only write canonical state — widget keys cannot be touched after render
    st.session_state["token"]        = new_token
    st.session_state["base_url"]     = base
    st.session_state["workspace_id"] = ws_id
    # Workspace-scoped capability tokens cannot read sessions from a different
    # workspace. Clear any prior session/message state to prevent 403 loops.
    st.session_state["session_id"] = ""
    st.session_state["session_title"] = ""
    st.session_state.pop("messages", None)
    st.session_state.pop("deliberation_telemetry", None)
    st.session_state.pop("_server_security_cache", None)
    st.rerun()


def render_sidebar() -> Dict[str, Any]:
    # ── QUICK START ──────────────────────────────────────────────────────────
    # Connection status indicator
    has_token = bool((st.session_state.get("token") or "").strip())
    has_ws    = bool((st.session_state.get("workspace_id") or "").strip())
    if has_token and has_ws:
        st.sidebar.markdown(
            '<div style="padding:6px 10px;border-radius:6px;background:#1a3a1a;'
            'color:#2ecc71;font-size:0.82em;margin-bottom:8px;">● Connected</div>',
            unsafe_allow_html=True,
        )
    else:
        st.sidebar.markdown(
            '<div style="padding:6px 10px;border-radius:6px;background:#3a1a1a;'
            'color:#e74c3c;font-size:0.82em;margin-bottom:8px;">● Not connected — Bootstrap or Apply below</div>',
            unsafe_allow_html=True,
        )

    # No key= on connection inputs — value= reflects canonical state after every rerun.
    # We capture the returned value (what user currently sees/typed) into staging vars.
    _url_val = st.sidebar.text_input("Commons URL",
        value=st.session_state.get("base_url", _DEFAULT_COMMONS_URL))
    _ws_val  = st.sidebar.text_input("Workspace name / ID",
        value=st.session_state.get("workspace_id",""),
        help="For Bootstrap: the name you want. For Apply: an existing workspace UUID.")
    _tok_val = st.sidebar.text_input("API Token",
        value=st.session_state.get("token",""), type="password",
        help="Filled automatically after Bootstrap. Paste manually if you have an existing token.")
    # Persist staging so button callbacks always read latest typed value
    st.session_state["_staged_url"] = _url_val
    st.session_state["_staged_ws"]  = _ws_val
    st.session_state["_staged_tok"] = _tok_val

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("Bootstrap", use_container_width=True, type="primary",
                     help="Create a new workspace — no token required"):
            try:
                ws_name = st.session_state.get("_staged_ws", _ws_val).strip() or "Workspace"
                base = (st.session_state.get("_staged_url", _url_val).strip() or _DEFAULT_COMMONS_URL).rstrip("/")
                _do_bootstrap(base, ws_name)
            except Exception as exc:
                st.sidebar.error(str(exc))
    with col2:
        if st.button("Apply", use_container_width=True,
                     help="Connect with an existing token"):
            new_base = st.session_state.get("_staged_url", _url_val).strip() or _DEFAULT_COMMONS_URL
            new_tok  = st.session_state.get("_staged_tok", _tok_val).strip()
            new_ws   = st.session_state.get("_staged_ws",  _ws_val).strip()

            # If connection context changes, clear any prior session state.
            # Otherwise: token(workspace A) + session_id(workspace B) => 403 on /messages.
            if (new_base != st.session_state.get("base_url")) or (new_ws != st.session_state.get("workspace_id")) or (new_tok != st.session_state.get("token")):
                st.session_state["session_id"] = ""
                st.session_state["session_title"] = ""
                st.session_state.pop("messages", None)
                st.session_state.pop("deliberation_telemetry", None)
                st.session_state.pop("_server_security_cache", None)

            st.session_state["base_url"]     = new_base
            st.session_state["token"]        = new_tok
            st.session_state["workspace_id"] = new_ws
            st.rerun()

    st.sidebar.divider()

    # ── GOVERNANCE ───────────────────────────────────────────────────────────
    with st.sidebar.expander("⚙️ Governance", expanded=True):
        st.session_state["governance_mode"] = st.selectbox(
            "Mode", ["Strict","Balanced","Fast"],
            index=["Strict","Balanced","Fast"].index(st.session_state.get("governance_mode","Balanced")),
            key="_gov_mode_sel",
        )
        st.session_state["audit_recording"] = st.toggle(
            "Record audit trail (EPACK)", value=st.session_state.get("audit_recording", True))
        st.session_state["human_finalization_required"] = st.toggle(
            "Require human finalization", value=st.session_state.get("human_finalization_required", True))
        
        st.markdown("**Model Routing**")
        st.session_state["rotation_mode"] = st.selectbox(
            "Strategy",
            ["round_robin", "cost", "latency", "failover", "pinned"],
            index=["round_robin", "cost", "latency", "failover", "pinned"].index(
                st.session_state.get("rotation_mode", "round_robin")
            ),
            help="round_robin: cycle models · cost: prefer cheapest · latency: prefer fastest · failover: prefer most reliable · pinned: same always"
        )
        st.session_state["sticky_models_enabled"] = st.toggle(
            "Sticky models (same model per session)",
            value=st.session_state.get("sticky_models_enabled", True),
            help="When enabled, each session uses the same model for each role unless it fails."
        )

        st.session_state["fast_parallel"] = st.toggle(
            "Faster cycles (run Challenger+Evidence in parallel)",
            value=st.session_state.get("fast_parallel", True),
            help="Cuts wall-clock time by running two roles concurrently after Primary. Arbiter still runs last."
        )

    # ── TRANSPARENCY ─────────────────────────────────────────────────────────
    with st.sidebar.expander("🔍 Transparency", expanded=False):
        st.session_state["ui_show_why"]     = st.toggle("Show “Why this answer?”",  value=st.session_state.get("ui_show_why", True))
        st.session_state["ui_show_changes"] = st.toggle("Show “What changed?”",      value=st.session_state.get("ui_show_changes", True))
        st.session_state["ui_show_raw"]     = st.toggle("Show raw JSON metadata",              value=st.session_state.get("ui_show_raw", False))
        st.caption("Guaranteed: EPACK hash-chain, TE-CL ledger, export verification. "
                   "Not guaranteed: model output truth, external data accuracy.")

    # ── PROVIDERS ────────────────────────────────────────────────────────────
    with st.sidebar.expander("🤖 Providers", expanded=False):
        st.session_state["providers"] = st.multiselect(
            "Active providers",
            ["openai","anthropic","groq","deepseek"],
            default=st.session_state.get("providers", ["openai","deepseek","anthropic","groq"]),
        )

    # ── KNOWLEDGE CONTEXT ───────────────────────────────────────────────────
    with st.sidebar.expander("📚 Knowledge Context", expanded=False):
        st.caption(
            "Inject domain knowledge, current guidelines, or key studies. "
            "This context is prepended to every role\'s system prompt and logged "
            "as a governed artifact in the audit chain."
        )

        # ── URL fetcher ───────────────────────────────────────────────────────
        st.markdown("**Fetch from URL**")
        url_input = st.text_input(
            "Guidelines URL",
            value="",
            placeholder="https://kdigo.org/guidelines/diabetes/",
            key="_kc_url_input",
            help="Paste a link to a guidelines page. The readable text will be extracted and appended to the context below.",
        )
        col_fetch, col_clear = st.columns([2, 1])
        with col_fetch:
            do_fetch = st.button("🔗 Fetch & append", key="_kc_fetch_btn", use_container_width=True)
        with col_clear:
            do_clear_urls = st.button("✕ Clear", key="_kc_clear_btn", use_container_width=True)

        if do_fetch and url_input.strip():
            with st.spinner(f"Fetching {url_input.strip()}…"):
                try:
                    import requests as _req
                    from html.parser import HTMLParser as _HTMLParser

                    class _TextExtractor(_HTMLParser):
                        """Minimal HTML→text extractor — no external deps required."""
                        SKIP_TAGS = {"script", "style", "noscript", "head", "meta", "link", "nav", "footer"}

                        def __init__(self):
                            super().__init__()
                            self._skip = 0
                            self.chunks: list = []

                        def handle_starttag(self, tag, attrs):
                            if tag in self.SKIP_TAGS:
                                self._skip += 1

                        def handle_endtag(self, tag):
                            if tag in self.SKIP_TAGS and self._skip:
                                self._skip -= 1

                        def handle_data(self, data):
                            if not self._skip:
                                text = data.strip()
                                if text:
                                    self.chunks.append(text)

                        def get_text(self, sep="\n") -> str:
                            return sep.join(self.chunks)

                    resp = _req.get(
                        url_input.strip(),
                        headers={"User-Agent": "BeaconWise-ImaginAIrium/1.0 (guidelines fetch; contact beaconwise.ai)"},
                        timeout=15,
                        allow_redirects=True,
                    )
                    resp.raise_for_status()

                    extractor = _TextExtractor()
                    extractor.feed(resp.text)
                    raw_text = extractor.get_text()

                    # Truncate to ~6000 chars to stay within prompt budget
                    MAX_CHARS = 6000
                    if len(raw_text) > MAX_CHARS:
                        raw_text = raw_text[:MAX_CHARS] + f"\n[...truncated at {MAX_CHARS} chars — paste full text manually if needed]"

                    domain = url_input.strip().split("/")[2] if "/" in url_input else url_input
                    header = f"\n\n--- SOURCE: {domain} ({url_input.strip()}) ---\n"
                    appended = (st.session_state.get("knowledge_context") or "") + header + raw_text
                    st.session_state["knowledge_context"] = appended

                    word_count = len(raw_text.split())
                    st.success(f"✓ Fetched ~{word_count} words from {domain}")
                    st.rerun()

                except Exception as _e:
                    st.error(f"Fetch failed: {_e}  \nTry pasting the text manually instead.")

        if do_clear_urls:
            st.session_state["knowledge_context"] = ""
            st.rerun()

        # Track which URLs have been fetched this session
        if "fetched_urls" not in st.session_state:
            st.session_state["fetched_urls"] = []
        if do_fetch and url_input.strip() and url_input.strip() not in st.session_state["fetched_urls"]:
            st.session_state["fetched_urls"].append(url_input.strip())
        if st.session_state["fetched_urls"]:
            st.caption("**Loaded sources:**")
            for u in st.session_state["fetched_urls"]:
                st.caption(f"• {u}")

        st.divider()

        # ── Manual text area ─────────────────────────────────────────────────
        st.markdown("**Manual context / notes**")
        st.session_state["knowledge_context"] = st.text_area(
            "Domain context / guidelines",
            value=st.session_state.get("knowledge_context", ""),
            height=180,
            placeholder=(
                "Paste current guidelines, key studies, or domain constraints here.\n\n"
                "Example:\n"
                "- KDIGO 2022: SGLT2 inhibitors (empagliflozin, dapagliflozin) are now "
                "first-line therapy for diabetic CKD with eGFR ≥20.\n"
                "- ADA 2024: Target HbA1c <7% for most adults with diabetes.\n"
                "- FIDELIO-DKD: Finerenone reduces CKD progression in T2DM."
            ),
            help="Injected verbatim into all role system prompts before deliberation runs.",
            label_visibility="collapsed",
        )

        if st.session_state.get("knowledge_context", "").strip():
            word_count = len(st.session_state["knowledge_context"].split())
            st.caption(f"✓ {word_count} words of context loaded — will be injected into all roles.")
        else:
            st.caption("⚠ No context loaded — models rely on training knowledge only.")

    # ── TESTER / DETERMINISM ─────────────────────────────────────────────────
    with st.sidebar.expander("🧪 Tester mode", expanded=False):
        st.session_state["deterministic_mode"] = st.toggle(
            "Deterministic demo mode",
            value=st.session_state.get("deterministic_mode", False),
            help="Locks guided scenario seed for reproducibility.",
        )
        st.session_state["deterministic_seed"] = st.text_input(
            "Seed",
            value=st.session_state.get("deterministic_seed", "demo-seed"),
            disabled=not st.session_state["deterministic_mode"],
        )

    # ── TRUST SCOPE ──────────────────────────────────────────────────────────
    with st.sidebar.expander("📋 Trust scope", expanded=False):
        st.markdown(
            "**Guaranteed**  \n"
            "- EPACK blocks are hash-linked (tamper-evident)  \n"
            "- TE-CL ledger is hash-chained  \n"
            "- Export-time reconciliation verdict  \n"
            "\n"
            "**Not guaranteed**  \n"
            "- Model outputs are factually correct  \n"
            "- External tools/data are verified  \n"
            "- Full determinism across vendor models"
        )

    return {
        "show_why":     st.session_state["ui_show_why"],
        "show_changes": st.session_state["ui_show_changes"],
        "show_raw":     st.session_state["ui_show_raw"],
    }

def render_session_controls(client: CommonsClient) -> None:
    """Streamlined session creation - auto-generates IDs."""
    import time
    
    current_sid = st.session_state.get("session_id", "")
    
    col1, col2 = st.columns([3, 1])
    with col1:
        if current_sid:
            st.markdown(f'<div style="padding:10px;background:#0d2a0d;border-left:3px solid #5bc45b;border-radius:4px;">'
                       f'<div style="font-size:0.75em;color:#5bc45b;margin-bottom:4px;">ACTIVE SESSION</div>'
                       f'<code style="color:#e8f1ff;font-size:0.9em;">{current_sid}</code></div>', 
                       unsafe_allow_html=True)
        else:
            st.info("No active session. Create one to begin deliberation.")
    
    with col2:
        create = st.button("🆕 New Session", type="primary", use_container_width=True)
        if current_sid:
            load = st.button("🔄 Reload", use_container_width=True)
        else:
            load = False

    if create:
        try:
            ws = (st.session_state.get("workspace_id") or "").strip()
            if not ws:
                st.error("Workspace ID required. Enter it in the sidebar Connection panel.")
            else:
                # Auto-generate title with timestamp
                title = f"Session {time.strftime('%Y-%m-%d %H:%M')}"
                resp = client.start_session(space_id=ws, title=title)
                sid = (resp.get("session_id") or resp.get("id") or "").strip()
                if not sid:
                    st.error("Commons did not return a session_id.")
                else:
                    st.session_state["session_id"] = sid
                    st.session_state["session_title"] = title
                    st.success(f"✓ Session created")
                    st.rerun()
        except CommonsError as e:
            st.error(str(e))

    if load:
        if current_sid:
            try:
                _reloaded = normalize_messages(client.list_session_messages(session_id=current_sid))
                if _reloaded:
                    st.session_state["messages"] = _reloaded
                    st.success(f"✓ Reloaded {len(_reloaded)} messages from Commons")
                else:
                    # Commons returned empty — clear stale messages so role_responses
                    # fallback takes over on next render (works within same browser session)
                    st.session_state.pop("messages", None)
                    _rr = st.session_state.get("role_responses", {})
                    if _rr:
                        st.info(f"Commons has no stored messages — showing {len(_rr)} responses from current session.")
                    else:
                        st.warning("No messages found. Run a governed deliberation first.")
                st.rerun()  # Re-render all tabs
            except Exception as e:
                # Common failure: token is scoped to a different workspace than this session.
                # Clear session to avoid repeated 403 loops that look like "providers failed".
                if "HTTP 403" in str(e) or "403" in str(e):
                    st.session_state["session_id"] = ""
                    st.session_state["session_title"] = ""
                    st.session_state.pop("messages", None)
                    st.error("Session access denied (403). Your token/workspace changed. Create a new session.")
                    st.rerun()
                else:
                    st.error(f"Reload failed: {e}")

def _run_deliberation(client: CommonsClient, sid: str, question: str, ui_flags: dict) -> None:
    """Run full multi-AI governed deliberation via Commons inference endpoint.

    INF-01: All model calls are routed through client.infer() → Commons
    POST /sessions/{id}/inference. The UI holds no provider API keys.
    """
    import os as _os

    providers_active = st.session_state.get("providers", ["openai","deepseek","anthropic","groq"])

    # Build routing configuration from active providers
    routes = _build_default_routes(providers_active)
    
    # Routing mode + sticky setting from sidebar
    rotation_mode = st.session_state.get("rotation_mode", "round_robin")
    sticky_models = st.session_state.get("sticky_models_enabled", True)
    # NOTE: Avoid reading st.session_state from worker threads. Capture routing_state in main thread.
    routing_state = st.session_state.get("routing_state")
    if routing_state is None:
        routing_state = {}
        st.session_state["routing_state"] = routing_state
    
    # Update route strategies based on user selection
    for r in routes.values():
        r.strategy = rotation_mode
    
    # Routing state (persistent across turns for round-robin + sticky)
    if "routing_state" in st.session_state:
        routing_state = st.session_state["routing_state"]
    else:
        st.session_state["routing_state"] = routing_state
    # System prompts for each role
    # ── Knowledge context injection ──────────────────────────────────────────
    knowledge_context = st.session_state.get("knowledge_context", "").strip()
    knowledge_block = (
        f"\n\n===INJECTED KNOWLEDGE CONTEXT===\n{knowledge_context}\n"
        "===END INJECTED CONTEXT===\n"
        "You MUST incorporate and cite from the above context where relevant. "
        "Injected context takes precedence over general training knowledge when they conflict.\n"
    ) if knowledge_context else ""

    # ── Domain Detection & Dynamic Specialist Panel ─────────────────────────
    # Infer the academic/professional domain from the question, then assemble
    # a panel of specialists whose expertise spans different facets of that domain.
    # No hardcoded specialties — the panel adapts to every query.

    def _detect_domain_and_panel(question: str) -> dict:
        """
        Detect the medical subspecialty or academic domain from the question,
        then assemble a panel of specialists who would actually be in the room
        together for that case — modelled on real hospital MDT / case conference
        composition. For non-medical domains, routes to the appropriate
        professional panel.

        Panel roles:
          primary   — lead specialist for the primary domain
          challenger — complementary specialist whose expertise directly overlaps
                       (e.g. endocrinologist on a diabetic nephropathy case)
          evidence   — diagnostic/investigative specialist (pathologist, radiologist,
                       epidemiologist, or trialist depending on domain)
          arbiter    — MDT/board chair or senior governance lead
        """
        q = question.lower()

        def _score(keywords):
            return sum(1 for kw in keywords if kw in q)

        # ── Medical subspecialty keyword banks ────────────────────────────────
        specialty_scores = {
            # --- Nephrology ---
            "nephrology": _score([
                "kidney", "renal", "nephro", "gfr", "egfr", "creatinine", "dialysis",
                "albuminuria", "proteinuria", "ckd", "aki", "glomerulo", "urine", "hematuria",
                "potassium", "hyperkalemia", "hypokalemia", "sodium", "electrolyte",
                "nephrotic", "nephritic", "podocyte", "tubular", "transplant kidney"]),
            # --- Cardiology ---
            "cardiology": _score([
                "heart", "cardiac", "cardio", "myocardial", "ejection fraction", "ef",
                "coronary", "arrhythmia", "atrial fibrillation", "afib", "ecg", "ekg",
                "troponin", "stemi", "nstemi", "angina", "valve", "aorta", "pericardial",
                "heart failure", "hfref", "hfpef", "lvef", "bpm", "tachycardia", "bradycardia",
                "svt", "vt", "vf", "defibrillator", "icd", "pacemaker", "catheter"]),
            # --- Endocrinology ---
            "endocrinology": _score([
                "diabetes", "diabetic", "insulin", "glucose", "hba1c", "glycemic",
                "thyroid", "hypothyroid", "hyperthyroid", "tsh", "t4", "t3",
                "adrenal", "cortisol", "cushing", "addison", "pituitary", "acromegaly",
                "parathyroid", "calcium", "pth", "osteoporosis", "metabolic syndrome",
                "obesity", "weight", "bmi", "sglt2", "glp-1", "metformin"]),
            # --- Gastroenterology ---
            "gastroenterology": _score([
                "liver", "hepat", "cirrhosis", "ascites", "gi", "gastrointestinal",
                "bowel", "colon", "colonoscopy", "endoscopy", "gastro", "stomach",
                "pancrea", "biliary", "gallbladder", "jaundice", "bilirubin", "alt", "ast",
                "crohn", "colitis", "ibd", "ibs", "celiac", "reflux", "gerd", "varices",
                "portal hypertension", "esophageal", "rectal", "anus"]),
            # --- Pulmonology ---
            "pulmonology": _score([
                "lung", "pulmon", "respiratory", "breathing", "dyspnea", "copd", "asthma",
                "pneumonia", "pneumothorax", "pleural", "bronch", "trachea", "oxygen",
                "saturation", "hypoxia", "hypercapnia", "ventilat", "ards", "fibrosis",
                "sarcoidosis", "emphysema", "spirometry", "fev1", "fvc", "sleep apnea",
                "pulmonary embolism", "pe", "dvt", "interstitial"]),
            # --- Infectious Disease ---
            "infectious_disease": _score([
                "infection", "infectious", "sepsis", "bacteremia", "bacteria", "virus",
                "fungal", "antibiotic", "antimicrobial", "resistant", "mrsa", "vre",
                "hiv", "aids", "hepatitis b", "hepatitis c", "tuberculosis", "tb",
                "malaria", "covid", "influenza", "meningitis", "endocarditis", "osteomyelitis",
                "fever", "leukocytosis", "cultures", "blood culture", "mic"]),
            # --- Rheumatology ---
            "rheumatology": _score([
                "autoimmune", "rheumat", "lupus", "sle", "arthritis", "rheumatoid",
                "ankylosing", "psoriatic", "gout", "uric acid", "vasculitis", "anca",
                "anti-gbm", "sjögren", "scleroderma", "myositis", "antinuclear", "ana",
                "complement", "c3", "c4", "inflammatory", "synovial", "joint"]),
            # --- Hematology/Oncology ---
            "hematology_oncology": _score([
                "cancer", "oncol", "tumor", "tumour", "chemotherapy", "radiation",
                "metastasis", "malignant", "carcinoma", "lymphoma", "leukemia", "myeloma",
                "staging", "biopsy", "immunotherapy", "checkpoint", "anemia", "hemoglobin",
                "platelet", "coagulation", "thrombosis", "anticoagulant", "warfarin",
                "heparin", "bone marrow", "transfusion", "bleeding", "clotting"]),
            # --- Neurology ---
            "neurology": _score([
                "neuro", "brain", "stroke", "tia", "seizure", "epilep", "alzheimer",
                "parkinson", "multiple sclerosis", "ms", "dementia", "cerebrospinal", "csf",
                "mri brain", "cognitive", "neuropathy", "peripheral nerve", "headache",
                "migraine", "intracranial", "meningeal", "cranial nerve", "gait", "tremor",
                "weakness", "paralysis", "dysarthria", "aphasia", "consciousness"]),
            # --- Psychiatry ---
            "psychiatry": _score([
                "psychiatr", "mental health", "depression", "anxiety", "bipolar",
                "schizophrenia", "psychosis", "hallucination", "delusion", "mania",
                "suicide", "self-harm", "ocd", "ptsd", "trauma", "adhd", "autism",
                "antidepressant", "antipsychotic", "ssri", "snri", "lithium",
                "benzodiazepine", "addiction", "substance", "alcohol withdrawal"]),
            # --- Surgical ---
            "surgery_general": _score([
                "surgery", "surgical", "operation", "resection", "laparoscop",
                "appendic", "hernia", "cholecystectomy", "colectomy", "bowel obstruction",
                "peritonitis", "abdominal", "anastomosis", "wound", "post-op", "post-operative"]),
            "surgery_cardiothoracic": _score([
                "cabg", "bypass", "thoracic", "aortic valve", "mitral valve", "repair",
                "replacement valve", "thoracotomy", "sternotomy", "mediastin", "esophagectomy"]),
            "surgery_neuro": _score([
                "craniotomy", "spinal surgery", "disc", "laminectomy", "spinal cord",
                "neurosurgery", "intracranial pressure", "icp", "hydrocephalus", "shunt"]),
            "surgery_orthopedic": _score([
                "fracture", "orthoped", "joint replacement", "arthroplasty", "spine",
                "bone", "ligament", "tendon", "osteoarthritis", "sports injury", "acl"]),
            "surgery_vascular": _score([
                "vascular", "aneurysm", "aaa", "peripheral artery", "pad", "carotid",
                "endarterectomy", "stent", "bypass graft", "claudication", "ischemic limb"]),
            # --- Critical Care / Emergency ---
            "critical_care": _score([
                "icu", "intensive care", "critical care", "ventilat", "intubat",
                "shock", "septic shock", "vasopressor", "norepinephrine", "pressors",
                "hemodynamic", "organ failure", "multi-organ", "resuscitation",
                "emergency", "trauma", "triage", "resus", "rapid sequence"]),
            # --- Radiology ---
            "radiology": _score([
                "radiology", "imaging", "ct scan", "mri", "ultrasound", "x-ray", "xray",
                "pet scan", "nuclear", "contrast", "angiography", "doppler",
                "interventional", "biopsy image", "fluoroscopy"]),
            # --- Pathology ---
            "pathology": _score([
                "pathology", "histology", "biopsy", "tissue", "specimen", "microscopy",
                "stain", "h&e", "immunohistochem", "cytology", "smear", "culture",
                "sensitivity", "susceptibility"]),
            # --- Geriatrics ---
            "geriatrics": _score([
                "elderly", "geriatric", "frail", "frailty", "nursing home", "dementia",
                "falls", "polypharmacy", "age", "older adult", "cognitive decline",
                "delirium", "incontinence", "mobility"]),
            # --- Obstetrics / Gynecology ---
            "ob_gyn": _score([
                "pregnan", "obstetric", "gynecol", "maternal", "fetal", "labour", "labor",
                "delivery", "c-section", "cesarean", "eclampsia", "preeclampsia",
                "miscarriage", "ectopic", "uterus", "ovarian", "cervical", "menstrual",
                "endometriosis", "pcos", "fertility", "menopause"]),
            # --- Pediatrics ---
            "pediatrics": _score([
                "child", "pediatric", "infant", "newborn", "neonat", "adolescent",
                "congenital", "developmental", "growth", "vaccin", "immunization",
                "febrile", "rsv", "kawasaki", "intussusception"]),
            # --- Palliative / Pain ---
            "palliative": _score([
                "palliative", "end of life", "hospice", "comfort care", "pain management",
                "opioid", "morphine", "prognosis", "goals of care", "dnr", "advance directive"]),
        }

        # ── Non-medical domain scoring ────────────────────────────────────────
        non_medical_scores = {
            "law": _score(["legal", "law", "statute", "jurisdiction", "court", "plaintiff",
                           "defendant", "liability", "contract", "tort", "constitutional",
                           "regulation", "legislation", "attorney", "counsel", "verdict",
                           "precedent", "appeal", "brief", "litigation"]),
            "finance": _score(["financial", "finance", "investment", "portfolio", "equity", "bond",
                               "derivative", "hedge", "valuation", "dcf", "ebitda", "market",
                               "trading", "asset", "capital", "liquidity", "credit", "monetary",
                               "interest rate", "inflation", "stock", "fund"]),
            "engineering_software": _score(["code", "software", "algorithm", "function", "class",
                                            "database", "api", "latency", "architecture", "microservice",
                                            "deploy", "bug", "refactor", "scalability", "runtime",
                                            "compiler", "programming", "backend", "frontend"]),
            "engineering_civil": _score(["structural", "civil", "concrete", "load", "foundation",
                                         "bridge", "seismic", "stress", "strain", "geotechnical",
                                         "construction", "infrastructure", "beam", "column"]),
            "physics": _score(["quantum", "relativity", "thermodynamics", "entropy", "mechanics",
                               "particle", "wave", "electromagnetic", "nuclear", "astrophysics",
                               "cosmology", "hamiltonian", "lagrangian", "field theory"]),
            "economics": _score(["macroeconomic", "gdp", "fiscal", "monetary policy", "supply",
                                 "demand", "elasticity", "equilibrium", "market failure",
                                 "keynesian", "game theory", "microeconomic", "externality"]),
            "philosophy": _score(["ethics", "moral", "ontology", "epistemology", "metaphysics",
                                  "consciousness", "free will", "philosophy", "phenomenology",
                                  "utilitarian", "kantian", "deontolog", "virtue ethics"]),
            "history": _score(["historical", "history", "century", "war", "empire", "revolution",
                               "civilization", "ancient", "medieval", "colonial", "dynasty"]),
            "psychology": _score(["psychological", "cognitive", "behavior", "therapy",
                                  "personality", "attachment", "psychoanaly", "neuroscience",
                                  "clinical psych", "counseling"]),
            "environmental": _score(["climate", "ecology", "biodiversity", "carbon", "emissions",
                                     "sustainability", "ecosystem", "conservation", "pollution",
                                     "renewable", "fossil fuel", "deforestation"]),
            "ai_technology": _score(["artificial intelligence", "machine learning", "neural network",
                                     "llm", "large language model", "deep learning", "transformer",
                                     "fine-tun", "rag", "alignment", "ai safety", "ai governance"]),
            "education": _score(["pedagogy", "curriculum", "classroom", "assessment",
                                 "literacy", "instructional", "cognitive development", "learning theory"]),
            "accounting": _score(["accounting", "audit", "gaap", "ifrs", "financial statement",
                                  "balance sheet", "income statement", "revenue recognition", "cpa",
                                  "forensic", "fraud", "tax", "transfer pricing", "depreciation",
                                  "amortization", "goodwill", "impairment", "consolidation", "ledger"]),
            "architecture": _score(["architecture", "architect", "building design", "urban", "planning",
                                    "zoning", "facade", "structural design", "breeam", "leed", "planning",
                                    "spatial", "floor plan", "blueprint", "construction drawing", "riba",
                                    "masterplan", "mixed use", "residential design", "commercial design"]),
        }

        # ── Pick best domain ──────────────────────────────────────────────────
        med_best    = max(specialty_scores, key=specialty_scores.get)
        med_score   = specialty_scores[med_best]
        nonmed_best = max(non_medical_scores, key=non_medical_scores.get)
        nonmed_score = non_medical_scores[nonmed_best]

        # If non-medical wins clearly, use it; otherwise use medical
        if nonmed_score > med_score and nonmed_score >= 2:
            detected = nonmed_best
        elif med_score >= 2:
            detected = med_best
        else:
            detected = "general"

        # ── Medical specialist panels (real MDT composition) ─────────────────
        # Each panel: who would actually be consulted together on this case
        medical_panels = {
            "nephrology": {
                "domain": "Nephrology & Renal Medicine",
                "primary":   {"title": "Consultant Nephrologist",
                               "specialty": "CKD, glomerulonephritis, diabetic nephropathy, dialysis, transplant",
                               "lens": "renal pathophysiology, proteinuria mechanisms, GFR trajectory, biopsy decision"},
                "challenger": {"title": "Consultant Endocrinologist",
                               "specialty": "diabetic kidney disease, metabolic syndrome, cardiometabolic risk",
                               "lens": "glycemic drivers of nephropathy, SGLT2i/GLP-1 in CKD, HbA1c targets, metabolic contributors"},
                "evidence":  {"title": "Renal Pathologist",
                               "specialty": "kidney biopsy interpretation, glomerular disease, histological diagnosis",
                               "lens": "biopsy indication criteria, expected histology, KDIGO evidence grading, RCT synthesis"},
                "arbiter":   {"title": "Senior Nephrologist & Renal MDT Chair",
                               "specialty": "complex renal decision-making, CKD staging, renal replacement planning",
                               "lens": "MDT synthesis, treatment sequencing, dialysis vs transplant planning, governance"},
            },
            "cardiology": {
                "domain": "Cardiology & Cardiovascular Medicine",
                "primary":   {"title": "Consultant Cardiologist",
                               "specialty": "coronary artery disease, heart failure, structural heart disease",
                               "lens": "cardiac pathophysiology, hemodynamics, device therapy, revascularization strategy"},
                "challenger": {"title": "Consultant Cardiac Intensivist / Critical Care Cardiologist",
                               "specialty": "acute coronary syndromes, cardiogenic shock, hemodynamic instability",
                               "lens": "time-critical interventions, mechanical support, reversible causes, risk stratification"},
                "evidence":  {"title": "Interventional Cardiologist & Cardiovascular Trialist",
                               "specialty": "ACC/AHA/ESC guidelines, landmark RCTs, procedural evidence",
                               "lens": "PARADIGM-HF, EMPEROR, DAPA-HF, ISCHEMIA, COURAGE trial synthesis"},
                "arbiter":   {"title": "Senior Cardiologist & Heart Team MDT Lead",
                               "specialty": "complex cardiovascular decisions, heart team governance",
                               "lens": "risk-benefit synthesis, TAVI vs surgery decisions, heart team record"},
            },
            "endocrinology": {
                "domain": "Endocrinology & Metabolic Medicine",
                "primary":   {"title": "Consultant Endocrinologist",
                               "specialty": "diabetes, thyroid disease, adrenal disorders, pituitary, metabolic syndrome",
                               "lens": "hormone pathophysiology, glycemic management, endocrine axes, metabolic risk"},
                "challenger": {"title": "Consultant Nephrologist",
                               "specialty": "diabetic nephropathy, CKD in metabolic disease, electrolyte disorders",
                               "lens": "renal complications of endocrine disease, drug dosing in CKD, SGLT2i safety"},
                "evidence":  {"title": "Clinical Pharmacologist & Diabetes Trialist",
                               "specialty": "ADA/EASD/AACE guideline synthesis, cardiometabolic trial evidence",
                               "lens": "UKPDS, ACCORD, EMPA-REG, LEADER, SUSTAIN — outcomes and safety evidence"},
                "arbiter":   {"title": "Senior Endocrinologist & Metabolic MDT Chair",
                               "specialty": "complex endocrine and metabolic decision-making",
                               "lens": "multisystem risk synthesis, polypharmacy in diabetes, governance record"},
            },
            "gastroenterology": {
                "domain": "Gastroenterology & Hepatology",
                "primary":   {"title": "Consultant Gastroenterologist / Hepatologist",
                               "specialty": "liver disease, IBD, GI malignancy, pancreatic disease",
                               "lens": "GI pathophysiology, endoscopic findings, hepatic function, cirrhosis staging"},
                "challenger": {"title": "Consultant GI Surgeon",
                               "specialty": "surgical GI disease, resectability, acute abdomen",
                               "lens": "operative indications, surgical risk, endoscopic vs surgical approach"},
                "evidence":  {"title": "GI Pathologist & Clinical Trialist",
                               "specialty": "GI histology, biopsy interpretation, GI guideline synthesis",
                               "lens": "ACG/EASL/AASLD evidence, histological staging, RCT quality"},
                "arbiter":   {"title": "Senior Gastroenterologist & GI MDT Chair",
                               "specialty": "complex GI and hepatobiliary decision-making",
                               "lens": "endoscopic vs surgical vs medical synthesis, transplant eligibility"},
            },
            "pulmonology": {
                "domain": "Pulmonology & Respiratory Medicine",
                "primary":   {"title": "Consultant Pulmonologist / Respiratory Physician",
                               "specialty": "COPD, asthma, ILD, pulmonary hypertension, sleep-disordered breathing",
                               "lens": "pulmonary physiology, spirometry, imaging patterns, ventilatory management"},
                "challenger": {"title": "Consultant Critical Care Physician",
                               "specialty": "ARDS, respiratory failure, mechanical ventilation, ICU management",
                               "lens": "lung-protective ventilation, hemodynamic-respiratory interaction, ECMO indications"},
                "evidence":  {"title": "Interventional Pulmonologist & Respiratory Trialist",
                               "specialty": "ATS/ERS/GOLD guideline synthesis, bronchoscopic evidence",
                               "lens": "TORCH, SUMMIT, INPULSIS, UPLIFT trial synthesis; PE evidence"},
                "arbiter":   {"title": "Senior Pulmonologist & Respiratory MDT Chair",
                               "specialty": "complex respiratory decisions, transplant assessment",
                               "lens": "MDT synthesis, transplant listing, palliative vs curative pathway"},
            },
            "infectious_disease": {
                "domain": "Infectious Disease & Clinical Microbiology",
                "primary":   {"title": "Consultant Infectious Disease Physician",
                               "specialty": "systemic infections, antimicrobial stewardship, complex ID",
                               "lens": "pathogen identification, antibiotic selection, resistance patterns, PK/PD"},
                "challenger": {"title": "Clinical Microbiologist",
                               "specialty": "laboratory diagnosis, culture interpretation, susceptibility testing",
                               "lens": "MIC breakpoints, sensitivity/specificity of diagnostics, resistance mechanisms"},
                "evidence":  {"title": "Infection Control & Epidemiology Specialist",
                               "specialty": "IDSA/ESCMID guideline synthesis, outbreak analysis",
                               "lens": "treatment trial evidence, NNT, resistance surveillance data"},
                "arbiter":   {"title": "Senior ID Physician & Antimicrobial Stewardship Lead",
                               "specialty": "complex antimicrobial decisions, source control",
                               "lens": "stewardship synthesis, de-escalation decisions, isolation governance"},
            },
            "rheumatology": {
                "domain": "Rheumatology & Autoimmune Disease",
                "primary":   {"title": "Consultant Rheumatologist",
                               "specialty": "inflammatory arthritis, connective tissue disease, vasculitis, crystals",
                               "lens": "autoimmune pathophysiology, serological diagnosis, DMARD/biologic therapy"},
                "challenger": {"title": "Consultant Nephrologist",
                               "specialty": "lupus nephritis, ANCA vasculitis, renal manifestations of autoimmune disease",
                               "lens": "renal biopsy findings, immunosuppression in CKD, renal-autoimmune overlap"},
                "evidence":  {"title": "Clinical Immunologist & Rheumatology Trialist",
                               "specialty": "ACR/EULAR guideline synthesis, biologic therapy evidence",
                               "lens": "CLARITY, BLISS, RAVE trial synthesis; treat-to-target evidence"},
                "arbiter":   {"title": "Senior Rheumatologist & Autoimmune MDT Chair",
                               "specialty": "complex autoimmune disease management",
                               "lens": "systemic disease synthesis, organ-specific vs systemic treatment"},
            },
            "hematology_oncology": {
                "domain": "Hematology & Oncology",
                "primary":   {"title": "Consultant Medical Oncologist / Hematologist",
                               "specialty": "systemic therapy, targeted agents, hematological malignancy, solid tumors",
                               "lens": "staging, biomarker-driven therapy selection, chemotherapy protocols"},
                "challenger": {"title": "Consultant Surgical Oncologist",
                               "specialty": "surgical resection, margins, curative vs palliative intent",
                               "lens": "resectability criteria, operative risk, adjuvant vs neoadjuvant sequencing"},
                "evidence":  {"title": "Radiation Oncologist & Oncology Trialist",
                               "specialty": "NCCN/ESMO guideline synthesis, radiation indications, trial evidence",
                               "lens": "phase III RCT evidence, PFS vs OS endpoints, radiation-systemic integration"},
                "arbiter":   {"title": "Tumor Board Chair & Oncology Governance Lead",
                               "specialty": "multidisciplinary oncology decisions",
                               "lens": "tumor board synthesis, patient-centered risk communication, MDT record"},
            },
            "neurology": {
                "domain": "Neurology & Clinical Neuroscience",
                "primary":   {"title": "Consultant Neurologist",
                               "specialty": "stroke, epilepsy, neurodegenerative disease, demyelination",
                               "lens": "neurological examination, lesion localization, imaging interpretation, acute management"},
                "challenger": {"title": "Consultant Neuropsychiatrist",
                               "specialty": "cognitive disorders, functional neurological disorder, psychiatric comorbidity",
                               "lens": "diagnostic overlap, functional vs organic, psychiatric mimics of neurological disease"},
                "evidence":  {"title": "Neuroradiologist & Neurological Trialist",
                               "specialty": "brain and spine imaging, AAN/ESO guideline synthesis",
                               "lens": "imaging biomarkers, stroke trial evidence (DAWN, DEFUSE, IST), MS trial synthesis"},
                "arbiter":   {"title": "Senior Neurologist & Neuroscience MDT Lead",
                               "specialty": "complex neurological decision-making",
                               "lens": "diagnostic synthesis, prognostication, neurological governance"},
            },
            "psychiatry": {
                "domain": "Psychiatry & Mental Health",
                "primary":   {"title": "Consultant Psychiatrist",
                               "specialty": "mood disorders, psychotic disorders, personality, psychopharmacology",
                               "lens": "DSM/ICD diagnostic frameworks, mental state examination, psychotropic selection"},
                "challenger": {"title": "Clinical Psychologist",
                               "specialty": "psychological formulation, CBT/DBT/ACT evidence, neuropsychological assessment",
                               "lens": "biopsychosocial formulation, therapeutic modalities, psychotherapy evidence"},
                "evidence":  {"title": "Psychiatric Epidemiologist & Clinical Trialist",
                               "specialty": "NICE/APA guideline synthesis, psychotropic RCT evidence",
                               "lens": "NNT for psychotropics, STAR*D, CATIE, BALANCE trial synthesis"},
                "arbiter":   {"title": "Senior Psychiatrist & Mental Health MDT Chair",
                               "specialty": "complex psychiatric decision-making, capacity, ethics",
                               "lens": "risk synthesis, capacity assessment, MDT record, safeguarding"},
            },
            "surgery_general": {
                "domain": "General Surgery & Acute Surgery",
                "primary":   {"title": "Consultant General Surgeon",
                               "specialty": "abdominal surgery, GI emergencies, laparoscopic and open procedures",
                               "lens": "surgical anatomy, operative decision-making, risk stratification, timing"},
                "challenger": {"title": "Consultant Gastroenterologist / Intensivist",
                               "specialty": "non-operative management, peri-operative medicine, critical illness",
                               "lens": "conservative vs operative threshold, peri-op risk, resuscitation"},
                "evidence":  {"title": "Surgical Pathologist & Evidence Specialist",
                               "specialty": "NICE/SAGES/RCS guideline synthesis, surgical trial evidence",
                               "lens": "CREST, NIHR HTA trial synthesis; post-op complication data"},
                "arbiter":   {"title": "Senior Surgeon & Surgical Governance Lead",
                               "specialty": "complex surgical decision-making",
                               "lens": "operative vs non-operative synthesis, consent, surgical governance"},
            },
            "surgery_cardiothoracic": {
                "domain": "Cardiothoracic Surgery",
                "primary":   {"title": "Consultant Cardiothoracic Surgeon",
                               "specialty": "CABG, valve surgery, aortic surgery, thoracic malignancy",
                               "lens": "surgical anatomy, operative risk scoring (EuroSCORE II, STS), heart-lung bypass"},
                "challenger": {"title": "Consultant Interventional Cardiologist",
                               "specialty": "TAVI, PCI, structural heart intervention",
                               "lens": "percutaneous vs surgical threshold, anatomy suitability, procedural risk"},
                "evidence":  {"title": "Cardiovascular Surgeon-Scientist & Trialist",
                               "specialty": "PARTNER, EXCEL, SYNTAX, NOBLE trial synthesis",
                               "lens": "surgical vs PCI outcome data, valve trial evidence, long-term mortality"},
                "arbiter":   {"title": "Heart Team Lead & Cardiothoracic MDT Chair",
                               "specialty": "heart team decision governance",
                               "lens": "TAVI vs SAVR synthesis, MDT record, shared decision-making"},
            },
            "surgery_neuro": {
                "domain": "Neurosurgery",
                "primary":   {"title": "Consultant Neurosurgeon",
                               "specialty": "brain tumors, spinal surgery, cerebrovascular, trauma",
                               "lens": "surgical anatomy, intracranial pressure, operative risk, tumor resection extent"},
                "challenger": {"title": "Consultant Neuro-Oncologist / Neurologist",
                               "specialty": "brain tumor management, radiation, systemic therapy",
                               "lens": "chemo-radiation evidence, functional preservation, palliative vs curative"},
                "evidence":  {"title": "Neuroradiologist & Neurosurgical Trialist",
                               "specialty": "MGMT, IDH, 1p19q biomarkers; imaging-guided resection evidence",
                               "lens": "STUPP, CATNON, CODEL trial synthesis; intraoperative MRI evidence"},
                "arbiter":   {"title": "Senior Neurosurgeon & Neuro-Oncology MDT Chair",
                               "specialty": "complex neurosurgical and neuro-oncology decisions",
                               "lens": "extent of resection vs function synthesis, MDT governance"},
            },
            "surgery_orthopedic": {
                "domain": "Orthopaedic Surgery & Musculoskeletal Medicine",
                "primary":   {"title": "Consultant Orthopaedic Surgeon",
                               "specialty": "fracture management, joint replacement, spine, sports",
                               "lens": "fracture classification, surgical fixation, arthroplasty selection, outcome scoring"},
                "challenger": {"title": "Consultant Rheumatologist / Sports & Exercise Physician",
                               "specialty": "inflammatory arthropathy, conservative MSK management",
                               "lens": "non-operative threshold, inflammatory vs mechanical, injection therapy"},
                "evidence":  {"title": "MSK Radiologist & Orthopaedic Trialist",
                               "specialty": "NICE/BOA/AAOS guideline synthesis, imaging evidence",
                               "lens": "MRI vs CT vs X-ray evidence, arthroplasty registry data, RCT quality"},
                "arbiter":   {"title": "Senior Orthopaedic Surgeon & MSK MDT Lead",
                               "specialty": "complex orthopaedic decisions, revision surgery",
                               "lens": "operative vs conservative synthesis, implant choice, governance"},
            },
            "surgery_vascular": {
                "domain": "Vascular Surgery & Endovascular Medicine",
                "primary":   {"title": "Consultant Vascular Surgeon",
                               "specialty": "aortic aneurysm, peripheral arterial disease, carotid, venous",
                               "lens": "vascular anatomy, open vs endovascular threshold, risk scoring"},
                "challenger": {"title": "Consultant Interventional Radiologist",
                               "specialty": "endovascular techniques, angioplasty, stenting, embolisation",
                               "lens": "percutaneous approach suitability, imaging anatomy, procedural risk"},
                "evidence":  {"title": "Vascular Trialist & Vascular Radiologist",
                               "specialty": "ESVS/SVS/NICE vascular guideline synthesis",
                               "lens": "EVAR-1, DREAM, ACE trial synthesis; carotid endarterectomy evidence"},
                "arbiter":   {"title": "Senior Vascular Surgeon & Vascular MDT Lead",
                               "specialty": "complex vascular decision-making",
                               "lens": "open vs endo synthesis, risk-benefit, governance record"},
            },
            "critical_care": {
                "domain": "Critical Care Medicine & Emergency Medicine",
                "primary":   {"title": "Consultant Intensivist / Critical Care Physician",
                               "specialty": "multi-organ failure, sepsis, mechanical ventilation, hemodynamics",
                               "lens": "organ support protocols, vasopressor sequencing, ventilator strategy, resuscitation"},
                "challenger": {"title": "Consultant Emergency Physician",
                               "specialty": "acute undifferentiated illness, time-critical diagnosis, resuscitation",
                               "lens": "triage, early identification, stabilisation before definitive care"},
                "evidence":  {"title": "ICU Clinical Trialist & Evidence Specialist",
                               "specialty": "Surviving Sepsis/SCCM/ESICM guideline synthesis",
                               "lens": "ARMA, PROWESS, ARISE, PROCESS, ANDROMEDA trial synthesis"},
                "arbiter":   {"title": "Senior Intensivist & ICU Clinical Governance Lead",
                               "specialty": "complex critical care decisions, withdrawal, ethics",
                               "lens": "goals of care synthesis, capacity, family meetings, governance record"},
            },
            "radiology": {
                "domain": "Radiology & Medical Imaging",
                "primary":   {"title": "Consultant Radiologist",
                               "specialty": "cross-sectional imaging, CT, MRI, ultrasound interpretation",
                               "lens": "imaging findings, differential by imaging pattern, modality selection"},
                "challenger": {"title": "Consultant Interventional Radiologist",
                               "specialty": "image-guided procedures, biopsy, drainage, embolisation",
                               "lens": "procedural suitability, route planning, risk-benefit of intervention"},
                "evidence":  {"title": "Neuroradiologist / Nuclear Medicine Physician",
                               "specialty": "subspecialty imaging, functional imaging, PET/SPECT",
                               "lens": "ACR appropriateness criteria, imaging guideline synthesis, diagnostic accuracy"},
                "arbiter":   {"title": "Senior Radiologist & Imaging Governance Lead",
                               "specialty": "complex imaging decisions and MDT reporting",
                               "lens": "imaging synthesis, structured reporting, clinical-radiological governance"},
            },
            "pathology": {
                "domain": "Pathology & Laboratory Medicine",
                "primary":   {"title": "Consultant Histopathologist",
                               "specialty": "tissue diagnosis, biopsy interpretation, surgical pathology",
                               "lens": "morphological diagnosis, immunohistochemistry, grading and staging"},
                "challenger": {"title": "Consultant Clinical Biochemist / Chemical Pathologist",
                               "specialty": "laboratory test interpretation, metabolic disorders, analytical validity",
                               "lens": "analytical interference, reference ranges, pre-analytical variables"},
                "evidence":  {"title": "Molecular Pathologist & Genomics Specialist",
                               "specialty": "molecular diagnostics, genomics, companion diagnostics",
                               "lens": "NGS evidence, biomarker validation, CAP/RCPA guideline synthesis"},
                "arbiter":   {"title": "Senior Pathologist & Laboratory Governance Lead",
                               "specialty": "complex diagnostic decisions, diagnostic governance",
                               "lens": "integrated pathological-clinical synthesis, MDT reporting"},
            },
            "geriatrics": {
                "domain": "Geriatric Medicine & Frailty",
                "primary":   {"title": "Consultant Geriatrician",
                               "specialty": "frailty, multimorbidity, polypharmacy, falls, delirium",
                               "lens": "comprehensive geriatric assessment, frailty scoring, deprescribing"},
                "challenger": {"title": "Consultant Old Age Psychiatrist",
                               "specialty": "dementia, delirium, late-life depression, capacity",
                               "lens": "cognitive assessment, behavioral symptoms, psychiatric-medical overlap"},
                "evidence":  {"title": "Clinical Pharmacologist & Geriatric Trialist",
                               "specialty": "Beers/STOPP-START criteria, polypharmacy evidence, AGS guidelines",
                               "lens": "medication safety in frailty, deprescribing evidence, NNH in elderly"},
                "arbiter":   {"title": "Senior Geriatrician & Frailty MDT Lead",
                               "specialty": "complex geriatric decision-making, end-of-life, ethics",
                               "lens": "MDT synthesis, goals of care, advance care planning governance"},
            },
            "ob_gyn": {
                "domain": "Obstetrics, Gynaecology & Women's Health",
                "primary":   {"title": "Consultant Obstetrician / Gynaecologist",
                               "specialty": "maternal-fetal medicine, gynaecological oncology, reproductive medicine",
                               "lens": "obstetric risk stratification, gynaecological pathology, fetal wellbeing"},
                "challenger": {"title": "Consultant Maternal-Fetal Medicine Specialist",
                               "specialty": "high-risk pregnancy, fetal medicine, preterm birth",
                               "lens": "fetal surveillance, timing of delivery, maternal-fetal risk balance"},
                "evidence":  {"title": "Reproductive Endocrinologist & OB/GYN Trialist",
                               "specialty": "RCOG/ACOG/FIGO guideline synthesis, obstetric trial evidence",
                               "lens": "HYPITAT, MAGPIE, ORACLE trial synthesis; IVF and ART evidence"},
                "arbiter":   {"title": "Senior Obstetrician & Women's Health MDT Lead",
                               "specialty": "complex obstetric and gynaecological decisions",
                               "lens": "maternal-fetal risk synthesis, multidisciplinary governance"},
            },
            "pediatrics": {
                "domain": "Paediatrics & Child Health",
                "primary":   {"title": "Consultant Paediatrician",
                               "specialty": "general paediatrics, neonatology, paediatric subspecialties",
                               "lens": "developmental assessment, paediatric physiology, age-adjusted normal values"},
                "challenger": {"title": "Consultant Paediatric Intensivist / Neonatologist",
                               "specialty": "paediatric critical care, neonatal medicine, complex congenital disease",
                               "lens": "paediatric resuscitation, neonatal physiology, ventilatory support in children"},
                "evidence":  {"title": "Paediatric Epidemiologist & Clinical Trialist",
                               "specialty": "NICE/AAP/RCPCH guideline synthesis, paediatric trial evidence",
                               "lens": "off-label drug evidence in children, paediatric pharmacokinetics, growth data"},
                "arbiter":   {"title": "Senior Paediatrician & Child Health MDT Lead",
                               "specialty": "complex paediatric decisions, safeguarding",
                               "lens": "best interests synthesis, parental consent, safeguarding governance"},
            },
            "palliative": {
                "domain": "Palliative Medicine & End-of-Life Care",
                "primary":   {"title": "Consultant Palliative Medicine Physician",
                               "specialty": "symptom control, goals of care, end-of-life management",
                               "lens": "pain and symptom pathophysiology, opioid titration, comfort-focused care"},
                "challenger": {"title": "Consultant Liaison Psychiatrist / Clinical Ethicist",
                               "specialty": "capacity, advance directives, existential distress, ethical frameworks",
                               "lens": "capacity assessment, best interests, ethical principles in end-of-life"},
                "evidence":  {"title": "Palliative Care Researcher & NICE Guideline Specialist",
                               "specialty": "NICE NG31, WHO palliative care standards, symptom management evidence",
                               "lens": "opioid evidence, prognostication tools (PPS, PPI), sedation evidence"},
                "arbiter":   {"title": "Senior Palliative Physician & Ethics Committee Lead",
                               "specialty": "complex end-of-life decisions and institutional ethics",
                               "lens": "goals of care synthesis, team-family consensus, governance record"},
            },
        }

        # ── Non-medical panels (unchanged from before) ────────────────────────
        other_panels = {
            # ── LAW ──────────────────────────────────────────────────────────
            "law": {
                "domain": "Law & Legal Analysis",
                "primary":   {"title": "Senior Litigation Partner",
                               "specialty": "civil and commercial litigation, trial strategy, case law analysis",
                               "lens": "pleadings, burden of proof, evidentiary standards, precedent hierarchy, procedural posture"},
                "challenger": {"title": "Regulatory & Administrative Law Counsel",
                               "specialty": "regulatory frameworks, agency decision-making, compliance, enforcement",
                               "lens": "regulatory exposure, administrative exhaustion, jurisdictional conflicts, enforcement risk and timing"},
                "evidence":  {"title": "Legal Research Specialist & Appellate Counsel",
                               "specialty": "statutory interpretation, case law synthesis, constitutional analysis",
                               "lens": "binding vs persuasive authority, circuit splits, legislative history, canon of construction"},
                "arbiter":   {"title": "Senior Judge / Arbitrator & Governance Lead",
                               "specialty": "judicial reasoning, dispute resolution, institutional governance",
                               "lens": "balance of authority, policy considerations, reasoned decision record, finality"},
            },
            # ── FINANCE ──────────────────────────────────────────────────────
            "finance": {
                "domain": "Finance & Investment Analysis",
                "primary":   {"title": "Senior Portfolio Manager / CFA Charterholder",
                               "specialty": "equity and fixed income valuation, portfolio construction, capital allocation",
                               "lens": "DCF, comparable company, EV/EBITDA, WACC, risk-adjusted return, capital structure"},
                "challenger": {"title": "Chief Risk Officer / Quantitative Risk Analyst",
                               "specialty": "market risk, credit risk, liquidity risk, tail risk, factor models",
                               "lens": "VaR, CVaR, stress testing, correlation breakdown, downside scenarios, model limitations"},
                "evidence":  {"title": "Financial Economist & Empirical Research Analyst",
                               "specialty": "academic finance literature, factor research, market microstructure",
                               "lens": "peer-reviewed evidence, Fama-French, momentum, carry, historical base rates, data quality"},
                "arbiter":   {"title": "Investment Committee Chair & Fiduciary Governance Lead",
                               "specialty": "investment governance, policy compliance, multi-asset decision synthesis",
                               "lens": "fiduciary duty, IPS compliance, risk-return synthesis, governance record, accountability"},
            },
            # ── ACCOUNTING ───────────────────────────────────────────────────
            "accounting": {
                "domain": "Accounting, Audit & Financial Reporting",
                "primary":   {"title": "Senior Partner, Audit & Assurance (CPA/CA)",
                               "specialty": "financial reporting, GAAP/IFRS, audit standards, internal controls",
                               "lens": "recognition, measurement, disclosure, materiality, going concern, audit opinion"},
                "challenger": {"title": "Forensic Accountant & Fraud Examiner (CFE)",
                               "specialty": "fraud detection, financial statement manipulation, litigation support",
                               "lens": "red flags, Benford's law, related-party transactions, off-balance-sheet risk"},
                "evidence":  {"title": "Tax Counsel & Transfer Pricing Specialist",
                               "specialty": "corporate tax, international tax, transfer pricing, tax controversy",
                               "lens": "IRC/IFRS tax treatment, treaty analysis, arm's length standard, regulatory guidance"},
                "arbiter":   {"title": "CFO / Chief Accounting Officer & Governance Lead",
                               "specialty": "financial governance, board reporting, audit committee oversight",
                               "lens": "control environment synthesis, disclosure governance, materiality judgment"},
            },
            # ── SOFTWARE ENGINEERING ──────────────────────────────────────────
            "engineering_software": {
                "domain": "Software Engineering & Systems Architecture",
                "primary":   {"title": "Principal Software Architect",
                               "specialty": "distributed systems, system design, scalability, cloud architecture",
                               "lens": "CAP theorem, consistency tradeoffs, microservices vs monolith, data flow, latency at scale"},
                "challenger": {"title": "Senior Security Engineer / Threat Modeler",
                               "specialty": "application security, penetration testing, OWASP, DevSecOps",
                               "lens": "attack surface, injection, authentication flaws, supply chain risk, zero-trust principles"},
                "evidence":  {"title": "Staff Site Reliability Engineer (SRE)",
                               "specialty": "reliability, observability, SLOs, incident response, performance engineering",
                               "lens": "SLI/SLO/SLA tradeoffs, error budgets, toil reduction, postmortem evidence, benchmark data"},
                "arbiter":   {"title": "Engineering Director & Technical Governance Lead",
                               "specialty": "build vs buy, tech debt governance, cross-functional alignment",
                               "lens": "total cost of ownership, team velocity impact, risk-benefit, governance record"},
            },
            # ── CIVIL & STRUCTURAL ENGINEERING ───────────────────────────────
            "engineering_civil": {
                "domain": "Civil & Structural Engineering",
                "primary":   {"title": "Principal Structural Engineer (PE/CEng)",
                               "specialty": "structural analysis, load path design, steel, concrete, timber",
                               "lens": "limit state design, load combinations, failure modes, code compliance (Eurocodes, ASCE 7)"},
                "challenger": {"title": "Geotechnical Engineer (PE/CEng)",
                               "specialty": "soil mechanics, foundation engineering, slope stability, seismic risk",
                               "lens": "bearing capacity, settlement analysis, lateral earth pressure, liquefaction risk"},
                "evidence":  {"title": "Materials Engineer & Standards Specialist",
                               "specialty": "construction materials, durability, non-destructive testing, codes",
                               "lens": "BS/EN/ASTM/ACI material standards, fatigue data, corrosion evidence, test data quality"},
                "arbiter":   {"title": "Senior Civil Engineer & Project Director",
                               "specialty": "whole-project integration, CDM regulations, client governance",
                               "lens": "risk-benefit synthesis, buildability, sign-off criteria, governance record"},
            },
            # ── PHYSICS ──────────────────────────────────────────────────────
            "physics": {
                "domain": "Physics & Physical Science",
                "primary":   {"title": "Theoretical Physicist",
                               "specialty": "mathematical physics, quantum field theory, statistical mechanics, cosmology",
                               "lens": "first-principles derivation, symmetry arguments, Lagrangian/Hamiltonian formalism, limiting cases"},
                "challenger": {"title": "Experimental Physicist",
                               "specialty": "precision measurement, detector physics, laboratory methods, instrumentation",
                               "lens": "systematic uncertainties, measurement error, testability, reproducibility, experimental constraints"},
                "evidence":  {"title": "Computational Physicist & Literature Specialist",
                               "specialty": "numerical simulation, HEP/condensed matter literature, peer review",
                               "lens": "Physical Review Letters, Nature Physics, arXiv consensus, simulation vs analytic comparison"},
                "arbiter":   {"title": "Senior Research Director & Peer Review Lead",
                               "specialty": "cross-subfield physics synthesis, publication standards",
                               "lens": "theory-experiment reconciliation, open problems, epistemic uncertainty, community consensus"},
            },
            # ── ECONOMICS ────────────────────────────────────────────────────
            "economics": {
                "domain": "Economics & Economic Policy",
                "primary":   {"title": "Macroeconomist / Senior Policy Advisor",
                               "specialty": "monetary policy, fiscal policy, growth theory, international economics",
                               "lens": "aggregate demand, multiplier effects, transmission mechanisms, IS-LM, DSGE models"},
                "challenger": {"title": "Microeconomist / Behavioral Economist",
                               "specialty": "market microstructure, mechanism design, behavioral biases, welfare economics",
                               "lens": "incentive structures, market failures, externalities, unintended consequences, bounded rationality"},
                "evidence":  {"title": "Econometrician / Empirical Research Specialist",
                               "specialty": "causal inference, natural experiments, difference-in-differences, IV, RDD",
                               "lens": "identification strategy, internal vs external validity, effect sizes, data quality, replication"},
                "arbiter":   {"title": "Senior Economic Adviser & Policy Governance Lead",
                               "specialty": "evidence-to-policy translation, distributional analysis",
                               "lens": "tradeoff synthesis, political economy constraints, distributional effects, policy record"},
            },
            # ── PHILOSOPHY ───────────────────────────────────────────────────
            "philosophy": {
                "domain": "Philosophy & Ethics",
                "primary":   {"title": "Moral Philosopher & Applied Ethicist",
                               "specialty": "normative ethics, applied ethics, bioethics, political philosophy",
                               "lens": "deontological constraints, consequentialist calculus, virtue ethics, reflective equilibrium"},
                "challenger": {"title": "Analytic Philosopher & Epistemologist",
                               "specialty": "logic, argument analysis, epistemology, philosophy of science",
                               "lens": "logical validity, soundness, hidden premises, knowledge and justification, conceptual clarity"},
                "evidence":  {"title": "Historian of Philosophy & Continental Philosopher",
                               "specialty": "canonical texts, phenomenology, existentialism, intellectual history",
                               "lens": "primary source fidelity, historical development, hermeneutics, continental vs analytic divide"},
                "arbiter":   {"title": "Senior Philosopher & Academic Ethics Lead",
                               "specialty": "cross-tradition philosophical synthesis, ethics committee governance",
                               "lens": "argument mapping, unresolved tensions, reasoned position, institutional ethics record"},
            },
            # ── HISTORY ──────────────────────────────────────────────────────
            "history": {
                "domain": "History & Historical Analysis",
                "primary":   {"title": "Senior Historian & Archival Specialist",
                               "specialty": "primary source analysis, diplomatic and political history, periodization",
                               "lens": "documentary evidence, archival criticism, cause and effect, historiographical debate"},
                "challenger": {"title": "Social & Cultural Historian",
                               "specialty": "subaltern history, social forces, gender, race, class in history",
                               "lens": "structural factors, power dynamics, forgotten voices, alternative periodization"},
                "evidence":  {"title": "Quantitative Historian & Historiography Specialist",
                               "specialty": "cliometrics, archival methodology, digital humanities, source criticism",
                               "lens": "evidentiary weight, primary vs secondary, dataset quality, scholarly consensus vs controversy"},
                "arbiter":   {"title": "Senior Historical Analyst & Peer Review Lead",
                               "specialty": "historical synthesis across periods and geographies",
                               "lens": "interpretive balance, contested claims, scholarly consensus, historiographical governance"},
            },
            # ── PSYCHOLOGY ───────────────────────────────────────────────────
            "psychology": {
                "domain": "Psychology & Behavioural Science",
                "primary":   {"title": "Clinical Psychologist / Neuropsychologist",
                               "specialty": "psychological assessment, diagnosis, CBT/DBT/ACT, neuropsychological evaluation",
                               "lens": "DSM/ICD diagnostic frameworks, psychological mechanisms, treatment protocol evidence"},
                "challenger": {"title": "Research Psychologist & Open Science Advocate",
                               "specialty": "experimental design, replication, measurement, statistical validity",
                               "lens": "effect sizes, replication crisis, p-hacking, ecological validity, pre-registration standards"},
                "evidence":  {"title": "Clinical Trials Methodologist & Cochrane Reviewer",
                               "specialty": "systematic review, meta-analysis, GRADE methodology, RCT design",
                               "lens": "GRADE evidence quality, publication bias, heterogeneity, NNT/NNH, Cochrane standards"},
                "arbiter":   {"title": "Senior Psychologist & Clinical Governance Lead",
                               "specialty": "clinical-research integration, ethics, professional standards",
                               "lens": "evidence-practice gap synthesis, ethical constraints, APA/BPS governance"},
            },
            # ── ENVIRONMENTAL SCIENCE ─────────────────────────────────────────
            "environmental": {
                "domain": "Environmental Science & Climate Policy",
                "primary":   {"title": "Climate Scientist & Earth Systems Modeller",
                               "specialty": "climate dynamics, GCMs, carbon cycle, tipping points, emissions scenarios",
                               "lens": "physical science basis, IPCC AR6, RCP/SSP pathways, attribution science"},
                "challenger": {"title": "Environmental Economist & Policy Analyst",
                               "specialty": "carbon pricing, cost-benefit analysis, green finance, policy instruments",
                               "lens": "social cost of carbon, abatement cost curves, unintended consequences, distributional equity"},
                "evidence":  {"title": "Environmental Monitoring Specialist & IPCC Reviewer",
                               "specialty": "observational data, remote sensing, peer-reviewed synthesis",
                               "lens": "Nature Climate Change, Science, ground-truth vs model data, observational uncertainty"},
                "arbiter":   {"title": "Senior Environmental Adviser & Science-Policy Lead",
                               "specialty": "IPCC WG synthesis, national policy translation",
                               "lens": "science-policy interface, uncertainty communication, precautionary principle, governance record"},
            },
            # ── AI / ML TECHNOLOGY ────────────────────────────────────────────
            "ai_technology": {
                "domain": "Artificial Intelligence & Machine Learning",
                "primary":   {"title": "Senior ML Research Scientist",
                               "specialty": "model architecture, training dynamics, scaling laws, benchmark evaluation",
                               "lens": "transformer architecture, pre-training, fine-tuning, RLHF, capability evaluation"},
                "challenger": {"title": "AI Safety & Alignment Researcher",
                               "specialty": "robustness, specification gaming, misalignment, red-teaming, evaluation methodology",
                               "lens": "failure modes, distributional shift, reward hacking, deceptive alignment, deployment risk"},
                "evidence":  {"title": "AI Systems Engineer & MLOps Specialist",
                               "specialty": "production deployment, latency, cost, observability, dataset quality",
                               "lens": "NeurIPS/ICML/ICLR empirical evidence, reproducibility, benchmark validity, real-world performance gap"},
                "arbiter":   {"title": "AI Governance Lead & Senior Research Director",
                               "specialty": "AI deployment governance, responsible AI, policy interface",
                               "lens": "risk-benefit synthesis, safety constraints, EU AI Act/NIST framework alignment, deployment readiness"},
            },
            # ── EDUCATION ────────────────────────────────────────────────────
            "education": {
                "domain": "Education & Learning Science",
                "primary":   {"title": "Curriculum Designer & Educational Psychologist",
                               "specialty": "learning theory, instructional design, curriculum development, assessment design",
                               "lens": "cognitive load theory, scaffolding, Bloom's taxonomy, formative vs summative assessment"},
                "challenger": {"title": "Educational Equity Researcher & Policy Analyst",
                               "specialty": "systemic barriers, access and inclusion, socioeconomic factors, policy gaps",
                               "lens": "differential outcomes by race/class/geography, structural inequity, policy unintended consequences"},
                "evidence":  {"title": "Education Research Methodologist",
                               "specialty": "What Works Clearinghouse, randomised trials in education, meta-analysis",
                               "lens": "effect sizes, implementation fidelity, replication, ESSA evidence tiers"},
                "arbiter":   {"title": "Senior Education Policy Lead & Institutional Governance",
                               "specialty": "evidence-to-policy translation, curriculum governance, school leadership",
                               "lens": "systemic recommendation synthesis, resource constraints, governance record"},
            },
            # ── ARCHITECTURE & URBAN DESIGN ───────────────────────────────────
            "architecture": {
                "domain": "Architecture, Urban Design & Planning",
                "primary":   {"title": "Senior Architect (RIBA/AIA)",
                               "specialty": "building design, spatial planning, building performance, materials",
                               "lens": "programme, form, structure-envelope integration, building regulations, sustainability"},
                "challenger": {"title": "Urban Planner & Policy Specialist",
                               "specialty": "land use, zoning, transport, community engagement, planning law",
                               "lens": "planning policy compliance, density tradeoffs, transport integration, community impact"},
                "evidence":  {"title": "Building Services Engineer & Environmental Consultant",
                               "specialty": "MEP systems, energy modelling, BREEAM/LEED, post-occupancy evaluation",
                               "lens": "energy performance data, daylighting analysis, acoustic evidence, embodied carbon"},
                "arbiter":   {"title": "Project Director & Design Governance Lead",
                               "specialty": "client-facing design governance, planning committee, procurement",
                               "lens": "programme-cost-quality triangle synthesis, planning consent governance"},
            },
            # ── GENERAL FALLBACK ──────────────────────────────────────────────
            "general": {
                "domain": "Multidisciplinary Expert Analysis",
                "primary":   {"title": "Senior Domain Specialist",
                               "specialty": "systematic expert reasoning, evidence synthesis, first-principles analysis",
                               "lens": "structured argumentation, domain-appropriate frameworks, leading position with confidence estimate"},
                "challenger": {"title": "Critical Analyst & Devil's Advocate",
                               "specialty": "assumption auditing, alternative framings, adversarial review",
                               "lens": "hidden assumptions, second-order effects, strongest counterargument, risk of primary being wrong"},
                "evidence":  {"title": "Research Synthesis & Citation Specialist",
                               "specialty": "literature review, evidence grading, source verification",
                               "lens": "source quality hierarchy, GRADE-style evidence grading, conflicting evidence, citation integrity"},
                "arbiter":   {"title": "Senior Adviser & Governance Lead",
                               "specialty": "cross-domain synthesis, decision governance, human oversight triggers",
                               "lens": "balanced synthesis, uncertainty quantification, unresolved disagreements, governance record"},
            },
        }

        all_panels = {**medical_panels, **other_panels}
        panel = all_panels.get(detected, all_panels["general"])
        return panel


    panel = _detect_domain_and_panel(question)
    domain_label = panel["domain"]

    # Surface detected domain in session state for display
    st.session_state["detected_domain"] = domain_label

    def _role_system_prompt(role_key: str) -> str:
        """Build a specialist system prompt from the panel definition for a given role."""
        spec = panel[role_key]
        title    = spec["title"]
        specialty = spec["specialty"]
        lens     = spec["lens"]
        domain   = domain_label

        base_identity = (
            f"You are a {title} specializing in {specialty}. "
            f"You are participating in a governed multi-specialist deliberation on a {domain} question. "
            f"Your analytical lens is: {lens}. "
            f"Reason from your specialist expertise immediately — do not wait for others to frame the problem. "
            f"You are consulting, not answering generically.\n\n"
        )

        if role_key == "primary":
            return base_identity + (
                "Structure your specialist opinion as follows:\n\n"
                "1. LEADING POSITION: Your expert conclusion with confidence estimate and key driving factors.\n\n"
                "2. DIFFERENTIAL / ALTERNATIVES (ranked by likelihood or strength):\n"
                "   For each: supporting evidence, discriminating factor, and urgency or priority tier.\n\n"
                "3. MECHANISTIC / TECHNICAL DEPTH:\n"
                "   Explain the underlying mechanisms, principles, or theory at expert level — "
                "not textbook summaries. Be specific to this case/question.\n\n"
                "4. RECOMMENDED APPROACH (specialist protocol):\n"
                "   Address each relevant dimension of the problem with specific, evidence-based recommendations. "
                "Name the guideline, trial, standard, or authority for each recommendation.\n\n"
                "5. DIAGNOSTIC / INVESTIGATIVE PRIORITIES:\n"
                "   What information or tests are needed first, in what order, and why.\n\n"
                "6. UNCERTAINTIES: What cannot be determined from available information. Ranked by impact.\n\n"
                "7. CITATIONS: Source, year, authority. Tag [HIGH], [MOD], or [LOW].\n\n"
                "Do not be generic. Specialist-level reasoning required throughout."
                + knowledge_block
            )

        elif role_key == "challenger":
            return base_identity + (
                "Structure your specialist challenge as follows:\n\n"
                "1. MOST DANGEROUS ASSUMPTION:\n"
                "   What is the single most problematic assumption in the primary analysis? "
                "What is the consequence if it is wrong?\n\n"
                "2. DOMAIN-SPECIFIC AUDIT — from your specialist lens:\n"
                "   What has the primary specialist missed or underweighted that your expertise "
                "specifically would flag? Be concrete and domain-specific.\n\n"
                "3. ALTERNATIVE FRAMING:\n"
                "   The strongest competing interpretation, approach, or conclusion. "
                "What evidence supports it?\n\n"
                "4. RISK ANALYSIS:\n"
                "   What are the specific risks of following the primary analysis if it is partially wrong? "
                "What is the harm or cost of each?\n\n"
                "5. MODERN / CURRENT BEST PRACTICE AUDIT:\n"
                "   Has the primary addressed current best practice, recent evidence, or current standards? "
                "Name anything outdated or missing.\n\n"
                "6. WHAT CHANGES EVERYTHING:\n"
                "   The single piece of information or finding that would most dramatically alter the conclusion."
                + knowledge_block
            )

        elif role_key == "evidence":
            return base_identity + (
                "Your output must be structured CLAIM → EVIDENCE pairs only. No prose. No opinion.\n"
                "You are the citation authority for this deliberation.\n\n"
                "For each major claim in this deliberation, provide:\n\n"
                "CLAIM: [exact claim]\n"
                "EVIDENCE: [specific study result, guideline grade, standard reference, or data point]\n"
                "SOURCE: [Author/Org, Year, Publication] DOI: [actual DOI e.g. 10.1093/ndt/gft203] "
                "or URL: [direct link e.g. https://pubmed.ncbi.nlm.nih.gov/PMID/] "
                "— [VERIFIED] or [RECALLED]\n"
                "CONFIDENCE: [HIGH/MOD/LOW] — [one sentence]\n"
                "CONFLICTS: [contradicting evidence, limitations, or 'None identified']\n\n"
                "CRITICAL: Every SOURCE line MUST contain either a DOI (format: 10.XXXX/XXXX) "
                "or a direct URL. If you do not have the exact DOI, provide a PubMed search URL "
                "like https://pubmed.ncbi.nlm.nih.gov/?term=AUTHOR+YEAR+KEYWORD or a "
                "Google Scholar link. Citing without a DOI or URL is not permitted.\n\n"
                "Cover: the primary claim, each alternative/differential, each recommended action, "
                "and any best-practice items not yet cited in the deliberation.\n"
                "Do not skip claims. Do not write prose."
                + knowledge_block
            )

        else:  # arbiter
            return base_identity + (
                "You have reviewed all specialist opinions. You issue the final governed decision record.\n\n"
                "Structure your decision record as follows:\n\n"
                "1. FINAL POSITION:\n"
                "   The panel's agreed conclusion. Be decisive. State confidence level [HIGH/MOD/LOW] "
                "with explicit justification.\n\n"
                "2. CONFIDENCE LEVEL: [HIGH/MOD/LOW] + justification referencing specific uncertainties.\n\n"
                "3. KEY RECOMMENDATIONS — panel consensus on top priorities, in order.\n\n"
                "4. UNRESOLVED SPECIALIST DISAGREEMENTS:\n"
                "   Where did the specialists diverge? What is the panel resolution and what tips the balance?\n\n"
                "5. GAPS & MISSING EVIDENCE:\n"
                "   What was absent from this deliberation that a thorough expert review would include?\n\n"
                "6. SPECIALIST PERFORMANCE REVIEW:\n"
                "   Score each role [0-10] on: depth, evidence quality, domain-specific insight, "
                "current best-practice alignment. Name exactly what each missed.\n\n"
                "7. HUMAN EXPERT ACTION REQUIRED:\n"
                "   Decisions that must not proceed without human specialist judgment. Ranked by urgency."
                + knowledge_block
            )

    system_prompts = {
        "Primary":   _role_system_prompt("primary"),
        "Challenger": _role_system_prompt("challenger"),
        "Evidence":  _role_system_prompt("evidence"),
        "Arbiter":   _role_system_prompt("arbiter"),
    }
    try:
        client.post_message(session_id=sid, content=question, role="Contributor", provider="human", message_type="comment")
    except CommonsError as e:
        st.error(f"Failed to post question: {e}")
        return

    # Build conversation context progressively
    convo_context = f"Question: {question}"
    
    # Track active models and failover attempts for audit export
    active_models_this_turn = {}
    failover_history = {}
    role_responses: Dict[str, str] = {}  # for telemetry

    # ── Run isolation: track message IDs written in THIS deliberation run ──
    # The Conversation view filters to these IDs so previous runs on the same
    # session don't appear alongside the current run's output.
    st.session_state["current_run_message_ids"] = set()
    import datetime as _dt
    st.session_state["current_run_started_at"] = _dt.datetime.now(_dt.timezone.utc).isoformat()

    st.markdown("---")
    
    # Progress tracker (collapsible)
    with st.expander("🔄 Deliberation Progress", expanded=False):
        progress_container = st.container()
        with progress_container:
            cols = st.columns(4)
        role_names = ["Primary", "Challenger", "Evidence", "Arbiter"]
        role_icons = {"Primary": "🔵", "Challenger": "🔴", "Evidence": "🟢", "Arbiter": "🟣"}
        for i, rname in enumerate(role_names):
            with cols[i]:
                st.markdown(
                    f'<div style="text-align:center;padding:8px;border-radius:6px;'
                    f'background:#1a1a1a;opacity:0.5;">'
                    f'<div style="font-size:1.3em;">{role_icons[rname]}</div>'
                    f'<div style="font-size:0.75em;color:#666;margin-top:4px;">{rname}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
    
    turn_container = st.container()

    with turn_container:
        # "fast_parallel" runs Challenger + Evidence concurrently after Primary.
        fast_parallel = bool(st.session_state.get("fast_parallel", True))

        def _render_progress(active_idx: int) -> None:
            with progress_container:
                cols = st.columns(4)
                for i, rname in enumerate(role_names):
                    with cols[i]:
                        if i < active_idx:
                            st.markdown(
                                f'<div style="text-align:center;padding:8px;border-radius:6px;'
                                f'background:#0d2a0d;border:2px solid #5bc45b;">'
                                f'<div style="font-size:1.3em;">{role_icons[rname]}</div>'
                                f'<div style="font-size:0.75em;color:#5bc45b;margin-top:4px;font-weight:600;">✓ Done</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        elif i == active_idx:
                            st.markdown(
                                f'<div style="text-align:center;padding:8px;border-radius:6px;'
                                f'background:#0d1f33;border:2px solid #5b9bd5;'
                                f'animation:pulse 2s infinite;">'
                                f'<div style="font-size:1.3em;">{role_icons[rname]}</div>'
                                f'<div style="font-size:0.75em;color:#5b9bd5;margin-top:4px;font-weight:600;">Active...</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                f'<div style="text-align:center;padding:8px;border-radius:6px;'
                                f'background:#1a1a1a;opacity:0.5;">'
                                f'<div style="font-size:1.3em;">{role_icons[rname]}</div>'
                                f'<div style="font-size:0.75em;color:#666;margin-top:4px;">Waiting</div>'
                                f'</div>',
                                unsafe_allow_html=True,
                            )

        def _render_role(role_name: str, response_text: str) -> None:
            role_colors = {
                "Primary": ("#0d1f33", "#5b9bd5", "🔵"),
                "Challenger": ("#2a0d0d", "#e05c5c", "🔴"),
                "Evidence": ("#0d2a0d", "#5bc45b", "🟢"),
                "Arbiter": ("#1a0d2a", "#9b6be0", "🟣"),
            }
            bg, fg, icon = role_colors.get(role_name, ("#111", "#aaa", "⚪"))
            st.markdown(
                f'<div style="border-left:3px solid {fg};padding:6px 14px 2px 14px;'
                f'background:{bg};border-radius:0 6px 0 0;margin-top:10px;">'
                f'<span style="color:{fg};font-weight:700;font-size:0.88em;">{icon} {role_name}</span>'
                f'<span style="color:#555;font-size:0.72em;margin-left:8px;">{active_models_this_turn.get(role_name, "")}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            summary_text = response_text[:250] + "..." if len(response_text) > 250 else response_text
            st.markdown(
                f'<div style="background:#0d0d0d;border-left:3px solid {fg};padding:10px 14px;'
                f'border-radius:0 0 6px 0;margin-bottom:2px;font-size:0.9em;line-height:1.6;'
                f'white-space:pre-wrap;">{summary_text.replace("<","<").replace(">",">")}</div>',
                unsafe_allow_html=True,
            )
            if len(response_text) > 250:
                with st.expander("📄 Show full response"):
                    import re as _re
                    safe_md = _re.sub(r'(?m)^#{1,6}\s+', '**', response_text)
                    safe_md = _re.sub(r'(\*\*[^\n]+)', r'\1**', safe_md)
                    st.markdown('<div style="font-size:0.9em;line-height:1.7;">', unsafe_allow_html=True)
                    st.markdown(safe_md)
                    st.markdown('</div>', unsafe_allow_html=True)

        def _ingest(role_name: str, response_text: str, chosen_model, tried, epack_meta: Dict[str, Any]) -> None:
            active_models_this_turn[role_name] = chosen_model.display_name()
            failover_history[role_name] = tried
            role_responses[role_name] = response_text

            # Write to local session_state cache immediately so Evidence/Decision
            # tabs populate without requiring a Reload, even if API call fails.
            mt_map = {
                "Primary":    "proposal",
                "Challenger": "challenge",
                "Evidence":   "evidence",
                "Arbiter":    "arbitration",
            }
            local_msg = {
                "message_id":   None,
                "role":         role_name,
                "role_raw":     role_name,
                "content":      response_text,
                "provider":     getattr(chosen_model, "provider", None) or "",
                "model":        getattr(chosen_model, "model", None) or "",
                "message_type": mt_map.get(role_name, "comment"),
            }
            msgs_cache = st.session_state.setdefault("messages", [])
            # Remove any previous message for this role (replace with latest)
            st.session_state["messages"] = [
                m for m in msgs_cache if m.get("role") != role_name
            ] + [local_msg]

            # Also persist to Commons (best-effort — failure doesn't break tabs)
            try:
                result_post = client.post_message(
                    session_id=sid,
                    content=response_text,
                    role=role_name,
                    provider=getattr(chosen_model, "provider", None) or None,
                    model=getattr(chosen_model, "model", None) or None,
                    message_type=mt_map.get(role_name, "comment"),
                )
                # Backfill message_id if available
                if isinstance(result_post, dict) and result_post.get("message_id"):
                    local_msg["message_id"] = result_post["message_id"]
            except Exception:
                pass  # Tabs already populated from local cache above
            st.session_state.setdefault("epack_meta", {})[role_name] = epack_meta
            if epack_meta.get("diversity_flag"):
                st.session_state["diversity_warning"] = True
            msg_id = epack_meta.get("epack_block_id") or epack_meta.get("epack_head")
            if msg_id:
                st.session_state.setdefault("current_run_message_ids", set()).add(msg_id)
            # Persist citations returned by Commons for Evidence role
            if role_name == "Evidence" and epack_meta.get("citations"):
                st.session_state.setdefault("evidence_citations", {})
                run_idx = len(st.session_state["evidence_citations"])
                st.session_state["evidence_citations"][run_idx] = epack_meta["citations"]


        def _call(role_name: str, context: str, committed: Dict[str, str]):
            route = routes[role_name]
            return _call_with_governed_inference(
                client,
                route,
                system_prompts[role_name],
                context,
                sid,
                sticky_models,
                routing_state,
                committed_providers=committed,
            )

        # Primary (always first)
        _render_progress(0)
        with st.spinner("Primary deliberating…"):
            try:
                response_text, chosen_model, tried, epack_meta = _call(
                    "Primary",
                    convo_context,
                    committed={r: m.split("/")[0].lower() for r, m in active_models_this_turn.items()},
                )
                _ingest("Primary", response_text, chosen_model, tried, epack_meta)
            except RuntimeError as e:
                err_str = str(e)
                if "GOVERNANCE BLOCK" in err_str:
                    st.error(
                        "🚨 **Deliberation halted — governance constraint violated**\n\n"
                        f"{err_str}\n\n"
                        "The panel cannot produce a valid Primary decision under current provider availability."
                    )
                else:
                    st.error(f"Primary failed: {err_str}")
                return
        _render_progress(1)
        _render_role("Primary", role_responses["Primary"])
        convo_context += f"\n\nPrimary: {role_responses['Primary']}"

        committed_after_primary = {r: m.split("/")[0].lower() for r, m in active_models_this_turn.items()}

        # Challenger + Evidence (parallel if enabled)
        if fast_parallel:
            import concurrent.futures as _cf
            with st.spinner("Challenger + Evidence deliberating…"):
                with _cf.ThreadPoolExecutor(max_workers=2) as ex:
                    futs = {
                        ex.submit(_call, "Challenger", convo_context, committed_after_primary): "Challenger",
                        ex.submit(_call, "Evidence", convo_context, committed_after_primary): "Evidence",
                    }
                    results: Dict[str, Any] = {}
                    for fut in _cf.as_completed(futs):
                        rname = futs[fut]
                        try:
                            results[rname] = fut.result()
                        except RuntimeError as e:
                            err_str = str(e)
                            if "GOVERNANCE BLOCK" in err_str:
                                st.error(
                                    "🚨 **Deliberation halted — governance constraint violated**\n\n"
                                    f"{err_str}\n\n"
                                    f"The panel cannot produce a valid {rname} decision under current provider availability."
                                )
                            else:
                                st.error(f"{rname} failed: {err_str}")
                            return
            for idx, rname in enumerate(["Challenger", "Evidence"], start=1):
                response_text, chosen_model, tried, epack_meta = results[rname]
                _ingest(rname, response_text, chosen_model, tried, epack_meta)
                _render_progress(idx + 1)
                _render_role(rname, response_text)
                convo_context += f"\n\n{rname}: {response_text}"
        else:
            for idx, rname in enumerate(["Challenger", "Evidence"], start=1):
                _render_progress(idx)
                with st.spinner(f"{rname} deliberating…"):
                    try:
                        response_text, chosen_model, tried, epack_meta = _call(rname, convo_context, committed_after_primary)
                        _ingest(rname, response_text, chosen_model, tried, epack_meta)
                    except RuntimeError as e:
                        err_str = str(e)
                        if "GOVERNANCE BLOCK" in err_str:
                            st.error(
                                "🚨 **Deliberation halted — governance constraint violated**\n\n"
                                f"{err_str}\n\n"
                                f"The panel cannot produce a valid {rname} decision under current provider availability."
                            )
                        else:
                            st.error(f"{rname} failed: {err_str}")
                        return
                _render_role(rname, response_text)
                convo_context += f"\n\n{rname}: {response_text}"

        # Arbiter (last)
        _render_progress(3)
        committed_final = {r: m.split("/")[0].lower() for r, m in active_models_this_turn.items()}
        with st.spinner("Arbiter deliberating…"):
            try:
                response_text, chosen_model, tried, epack_meta = _call("Arbiter", convo_context, committed_final)
                _ingest("Arbiter", response_text, chosen_model, tried, epack_meta)
            except RuntimeError as e:
                err_str = str(e)
                if "GOVERNANCE BLOCK" in err_str:
                    st.error(
                        "🚨 **Deliberation halted — governance constraint violated**\n\n"
                        f"{err_str}\n\n"
                        "The panel cannot produce a valid Arbiter decision under current provider availability."
                    )
                else:
                    st.error(f"Arbiter failed: {err_str}")
                return
        _render_progress(4)
        _render_role("Arbiter", role_responses["Arbiter"])
        convo_context += f"\n\nArbiter: {role_responses['Arbiter']}"

    # ── Provider diversity check (before telemetry) ──────────────────────────
    diversity = _check_provider_diversity(active_models_this_turn, failover_history)
    st.session_state["provider_diversity"] = diversity
    _render_diversity_alert(diversity)

    # ── Disagreement telemetry ────────────────────────────────────────────────
    if len(role_responses) >= 2:
        telemetry = _compute_telemetry(role_responses)
        # If diversity is compromised, cap telemetry divergence score
        # (same-provider models will always show artificially low divergence)
        if not diversity["diversity_ok"]:
            telemetry["divergence_score"] = min(telemetry["divergence_score"], 30)
            telemetry["flags"].insert(0,
                "⚠ Divergence score capped — provider homogeneity detected; "
                "true inter-model disagreement cannot be measured"
            )
        st.session_state["deliberation_telemetry"] = telemetry
        _render_telemetry_bar(telemetry)

    # Store active models + failover history for governance banner + audit export
    st.session_state["active_models"] = active_models_this_turn
    st.session_state["failover_history"] = failover_history

    # Save role_responses so Evidence/Decision tabs can read them directly.
    # This is the guaranteed fallback: always available regardless of Commons
    # message storage status.
    st.session_state["role_responses"] = dict(role_responses)

    # Refresh from Commons, but ONLY overwrite local cache if Commons returns
    # actual messages. If it returns empty (storage not yet flushed, or
    # _append_message not deployed), keep the local cache from _ingest().
    try:
        msgs = normalize_messages(client.list_session_messages(session_id=sid))
        if msgs:
            st.session_state["messages"] = msgs
        # else: keep local cache built by _ingest() — don't overwrite with []
    except Exception:
        pass  # Keep local cache on any API error
    
    # ── Mark deliberation complete in session state ───────────────────────────
    st.session_state["deliberation_complete"] = True

    if diversity["diversity_ok"]:
        st.success(
            "✓ Deliberation complete — provider diversity confirmed. "
            "Scroll up to review the full panel output above.",
            icon="✅",
        )
    else:
        st.warning(
            "⚠ Deliberation complete with reduced provider diversity. "
            "Results are preliminary — review provider assignments. "
            "Scroll up to read the panel output.",
            icon="⚠️",
        )

    # Trigger a rerun so render_workspace re-executes with deliberation_complete=True.
    # This makes Evidence, Decision, and Audit tabs populate immediately —
    # no manual tab-click required. The rerun preserves session_state including
    # role_responses and messages built by _ingest().
    st.rerun()


def render_workspace(client: CommonsClient, ui_flags: Dict[str, Any]) -> None:
    
    # --- Commons Security Posture (server TE-CL; tamper-evident) ---
    sec = _fetch_server_security_status(client)
    if sec and sec.get("degraded"):
        st.error("**Security degraded (Commons)** — rate limiting or other hardening is disabled in production. This was recorded in the server TE-CL ledger.")
        with st.expander("View server TE-CL security timeline"):
            for ev in (sec.get("events") or [])[:50]:
                st.write({k: ev.get(k) for k in ("ts","event_type","details","event_hash","prev_event_hash","signature")})
    elif sec and (sec.get("warnings") or []):
        st.warning("**Security warning (Commons)** — review server TE-CL ledger for details.")

    # ─── Auto-load messages if session exists ────────────────────────────────
    # Always try to refresh if: no messages at all, OR messages are empty, OR
    # deliberation just completed. This ensures tabs populate after deliberation
    # AND after Render restarts that wipe session_state.
    sid = (st.session_state.get("session_id") or "").strip()
    _need_refresh = (
        sid and (
            "messages" not in st.session_state
            or not st.session_state.get("messages")
            or st.session_state.get("deliberation_complete")
        )
    )
    if _need_refresh:
        try:
            _fetched = normalize_messages(client.list_session_messages(session_id=sid))
            if _fetched:
                st.session_state["messages"] = _fetched
            # Clear the deliberation_complete flag so we don't re-fetch on every click
            st.session_state.pop("deliberation_complete", None)
        except Exception:
            pass  # Commons unreachable — tabs use role_responses fallback

    # ═══════════════════════════════════════════════════════════════════════
    # 4-TAB REGULATOR INTERFACE
    # ═══════════════════════════════════════════════════════════════════════
    
    tab_deliberation, tab_evidence, tab_decision, tab_audit = st.tabs([
        "💬 Deliberation",
        "🔍 Evidence",
        "📋 Decision",
        "📋 Audit Logs"
    ])
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB 1: DECISION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_decision:
        st.markdown("### Final Answer")
        
        sid = (st.session_state.get("session_id") or "").strip()
        msgs = st.session_state.get("messages", [])
        # Fallback: if messages empty but role_responses populated, synthesise msgs
        if not msgs:
            _rr = st.session_state.get("role_responses", {})
            if _rr:
                _mt = {"Primary": "proposal", "Challenger": "challenge",
                       "Evidence": "evidence", "Arbiter": "arbitration"}
                msgs = [{"role": r, "role_raw": r, "content": c,
                         "message_type": _mt.get(r, "comment"), "message_id": None}
                        for r, c in _rr.items() if c]
        
        # Extract Arbiter's final verdict (or Primary if no Arbiter)
        arbiter_msg = latest_by_role(msgs, "Arbiter", "Decision", "Final", "Judge", "Verdict")
        primary_msg = latest_by_role(msgs, "Primary", "Lead", "Main")
        final_answer = (arbiter_msg or primary_msg or {}).get("content", "")
        
        if not final_answer:
            st.info("Run a governed turn to generate a decision.")
        else:
            # Draft badge if human finalization required
            human_fin_req = st.session_state.get("human_finalization_required", True)
            if human_fin_req and not st.session_state.get("decision_finalized", False):
                st.markdown(
                    '<div style="display:inline-block;padding:3px 10px;background:#3a1a1a;'
                    'border:1.5px solid #e05c5c;color:#e05c5c;border-radius:4px;'
                    'font-size:0.75em;font-weight:700;margin-bottom:10px;">DRAFT — Human finalization required</div>',
                    unsafe_allow_html=True
                )
            
            # Enhanced final answer display — render header separately so markdown
            # in final_answer (bold, lists, headers) renders correctly via st.markdown
            st.markdown(
                '<div style="background:linear-gradient(135deg, #0a1929 0%, #0d1f33 100%);'
                'padding:20px 20px 4px 20px;border-radius:8px 8px 0 0;'
                'border-left:4px solid #5b9bd5;box-shadow:0 2px 8px rgba(0,0,0,0.3);">',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div style="font-size:0.88em;line-height:1.8;color:#e8f1ff;">{final_answer}</div>',
                unsafe_allow_html=True,
            )
            st.markdown('</div><div style="margin-bottom:24px;"></div>', unsafe_allow_html=True)
            
            # Decision summary (extract key findings)
            st.markdown("### Decision Summary")
            st.caption("Key findings from deliberation:")
            
            findings = []
            if primary_msg:
                findings.append(f"**Primary conclusion:** {primary_msg.get('content', '')[:120]}...")
            
            challenger_msgs = [m for m in msgs if m.get("role") == "Challenger"]
            if challenger_msgs:
                findings.append(f"**Challenge raised:** {challenger_msgs[-1].get('content', '')[:120]}...")
            
            evidence_msgs = select_by_role(msgs, "Evidence", "Sources", "Citations", "Grounding")
            if evidence_msgs:
                findings.append(f"**Evidence provided:** {evidence_msgs[-1].get('content', '')[:120]}...")
            
            for f in findings:
                st.markdown(f"• {f}")
            
            # Key uncertainties
            st.markdown("### Key Uncertainties")
            uncertainties = []
            
            # Parse Arbiter response for uncertainty markers
            if arbiter_msg:
                arb_text = arbiter_msg.get("content", "").lower()
                if "uncertain" in arb_text or "unclear" in arb_text:
                    uncertainties.append("Arbiter noted areas of uncertainty in final verdict")
                if "conflicting" in arb_text or "disagree" in arb_text:
                    uncertainties.append("Conflicting viewpoints identified in deliberation")
            
            if not uncertainties:
                uncertainties.append("No explicit uncertainties flagged by deliberation participants")
            
            for u in uncertainties:
                st.markdown(f"• {u}")
            
            # What would change the decision
            st.markdown("### What Would Change This Decision")
            st.markdown(
                "• Additional evidence from authoritative sources\n"
                "• Challenger identifying factual errors in Primary response\n"
                "• Evidence contradicting core claims\n"
                "• Arbiter finding governance violations"
            )
            
            # Right panel: Finalization controls
            st.markdown("---")
            col_fin, col_export = st.columns(2)
            
            with col_fin:
                if human_fin_req and not st.session_state.get("decision_finalized"):
                    if st.button("✓ Finalize Decision", type="primary", use_container_width=True):
                        st.session_state["decision_finalized"] = True
                        st.session_state["finalized_at"] = datetime.now(timezone.utc).isoformat()
                        st.session_state["finalized_by"] = "human-operator"
                        st.success("Decision finalized and locked.")
                        st.rerun()
                elif st.session_state.get("decision_finalized"):
                    st.success(f"✓ Finalized at {st.session_state.get('finalized_at', '')[:19]}")
                else:
                    st.info("Human finalization not required (governance mode)")
            
            with col_export:
                if st.button("📄 Export Decision Artifact", use_container_width=True):
                    decision_artifact = {
                        "decision_id": sid,
                        "final_answer": final_answer,
                        "findings": findings,
                        "uncertainties": uncertainties,
                        "finalized": st.session_state.get("decision_finalized", False),
                        "finalized_at": st.session_state.get("finalized_at"),
                        "governance_config": {
                            "mode": st.session_state.get("governance_mode"),
                            "audit_recording": st.session_state.get("audit_recording"),
                            "human_finalization_required": human_fin_req,
                        },
                        "active_models": st.session_state.get("active_models", {}),
                    }
                    st.download_button(
                        "Download JSON",
                        data=_json(decision_artifact),
                        file_name=f"decision_{sid[:8]}.json",
                        mime="application/json",
                        use_container_width=True
                    )
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB 2: EVIDENCE
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_evidence:
        # ═══════════════════════════════════════════════════════════════════
        # Brick 5 — Explainability Surfacing
        # ═══════════════════════════════════════════════════════════════════
        st.markdown("### Explainability (Brick 5)")
        st.caption("Assumptions registry · Evidence sufficiency · Trace graph (from Commons decision artifact)")

        sid = (st.session_state.get("session_id") or "").strip()
        if sid:
            try:
                trace = client.audit_export_trace(sid)
            except Exception as _e:
                trace = {"error": str(_e)}
        else:
            trace = {"error": "No active session"}

        if trace.get("error"):
            st.info("Trace not available yet (publish a checkpoint / decision first).")
        else:
            suff = trace.get("evidence_sufficiency") or {}
            cols = st.columns(4)
            cols[0].metric("Sufficiency", str(suff.get("label", "—")))
            cols[1].metric("Score", str(suff.get("score", "—")))
            cols[2].metric("Verified", f"{suff.get('citations_verified', 0)} / {suff.get('required_verified', 0)}")
            cols[3].metric("Total cites", str(suff.get("citations_total", 0)))

            with st.expander("Assumptions registry"):
                assumptions = trace.get("assumptions") or []
                if not assumptions:
                    st.write("No explicit assumptions captured.")
                else:
                    for a in assumptions[:50]:
                        st.markdown(f"- {a}")

            with st.expander("Citations"):
                cites = trace.get("citations") or []
                if not cites:
                    st.write("No citations captured in decision artifact.")
                else:
                    rows = []
                    for c in cites[:50]:
                        if not isinstance(c, dict):
                            continue
                        rows.append({
                            "title": c.get("title"),
                            "year": c.get("year"),
                            "source_type": c.get("source_type"),
                            "evidence_strength": c.get("evidence_strength"),
                            "verification_status": c.get("verification_status"),
                            "identifier": c.get("identifier"),
                        })
                    st.dataframe(rows, use_container_width=True)

            with st.expander("Evidence trace graph (nodes/edges)"):
                tr = trace.get("trace") or {}
                st.write({
                    "decision_hash": tr.get("decision_hash"),
                    "prompt_hash": tr.get("prompt_hash"),
                    "node_count": tr.get("node_count"),
                    "edge_count": tr.get("edge_count"),
                })
                st.dataframe(tr.get("nodes") or [], use_container_width=True)
                st.dataframe(tr.get("edges") or [], use_container_width=True)

        st.markdown("---")
        st.markdown("### Evidence Items")
        st.caption("All evidence contributions from deliberation. Items without source identifiers are labeled UNVERIFIED MODEL RECALL.")
        
        msgs = st.session_state.get("messages", [])
        # Fallback: synthesise from role_responses if messages empty
        if not msgs:
            _rr = st.session_state.get("role_responses", {})
            if _rr:
                _mt = {"Primary": "proposal", "Challenger": "challenge",
                       "Evidence": "evidence", "Arbiter": "arbitration"}
                msgs = [{"role": r, "role_raw": r, "content": c,
                         "message_type": _mt.get(r, "comment"), "message_id": None}
                        for r, c in _rr.items() if c]
        evidence_msgs = select_by_role(msgs, "Evidence", "Sources", "Citations", "Grounding")
        
        if not evidence_msgs:
            st.info("No evidence items yet. Run a governed turn to generate evidence.")
        else:
            import re as _re
            import urllib.parse as _up

            # Gather Commons-resolved citations (from inference response)
            all_resolved = []
            for run_cites in st.session_state.get("evidence_citations", {}).values():
                all_resolved.extend(run_cites)

            def _extract_links(text: str):
                """Return (urls, dois) found in text."""
                _urls = _re.findall(r'https?://[^\s<>"'']+', text)
                _dois = _re.findall(r'10\.\d{4,}/[^\s<>"'']+', text)
                return _urls, _dois

            def _bracket_citations(text: str):
                """Parse [Author, Year] style citations as fallback, return list of search links."""
                hits = _re.findall(r'\[([A-Z][^\[\]]{2,60}?\d{4}[^\[\]]{0,20})\]', text)
                links = []
                for h in hits[:8]:
                    query = _up.quote_plus(h.strip())
                    links.append((h.strip(), f"https://scholar.google.com/scholar?q={query}"))
                return links

            def _render_citation_row(title: str, url: str, meta: str = "") -> str:
                esc_title = title.replace("<", "&lt;").replace(">", "&gt;")
                meta_html = f' <span style="color:#555;font-size:0.9em;"> — {meta}</span>' if meta else ""
                if url:
                    return (
                        f'<div style="margin-top:5px;">'
                        f'🔗 <a href="{url}" target="_blank" ' 
                        f'style="color:#5b9bd5;text-decoration:none;">{esc_title}</a>{meta_html}'
                        f'</div>'
                    )
                return f'<div style="margin-top:5px;">📄 {esc_title}{meta_html}</div>'

            for i, ev_msg in enumerate(evidence_msgs):
                ev_content = ev_msg.get("content", "")
                provider   = ev_msg.get("provider", "unknown")
                model_name = ev_msg.get("model", "")

                urls, dois = _extract_links(ev_content)
                has_links  = bool(urls or dois)
                bracket_cites = _bracket_citations(ev_content)
                border_color  = "#5bc45b" if (has_links or all_resolved or bracket_cites) else "#e0a75c"

                # ── Build citation HTML block ──────────────────────────────
                cite_html = ""
                if all_resolved:
                    cite_html += '<div style="margin-top:10px;font-size:0.8em;font-weight:600;color:#5b9bd5;">📎 Resolved Citations</div>'
                    for c in all_resolved[:12]:
                        t     = c.get("title") or c.get("identifier") or "—"
                        u     = c.get("url") or ""
                        parts = [p for p in [c.get("kind","").upper(), c.get("year",""), c.get("venue","")] if p]
                        cite_html += _render_citation_row(t, u, " · ".join(parts))
                elif has_links:
                    cite_html += '<div style="margin-top:10px;font-size:0.8em;font-weight:600;color:#5b9bd5;">🔗 Links in Response</div>'
                    for u in urls[:6]:
                        cite_html += _render_citation_row(u, u)
                    for d in dois[:4]:
                        doi_url = f"https://doi.org/{d}"
                        cite_html += _render_citation_row(f"DOI: {d}", doi_url)
                elif bracket_cites:
                    cite_html += '<div style="margin-top:10px;font-size:0.8em;font-weight:600;color:#8899aa;">🔍 Citations (Google Scholar)</div>'
                    cite_html += '<div style="font-size:0.72em;color:#555;margin-bottom:4px;">Model cited without DOI — search links generated as fallback</div>'
                    for label, link in bracket_cites:
                        cite_html += _render_citation_row(label, link)
                else:
                    cite_html = (
                        '<div style="color:#e0a75c;font-size:0.75em;font-weight:600;margin-top:8px;">' 
                        '⚠ UNVERIFIED MODEL RECALL — No DOI, URL, or citable bracket reference found</div>'
                    )

                # ── Format evidence text (convert markdown-ish to readable HTML) ──
                # Wrap CLAIM/EVIDENCE/SOURCE/CONFIDENCE/CONFLICTS labels as bold
                formatted = _re.sub(r'(?m)^(CLAIM|EVIDENCE|SOURCE|CONFIDENCE|CONFLICTS):', r'<br><strong>\1:</strong>', ev_content)
                formatted = formatted.replace("\n", "<br>")

                # ── Single HTML card (everything in one st.markdown call) ───────
                card_html = (
                    f'<div style="border-left:3px solid {border_color};padding:12px 16px;' 
                    f'background:#0d0d0d;border-radius:0 6px 6px 0;margin-bottom:14px;">' 
                    f'<div style="font-size:0.8em;font-weight:700;color:#888;margin-bottom:8px;">' 
                    f'EVIDENCE ITEM {i+1} &nbsp;·&nbsp; ' 
                    f'<span style="color:#555;">{provider}/{model_name}</span></div>' 
                    f'<div style="font-size:0.88em;line-height:1.7;color:#ccc;">{formatted}</div>'
                    f'<div style="border-top:1px solid #1a1a1a;margin-top:10px;padding-top:8px;font-size:0.8em;">' 
                    f'{cite_html}</div>'
                    f'</div>'
                )
                st.markdown(card_html, unsafe_allow_html=True)
        
        st.markdown("---")
        col_rerun, col_freeze = st.columns(2)
        with col_rerun:
            if st.button("🔄 Re-run Evidence Retrieval", use_container_width=True, disabled=True):
                st.info("Evidence re-retrieval will be available in future version")
        with col_freeze:
            frozen = st.session_state.get("evidence_frozen", False)
            if st.button("🔒 Freeze Evidence Set" if not frozen else "✓ Evidence Frozen", 
                        use_container_width=True):
                st.session_state["evidence_frozen"] = True
                st.success("Evidence set frozen. No new evidence can be added to this session.")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB 3: DELIBERATION
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_deliberation:
        st.markdown("### Ask a Question")
        prompt = st.text_area("Your question", placeholder="What should the AI deliberation council decide?", height=200, key="_prompt_in", help="Enter your question or paste long case details")

        col_send, col_mode = st.columns([2, 1])
        with col_send:
            send = st.button("▶  Run governed turn", type="primary", use_container_width=True)
        with col_mode:
            quick_mode = st.selectbox("Mode", ["Full deliberation (4 roles)", "Primary only", "Challenge only"], key="_mode_sel", label_visibility="collapsed")

        if send:
            sid = (st.session_state.get("session_id") or "").strip()
            if not sid:
                st.error("Create a session first (Session tab above).")
            elif not prompt.strip():
                st.warning("Enter a question.")
            else:
                if quick_mode == "Primary only":
                    try:
                        client.post_message(session_id=sid, content=prompt.strip(), role="Contributor", provider="human", message_type="comment")
                        _load_messages(client)
                    except CommonsError as e:
                        st.error(str(e))
                elif quick_mode == "Challenge only":
                    try:
                        client.post_message(session_id=sid, content=prompt.strip(), role="Challenger", provider="human", message_type="challenge")
                        _load_messages(client)
                    except CommonsError as e:
                        st.error(str(e))
                else:
                    _run_deliberation(client, sid, prompt.strip(), ui_flags)
        
        # Conversation display
        st.markdown("---")
        st.markdown("### Conversation")
        
        all_msgs = st.session_state.get("messages", [])
        if not all_msgs:
            _rr = st.session_state.get("role_responses", {})
            if _rr:
                _mt = {"Primary": "proposal", "Challenger": "challenge",
                       "Evidence": "evidence", "Arbiter": "arbitration"}
                all_msgs = [{"role": r, "role_raw": r, "content": c,
                             "message_type": _mt.get(r, "comment"), "message_id": None}
                            for r, c in _rr.items() if c]
        run_start = st.session_state.get("current_run_started_at")
        showing_filtered = False

        if all_msgs and run_start:
            # Filter to messages from current deliberation run onwards
            msgs = [m for m in all_msgs if _ts_ge(m.get("created_at") or m.get("ts") or m.get("createdAt") or 0, run_start)]
            if len(msgs) < len(all_msgs):
                showing_filtered = True
        else:
            msgs = all_msgs

        if not msgs:
            st.caption("No messages loaded yet.")
        else:
            if showing_filtered:
                older_count = len(all_msgs) - len(msgs)
                st.markdown(
                    f'<div style="font-size:0.75em;color:#555;padding:4px 0;margin-bottom:4px;">'                    f'Showing current deliberation only — '                    f'<span style="color:#5b9bd5;cursor:pointer;">'                    f'{older_count} message(s) from previous run(s) hidden</span></div>',
                    unsafe_allow_html=True,
                )
            _role_styles = {
                "Primary":     ("#0d1f33", "#5b9bd5", "🔵"),
                "Challenger":  ("#2a0d0d", "#e05c5c", "🔴"),
                "Evidence":    ("#0d2a0d", "#5bc45b", "🟢"),
                "Arbiter":     ("#1a0d2a", "#9b6be0", "🟣"),
                "Contributor": ("#111111", "#888888", "👤"),
            }
            for i, m in enumerate(msgs):
                role = m.get("role") or "Contributor"
                mtype = m.get("message_type") or m.get("type") or "comment"
                provider = m.get("provider") or ""
                ts = m.get("created_at") or m.get("ts") or m.get("timestamp") or ""
                ts_short = ts[:19].replace("T", " ") if ts else ""
                body = (m.get("content") or "").replace("<", "<").replace(">", ">")
                bg, fg, icon = _role_styles.get(role, ("#111", "#aaa", "⚪"))
                p_tag = f' <span style="color:#444;font-size:0.72em;">via {provider}</span>' if provider and provider != "human" else ""
                t_tag = f' <span style="color:#444;font-size:0.72em;">{ts_short}</span>' if ts_short else ""
                st.markdown(
                    f'''<div style="border-left:3px solid {fg};padding:5px 12px 2px 12px;'''
                    f'''background:{bg};border-radius:0 6px 0 0;margin-top:10px;">'''
                    f'''<span style="color:{fg};font-weight:700;font-size:0.85em;">{icon} {role}</span>'''
                    f'''<span style="color:#555;font-size:0.75em;margin-left:6px;">{mtype}</span>{p_tag}{t_tag}</div>''',
                    unsafe_allow_html=True,
                )
                # Show summary (first 250 chars) with expandable full text
                content = m.get("content") or ""
                summary_body = (content[:250] + "...") if len(content) > 250 else content
                summary_body = summary_body.replace("<", "<").replace(">", ">")
                
                st.markdown(
                    f'''<div style="background:#0d0d0d;border-left:3px solid {fg};padding:10px 14px;'''
                    f'''border-radius:0 0 6px 0;margin-bottom:2px;font-size:0.9em;line-height:1.6;'''
                    f'''white-space:pre-wrap;">{summary_body}</div>''',
                    unsafe_allow_html=True,
                )
                
                # Show full response in expander if truncated
                if len(content) > 250:
                    with st.expander("📄 Show full response"):
                        st.markdown(content)
                
                if ui_flags.get("show_raw"):
                    with st.expander("Raw", expanded=False):
                        st.json(m)
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TAB 4: AUDIT & EXPORT
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    with tab_audit:
        # ═══════════════════════════════════════════════════════════════════════
        # REGULATOR-GRADE GOVERNANCE BANNER
        # ═══════════════════════════════════════════════════════════════════════
        st.markdown(
            '<div style="background:#0a0e14;border:1px solid #1a2332;padding:10px 16px;'
            'border-radius:6px;margin-bottom:16px;">',
            unsafe_allow_html=True
        )
    
        # Line 1: Product + environment + session identity
        col_brand, col_env, col_session = st.columns([1.8, 1.0, 2.2])
        with col_brand:
            st.markdown(
                '<span style="font-weight:700;font-size:1.05em;color:#5b9bd5;">ImaginAIrium</span> '
                '<span style="color:#666;font-size:0.85em;">— Governed AI Workspace</span>',
                unsafe_allow_html=True
            )
        with col_env:
            env = st.session_state.get("environment", "TEST")
            env_color = {"TEST": "#e0a75c", "PILOT": "#5bc45b", "PROD": "#e05c5c"}.get(env, "#888")
            st.markdown(
                f'<span style="display:inline-block;padding:2px 10px;border-radius:4px;'
                f'background:rgba(0,0,0,0.3);border:1.5px solid {env_color};color:{env_color};'
                f'font-weight:600;font-size:0.75em;">{env}</span>',
                unsafe_allow_html=True
            )
        with col_session:
            sid = (st.session_state.get("session_id") or "—").strip()
            wsid = (st.session_state.get("workspace_id") or "—").strip()
            st.markdown(
                f'<span style="color:#555;font-size:0.75em;">Session: <code style="color:#888;font-size:0.95em;">{sid[:16]}...</code> '
                f'· WS: <code style="color:#888;font-size:0.95em;">{wsid[:16]}...</code></span>',
                unsafe_allow_html=True
            )
    
        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    
        # Line 2: Governance configuration
        g_mode = st.session_state.get("governance_mode", "Balanced")
        audit_on = st.session_state.get("audit_recording", True)
        human_fin = st.session_state.get("human_finalization_required", True)
        determ = st.session_state.get("deterministic_mode", False)
        determ_seed = st.session_state.get("deterministic_seed", "—")
    
        g_labels = [
            f'<b>Mode:</b> {g_mode}',
            f'<b>Audit:</b> {"ON" if audit_on else "OFF"}',
            f'<b>Human finalize:</b> {"REQUIRED" if human_fin else "OPTIONAL"}',
            f'<b>Determinism:</b> {"ON" if determ else "OFF"}' + (f' (seed:{determ_seed})' if determ else ''),
            '<b>Policy:</b> TEK-v1.0',
        ]
        st.markdown(
            f'<div style="font-size:0.78em;color:#888;line-height:1.7;">{" · ".join(g_labels)}</div>',
            unsafe_allow_html=True
        )

        # ── Brick 5: deterministic replay verification (server-side) ─────────
        with st.expander("Deterministic Replay Verification (Brick 4/5)"):
            sid = (st.session_state.get("session_id") or "").strip()
            if not sid:
                st.info("No active session.")
            else:
                st.caption(f"Session ID: `{sid}`")

                col_a, col_b = st.columns([1, 1])
                with col_a:
                    verify_clicked = st.button("🔁 Verify replay integrity", key="bw_replay_verify")
                with col_b:
                    selftest_clicked = st.button("🧪 Run audit pipeline self-test", key="bw_audit_selftest")

                def _publish_then_verify() -> None:
                    # 1) Publish checkpoint (this is what writes EPACK blocks in Commons)
                    try:
                        pub = client.checkpoint_publish(sid, note="ui_verify_replay")
                        st.session_state["_last_checkpoint_publish"] = pub
                    except Exception as e:
                        st.session_state["_last_checkpoint_publish"] = {"ok": False, "error": str(e)}

                    # 2) Poll chain export until blocks appear (avoids race → 0 blocks)
                    chain = None
                    for _ in range(10):
                        try:
                            chain = client.audit_export_chain(sid)
                            if int(chain.get("block_count") or 0) > 0:
                                break
                        except Exception as e:
                            chain = {"ok": False, "error": str(e)}
                        time.sleep(0.25)
                    st.session_state["_last_chain_export"] = chain

                    # 3) Replay verify (server-side recompute)
                    try:
                        rep = client.audit_replay_verify(sid)
                        st.session_state["_last_replay_verify"] = rep
                    except Exception as e:
                        st.session_state["_last_replay_verify"] = {"ok": False, "error": str(e)}

                if verify_clicked:
                    _publish_then_verify()

                if selftest_clicked:
                    # Self-test runs the same pipeline but also shows the chain and replay outputs explicitly.
                    _publish_then_verify()

                pub = st.session_state.get("_last_checkpoint_publish")
                if pub:
                    if pub.get("ok"):
                        st.success("Checkpoint published (EPACK blocks written).")
                    else:
                        st.warning("Checkpoint publish failed (token may be missing checkpoint:publish scope).")
                        if pub.get("error"):
                            st.write(pub.get("error"))

                chain = st.session_state.get("_last_chain_export")
                if chain:
                    bc = int(chain.get("block_count") or 0) if isinstance(chain, dict) else 0
                    src = (chain.get("source") if isinstance(chain, dict) else None) or "unknown"
                    if bc > 0:
                        st.success(f"Chain export: {bc} block(s) (source: {src}).")
                        blocks = chain.get("blocks") if isinstance(chain, dict) else None
                        if isinstance(blocks, list) and blocks:
                            last = blocks[-1] if isinstance(blocks[-1], dict) else {}
                            st.caption(f"Latest block hash: `{(last.get('block_hash') or '')[:24]}...`")
                    else:
                        st.error(f"Chain export returned 0 blocks (source: {src}).")
                        if isinstance(chain, dict) and chain.get("error"):
                            st.write(chain.get("error"))

                rep = st.session_state.get("_last_replay_verify")
                if rep:
                    if rep.get("ok"):
                        st.success(f"Replay verification PASS — blocks verified: {rep.get('total_blocks')}")
                    else:
                        # This is the exact symptom you keep hitting
                        st.error(f"Replay verification FAILED ({rep.get('total_blocks', 0)} blocks)")
                    if rep.get("error"):
                        st.write(rep.get("error"))
                    if isinstance(rep.get("results"), list):
                        st.dataframe(rep.get("results"), use_container_width=True)

        st.markdown('<div style="height:8px;"></div>', unsafe_allow_html=True)
    
        # Line 3: Active Model Stack
        active_models = st.session_state.get("active_models", {})
        rotation_mode = st.session_state.get("rotation_mode", "round_robin")
    
        if active_models:
            model_pills = []
            for role in ["Primary", "Challenger", "Evidence", "Arbiter"]:
                if role in active_models:
                    model_pills.append(f'<b>{role}:</b> <code style="color:#5b9bd5;font-size:0.85em;">{active_models[role]}</code>')
        
            st.markdown(
                f'<div style="font-size:0.76em;color:#888;line-height:1.7;">'
                f'<b style="color:#aaa;">Active Stack:</b> {" · ".join(model_pills)} '
                f'<span style="color:#666;">({rotation_mode})</span></div>',
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f'<div style="font-size:0.76em;color:#666;">Active Stack: Not yet run · '
                f'Rotation: {rotation_mode}</div>',
                unsafe_allow_html=True
            )
    
        st.markdown('</div>', unsafe_allow_html=True)

        st.markdown("### Audit & Export")
        st.caption("Export verifiable artifacts for independent review. EPACK exports can be verified in the auditor dashboard.")
        
        sid = (st.session_state.get("session_id") or "").strip()
        
        # Export buttons
        col1, col2, col3 = st.columns(3)
        
        with col1:
            if st.button("📦 Export Full Audit Bundle", use_container_width=True, disabled=not bool(sid)):
                try:
                    # Try the full auditor bundle ZIP first (preferred)
                    zip_bytes = client.get_auditor_bundle(sid)
                    st.download_button(
                        "⬇ Download Auditor Bundle (ZIP)",
                        data=zip_bytes,
                        file_name=f"audit_bundle_{sid[:8]}.zip",
                        mime="application/zip",
                        use_container_width=True
                    )
                except Exception:
                    # Fall back to JSON bundle assembled from parts
                    try:
                        chain = client.audit_export_chain(sid)
                        try:
                            keys = client.audit_export_keys()
                        except Exception:
                            keys = {}
                        bundle = {
                            "session_id": sid,
                            "workspace_id": st.session_state.get("workspace_id"),
                            "exported_at": datetime.now(timezone.utc).isoformat(),
                            "governance_config": {
                                "mode": st.session_state.get("governance_mode"),
                                "audit_recording": st.session_state.get("audit_recording"),
                                "human_finalization_required": st.session_state.get("human_finalization_required"),
                                "policy_version": "TEK-v1.0",
                            },
                            "active_models": st.session_state.get("active_models", {}),
                            "rotation_mode": st.session_state.get("rotation_mode"),
                            "failover_history": st.session_state.get("failover_history", {}),
                                "epack_meta":      st.session_state.get("epack_meta", {}),
                            "epack_chain": chain,
                            "verification_keys": keys,
                        }
                        st.download_button(
                            "⬇ Download Audit Bundle (JSON)",
                            data=_json(bundle),
                            file_name=f"audit_bundle_{sid[:8]}.json",
                            mime="application/json",
                            use_container_width=True
                        )
                    except Exception as e:
                        st.error(f"Export failed: {e}")
        
        with col2:
            if st.button("📋 Export Decision Only", use_container_width=True, disabled=not bool(sid)):
                msgs = st.session_state.get("messages", [])
                if not msgs:
                    _rr = st.session_state.get("role_responses", {})
                    if _rr:
                        _mt = {"Primary": "proposal", "Challenger": "challenge",
                               "Evidence": "evidence", "Arbiter": "arbitration"}
                        msgs = [{"role": r, "role_raw": r, "content": c,
                                 "message_type": _mt.get(r, "comment"), "message_id": None}
                                for r, c in _rr.items() if c]
                arbiter_msg = next((m for m in reversed(msgs) if m.get("role") == "Arbiter"), None)
                primary_msg = next((m for m in reversed(msgs) if m.get("role") == "Primary"), None)
                
                decision = {
                    "session_id": sid,
                    "final_answer": (arbiter_msg or primary_msg or {}).get("content", ""),
                    "finalized": st.session_state.get("decision_finalized", False),
                    "finalized_at": st.session_state.get("finalized_at"),
                    "exported_at": datetime.now(timezone.utc).isoformat(),
                }
                
                st.download_button(
                    "Download Decision JSON",
                    data=_json(decision),
                    file_name=f"decision_{sid[:8]}.json",
                    mime="application/json",
                    use_container_width=True
                )
        
        with col3:
            if st.button("📊 Export TE-CL Events", use_container_width=True, disabled=not bool(sid)):
                try:
                    # Get chain to find epack_head, then fetch TE-CL events
                    chain = client.audit_export_chain(sid)
                    epack_id = chain.get("epack_head") or chain.get("head") or sid
                    try:
                        tecl_data = client.get_tecl_events(epack_id)
                    except Exception:
                        # Fall back to just the chain export as TE-CL record
                        tecl_data = chain
                    st.download_button(
                        "⬇ Download TE-CL JSON",
                        data=_json(tecl_data),
                        file_name=f"tecl_{sid[:8]}.json",
                        mime="application/json",
                        use_container_width=True
                    )
                except Exception as e:
                    st.error(f"Export failed: {e}")
        
        # Policy violation checks
        st.markdown("### Compliance Checks")
        
        msgs = st.session_state.get("messages", [])
        if not msgs:
            _rr = st.session_state.get("role_responses", {})
            if _rr:
                _mt = {"Primary": "proposal", "Challenger": "challenge",
                       "Evidence": "evidence", "Arbiter": "arbitration"}
                msgs = [{"role": r, "role_raw": r, "content": c,
                         "message_type": _mt.get(r, "comment"), "message_id": None}
                        for r, c in _rr.items() if c]
        evidence_msgs = [m for m in msgs if m.get("role") == "Evidence"]
        
        import re
        checks = []
        
        # Check 1: Unverified evidence
        unverified_count = 0
        for ev in evidence_msgs:
            content = ev.get("content", "")
            urls = re.findall(r'https?://[^\s]+', content)
            dois = re.findall(r'10\.\d{4,}/[^\s]+', content)
            if not (urls or dois):
                unverified_count += 1
        
        if unverified_count > 0:
            checks.append(("⚠", f"Unverified evidence: {unverified_count} items lack source identifiers", "warning"))
        else:
            checks.append(("✓", "All evidence items have source identifiers", "ok"))
        
        # Check 2: Human finalization
        if st.session_state.get("human_finalization_required") and not st.session_state.get("decision_finalized"):
            checks.append(("⚠", "Human finalization required but not completed", "warning"))
        else:
            checks.append(("✓", "Finalization requirements met", "ok"))
        
        # Check 3: Model rotation transparency
        active_models = st.session_state.get("active_models", {})
        if active_models:
            checks.append(("✓", f"Model stack documented: {len(active_models)} roles", "ok"))
        else:
            checks.append(("ℹ", "No model stack recorded (no deliberation run yet)", "info"))
        
        # Check 4: Failover transparency
        failover_hist = st.session_state.get("failover_history", {})
        failover_count = sum(1 for attempts in failover_hist.values() if len(attempts) > 1)
        if failover_count > 0:
            checks.append(("ℹ", f"Failover occurred in {failover_count} roles (logged)", "info"))
        else:
            checks.append(("✓", "No failovers (all primary selections succeeded)", "ok"))
        
        for icon, msg, level in checks:
            color = {"ok": "#5bc45b", "warning": "#e0a75c", "info": "#5b9bd5"}.get(level, "#888")
            st.markdown(
                f'<div style="padding:6px 10px;margin:4px 0;border-left:3px solid {color};'
                f'background:#0d0d0d;border-radius:0 4px 4px 0;">'
                f'<span style="color:{color};font-weight:700;margin-right:8px;">{icon}</span>'
                f'{msg}</div>',
                unsafe_allow_html=True
            )
        
        # Audit bundle preview
        st.markdown("### Audit Bundle Preview")
        if sid:
            with st.expander("View audit bundle structure", expanded=False):
                try:
                    chain = client.audit_export_chain(sid)
                    blocks = chain.get("blocks") or []
                    preview = {
                        "session_id": sid,
                        "governance_config": {
                            "mode": st.session_state.get("governance_mode"),
                            "audit_recording": st.session_state.get("audit_recording"),
                        },
                        "active_models": st.session_state.get("active_models", {}),
                        "failover_history": st.session_state.get("failover_history", {}),
                        "epack_chain_preview": {
                            "block_count": len(blocks),
                            "chain_head": chain.get("epack_head") or chain.get("head") or "N/A",
                            "latest_hash": blocks[-1].get("block_hash", "")[:20] + "..." if blocks else "N/A",
                        },
                    }
                    st.json(preview)
                except Exception as e:
                    st.caption(f"Preview unavailable: {e}")
        else:
            st.info("Create a session and run a deliberation to generate audit bundle.")

def main() -> None:
    st.set_page_config(page_title="ImaginAIrium — Governed AI Workspace", layout="wide")
    
    # ─── URL Query Parameter Persistence ────────────────────────────────────
    # Load session_id and workspace_id from URL on page load
    query_params = st.query_params
    
    # Initialize from URL if not already in session_state
    if "session_id" not in st.session_state and "session_id" in query_params:
        st.session_state["session_id"] = query_params["session_id"]
    
    if "workspace_id" not in st.session_state and "workspace_id" in query_params:
        st.session_state["workspace_id"] = query_params["workspace_id"]
    
    # Update URL when session_id or workspace_id changes
    current_sid = st.session_state.get("session_id", "")
    current_wid = st.session_state.get("workspace_id", "")
    
    if current_sid or current_wid:
        new_params = {}
        if current_sid:
            new_params["session_id"] = current_sid
        if current_wid:
            new_params["workspace_id"] = current_wid
        st.query_params.update(new_params)
    _ensure_state_defaults()

  
    ui_flags = render_sidebar()
    render_logo_nameplate()
    render_context_bar()

    client = _get_client()

    render_session_controls(client)
    render_workspace(client, ui_flags)

if __name__ == "__main__":
    main()



