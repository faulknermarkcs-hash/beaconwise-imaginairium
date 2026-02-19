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
            _gauge("Primary↔Challenger Divergence", div, div_color, "%") +
            _gauge("Arbiter Consensus", cons, cons_color, "%"),
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            _gauge("Reasoning Entropy", ent_pct, "#5b9bd5", "%") +
            f'<div style="font-size:0.78em;color:#aaa;margin-top:4px;">'
            f'Evidence: <span style="color:#5bc45b;">{ev_tags["HIGH"]}×HIGH</span> · '
            f'<span style="color:#f0a500;">{ev_tags["MOD"]}×MOD</span> · '
            f'<span style="color:#e05c5c;">{ev_tags["LOW"]}×LOW</span></div>',
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown(
            f'<div style="font-size:0.78em;color:#aaa;margin-bottom:6px;">Arbiter Confidence</div>'            f'<div style="font-size:1.6em;font-weight:800;color:{conf_color};margin-bottom:4px;">{conf_label}</div>'            f'<div style="font-size:0.75em;color:#555;">'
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

# ── Model registry (update as providers change) ──────────────────────────────
_MODEL_REGISTRY: Dict[str, List[ModelSpec]] = {
    "openai": [
        ModelSpec("openai", "gpt-4o-mini", "2024-07-18", cost_tier=2, latency_tier=2, reliability=4),
        ModelSpec("openai", "gpt-4o", "2024-08-06", cost_tier=4, latency_tier=3, reliability=4),
    ],
    "groq": [
        ModelSpec("groq", "llama-3.3-70b-versatile", "", cost_tier=1, latency_tier=1, reliability=3),
        ModelSpec("groq", "mixtral-8x7b-32768", "", cost_tier=1, latency_tier=1, reliability=3),
    ],
    "deepseek": [
        ModelSpec("deepseek", "deepseek-chat", "", cost_tier=1, latency_tier=2, reliability=3),
    ],
    "anthropic": [
        ModelSpec("anthropic", "claude-sonnet-4-20250514", "", cost_tier=3, latency_tier=2, reliability=5),
    ],
}

def _build_default_routes(providers_active: List[str]) -> Dict[str, RoleRoute]:
    """Build default role routes from active providers.

    Each role is assigned a DEDICATED provider by cycling across the active
    provider list. With 4 providers: Primary=groq, Challenger=openai,
    Evidence=anthropic, Arbiter=deepseek. With 2 providers they alternate.
    Remaining providers are appended as fallback candidates (INF-01 logs
    any fallback via WARNING rather than failing silently).
    """
    roles = ["Primary", "Challenger", "Evidence", "Arbiter"]

    all_specs = []
    for p in providers_active:
        all_specs.extend(_MODEL_REGISTRY.get(p, []))

    if not all_specs:
        fallback_spec = ModelSpec("groq", "llama-3.3-70b-versatile", "", 1, 1, 3)
        return {role: RoleRoute(role, [fallback_spec], strategy="pinned", pinned=fallback_spec)
                for role in roles}

    routes = {}
    for i, role in enumerate(roles):
        primary_provider = providers_active[i % len(providers_active)]
        primary_specs = _MODEL_REGISTRY.get(primary_provider, [])
        if not primary_specs:
            primary_specs = all_specs[:1]
        other_specs = [s for s in all_specs if s.provider != primary_provider]
        candidates = primary_specs + other_specs
        routes[role] = RoleRoute(role, candidates, strategy="pinned", pinned=primary_specs[0])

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

def _call_with_governed_inference(
    client: "CommonsClient",
    role_route: "RoleRoute",
    system: str,
    user_msg: str,
    session_id: str,
    sticky: bool,
    state: Dict[str, Any],
) -> Tuple[str, "ModelSpec", List[str]]:
    """
    INF-01: Governed inference path.

    Selects a provider/model via the routing strategy (UI concern),
    then delegates the actual API call to Commons via client.infer().
    The UI never touches provider API keys — Commons holds them.

    Returns: (response_text, successful_model, tried_models_list)
    Raises: RuntimeError if all candidates fail
    """
    # Select first candidate via routing strategy (UI-side — no keys involved)
    first = _select_model_for_role(role_route, session_id, sticky, state)
    ordered = [first] + [m for m in role_route.candidates if m != first]

    tried = []
    last_error = None

    for spec in ordered:
        try:
            result = client.infer(
                session_id=session_id,
                role=role_route.role,
                prompt=user_msg,
                system=system,
                provider=spec.provider,
                model=spec.model,
            )
            tried.append(f"{spec.display_name()}:ok")
            return result["response"], spec, tried
        except Exception as e:
            tried.append(f"{spec.display_name()}:fail")
            last_error = str(e)
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "INF-01 provider fallback: role=%s provider=%s model=%s error=%s",
                role_route.role, spec.provider, spec.model, str(e)[:200]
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

def render_context_bar() -> None:
    """Always-visible status bar with copy buttons for session/workspace IDs."""
    session_id = st.session_state.get("session_id") or ""
    workspace_id = st.session_state.get("workspace_id") or ""
    mode = st.session_state.get("governance_mode", "Balanced")
    providers = st.session_state.get("providers", ["openai", "groq", "deepseek"])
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
            st.session_state["base_url"]     = st.session_state.get("_staged_url", _url_val).strip() or _DEFAULT_COMMONS_URL
            st.session_state["token"]        = st.session_state.get("_staged_tok", _tok_val).strip()
            st.session_state["workspace_id"] = st.session_state.get("_staged_ws",  _ws_val).strip()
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
            default=st.session_state.get("providers", ["groq","deepseek","openai","anthropic"]),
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
                msgs = client.list_session_messages(session_id=current_sid)
                st.session_state["messages"] = (
                    (msgs.get("messages") or msgs.get("items") or msgs) 
                    if isinstance(msgs, dict) else msgs
                )
                st.success("✓ Messages reloaded")
                st.rerun()  # Reload page to populate all tabs
            except Exception as e:
                st.error(f"Reload failed: {e}")

def _run_deliberation(client: CommonsClient, sid: str, question: str, ui_flags: dict) -> None:
    """Run full multi-AI governed deliberation via Commons inference endpoint.

    INF-01: All model calls are routed through client.infer() → Commons
    POST /sessions/{id}/inference. The UI holds no provider API keys.
    """
    import os as _os

    providers_active = st.session_state.get("providers", ["openai","groq","deepseek","anthropic"])

    # Build routing configuration from active providers
    routes = _build_default_routes(providers_active)
    
    # Routing mode + sticky setting from sidebar
    rotation_mode = st.session_state.get("rotation_mode", "round_robin")
    sticky_models = st.session_state.get("sticky_models_enabled", True)
    
    # Update route strategies based on user selection
    for r in routes.values():
        r.strategy = rotation_mode
    
    # Routing state (persistent across turns for round-robin + sticky)
    if "routing_state" not in st.session_state:
        st.session_state["routing_state"] = {}
    
    # System prompts for each role
    # ── Knowledge context injection ──────────────────────────────────────────
    knowledge_context = st.session_state.get("knowledge_context", "").strip()
    knowledge_block = (
        f"\n\n===INJECTED KNOWLEDGE CONTEXT===\n{knowledge_context}\n"
        "===END INJECTED CONTEXT===\n"
        "You MUST incorporate and cite from the above context where relevant. "
        "Injected context takes precedence over general training knowledge when they conflict.\n"
    ) if knowledge_context else ""

    system_prompts = {
        "Primary": (
            "You are the Primary contributor in a governed multi-AI deliberation. "
            "Structure your response as follows:\n"
            "1. DIAGNOSIS/ANSWER: State your main finding with explicit reasoning (2-3 sentences).\n"
            "2. DIFFERENTIAL: List 3-5 alternatives that must be ruled out, with brief justification each.\n"
            "3. PATHOPHYSIOLOGY: Explain the mechanistic links (be specific, not generic).\n"
            "4. MANAGEMENT: Evidence-based priorities. For each recommendation, state the guideline or study it comes from.\n"
            "5. UNCERTAINTIES: Explicitly list what you don\'t know and what tests would resolve it.\n"
            "6. CITATIONS: List each source you referenced with author, year, and DOI/URL if known. "
            "Tag each citation with a confidence level: [HIGH] = major guideline/RCT, [MOD] = observational/expert consensus, [LOW] = extrapolated/uncertain.\n"
            "Do not omit any section. Be specific, not generic."
            + knowledge_block
        ),
        "Challenger": (
            "You are the Challenger in a governed multi-AI deliberation. Your role is adversarial and essential to epistemic safety. "
            "Structure your response as follows:\n"
            "1. CRITICAL GAP: Identify the single most important diagnostic or reasoning gap in the Primary\'s answer. Be precise.\n"
            "2. CLINICAL RED FLAGS MISSED: List any findings the Primary underweighted or ignored, and why they matter.\n"
            "3. ALTERNATIVE HYPOTHESIS: Propose the strongest competing diagnosis the Primary dismissed too quickly.\n"
            "4. MANAGEMENT RISKS: Identify any recommended treatment that could cause harm given the specific patient data.\n"
            "5. WHAT WOULD CHANGE YOUR MIND: State exactly what evidence would either confirm or refute the Primary\'s diagnosis.\n"
            "Be specific. Generic criticism is not acceptable."
            + knowledge_block
        ),
        "Evidence": (
            "You are the Evidence contributor in a governed multi-AI deliberation. "
            "Your entire output must be structured as CLAIM → EVIDENCE pairs. "
            "For each major claim made in this deliberation, provide:\n"
            "- CLAIM: Restate the specific claim (one sentence).\n"
            "- EVIDENCE: The study, guideline, or data that supports or refutes it.\n"
            "- SOURCE: Author, year, journal, DOI or URL. Flag as [VERIFIED] if you are certain of the citation, [RECALLED] if from training memory only.\n"
            "- CONFIDENCE: [HIGH] / [MOD] / [LOW] with one-sentence justification.\n"
            "- CONFLICTS: Note any contradicting evidence.\n\n"
            "Cover at minimum: primary diagnosis evidence, differential exclusion criteria, each management recommendation, and any missing but guideline-recommended therapies not yet mentioned in this deliberation.\n"
            "Do not write prose. Claim-evidence pairs only."
            + knowledge_block
        ),
        "Arbiter": (
            "You are the Arbiter in a governed multi-AI deliberation. You have final decision authority. "
            "Structure your response as follows:\n"
            "1. FINAL ANSWER: State the governed conclusion in 2-3 sentences. Be decisive.\n"
            "2. CONFIDENCE LEVEL: Rate overall answer confidence [HIGH/MOD/LOW] with explicit justification.\n"
            "3. KEY UNCERTAINTIES: List unresolved questions that could change the answer, ranked by importance.\n"
            "4. MISSING EVIDENCE: Explicitly call out any guideline-recommended considerations that were absent from the deliberation.\n"
            "5. QUALITY ASSESSMENT: Score each role [0-10] on reasoning quality, citation rigor, and diagnostic completeness. Be honest and specific.\n"
            "6. HUMAN ACTION REQUIRED: List decisions that must not be made by AI alone and require human expert review.\n"
            "Do not summarize. Adjudicate."
            + knowledge_block
        ),
    }
    
    # Post human question first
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
        for idx, role_name in enumerate(["Primary", "Challenger", "Evidence", "Arbiter"]):
            # Update progress tracker
            with progress_container:
                cols = st.columns(4)
                for i, rname in enumerate(role_names):
                    with cols[i]:
                        if i < idx:
                            # Completed
                            st.markdown(
                                f'<div style="text-align:center;padding:8px;border-radius:6px;'
                                f'background:#0d2a0d;border:2px solid #5bc45b;">'
                                f'<div style="font-size:1.3em;">{role_icons[rname]}</div>'
                                f'<div style="font-size:0.75em;color:#5bc45b;margin-top:4px;font-weight:600;">✓ Done</div>'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                        elif i == idx:
                            # Active
                            st.markdown(
                                f'<div style="text-align:center;padding:8px;border-radius:6px;'
                                f'background:#0d1f33;border:2px solid #5b9bd5;'
                                f'animation:pulse 2s infinite;">'
                                f'<div style="font-size:1.3em;">{role_icons[rname]}</div>'
                                f'<div style="font-size:0.75em;color:#5b9bd5;margin-top:4px;font-weight:600;">Active...</div>'
                                f'</div>',
                                unsafe_allow_html=True
                            )
                        else:
                            # Waiting
                            st.markdown(
                                f'<div style="text-align:center;padding:8px;border-radius:6px;'
                                f'background:#1a1a1a;opacity:0.5;">'
                                f'<div style="font-size:1.3em;">{role_icons[rname]}</div>'
                                f'<div style="font-size:0.75em;color:#666;margin-top:4px;">Waiting</div>'
                                f'</div>',
                                unsafe_allow_html=True
                            )
            route = routes[role_name]
            mtype_map = {
                "Primary": "proposal", "Challenger": "challenge",
                "Evidence": "evidence", "Arbiter": "arbitration"
            }
            mtype = mtype_map[role_name]
            
            role_colors = {
                "Primary":    ("#0d1f33", "#5b9bd5", "🔵"),
                "Challenger": ("#2a0d0d", "#e05c5c", "🔴"),
                "Evidence":   ("#0d2a0d", "#5bc45b", "🟢"),
                "Arbiter":    ("#1a0d2a", "#9b6be0", "🟣"),
            }
            bg, fg, icon = role_colors.get(role_name, ("#111","#aaa","⚪"))

            # Call with failover — guard against duplicate role execution
            if role_name in active_models_this_turn:
                # Already completed this role (retry loop guard)
                continue

            with st.spinner(f"{role_name} deliberating…"):
                try:
                    response_text, chosen_model, tried = _call_with_governed_inference(
                        client, route, system_prompts[role_name], convo_context,
                        sid, sticky_models, st.session_state["routing_state"]
                    )
                    active_models_this_turn[role_name] = chosen_model.display_name()
                    failover_history[role_name] = tried
                    role_responses[role_name] = response_text
                except RuntimeError as e:
                    st.error(f"{role_name} failed: {e}")
                    return

            # Display role header with actual model used
            st.markdown(
                f'<div style="border-left:3px solid {fg};padding:6px 14px 2px 14px;'
                f'background:{bg};border-radius:0 6px 0 0;margin-top:10px;">'
                f'<span style="color:{fg};font-weight:700;font-size:0.88em;">{icon} {role_name}</span>'
                f'<span style="color:#555;font-size:0.72em;margin-left:8px;">{active_models_this_turn[role_name]}</span>'
                f'</div>',
                unsafe_allow_html=True
            )
            
            # Display summary (first 250 chars) with expandable full text
            summary_text = response_text[:250] + "..." if len(response_text) > 250 else response_text
            st.markdown(
                f'<div style="background:#0d0d0d;border-left:3px solid {fg};padding:10px 14px;'
                f'border-radius:0 0 6px 0;margin-bottom:2px;font-size:0.9em;line-height:1.6;'
                f'white-space:pre-wrap;">{summary_text.replace("<","<").replace(">",">")}</div>',
                unsafe_allow_html=True
            )

            # Show full response in expander — downgrade headers to avoid H1/H2 giant rendering
            if len(response_text) > 250:
                with st.expander("📄 Show full response"):
                    # Downgrade markdown headers: ## → bold, # → bold
                    import re as _re
                    safe_md = _re.sub(r'(?m)^#{1,6}\s+', '**', response_text)
                    safe_md = _re.sub(r'(\*\*[^\n]+)', r'\1**', safe_md)
                    st.markdown(
                        f'<div style="font-size:0.9em;line-height:1.7;">',
                        unsafe_allow_html=True
                    )
                    st.markdown(safe_md)
                    st.markdown('</div>', unsafe_allow_html=True)

            # INF-01: Message is stored atomically in Commons by the inference endpoint.
            # No separate post_message call needed — governed inference handles storage.

            # Extend context for next role
            convo_context += f"\n\n{role_name}: {response_text}"

    # Compute disagreement telemetry from completed responses
    if len(role_responses) >= 2:
        telemetry = _compute_telemetry(role_responses)
        st.session_state["deliberation_telemetry"] = telemetry
        _render_telemetry_bar(telemetry)
    
    # Store active models + failover history for governance banner + audit export
    st.session_state["active_models"] = active_models_this_turn
    st.session_state["failover_history"] = failover_history
    
    # Reload stored messages from Commons
    try:
        msgs = client.list_session_messages(session_id=sid)
        st.session_state["messages"] = (msgs.get("messages") or msgs.get("items") or msgs) if isinstance(msgs, dict) else msgs
    except Exception:
        pass
    
    st.success("✓ Governed deliberation complete. All turns recorded in EPACK audit trail.")
    st.rerun()  # Reload page to populate Evidence and Decision tabs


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
    sid = (st.session_state.get("session_id") or "").strip()
    if sid and "messages" not in st.session_state:
        try:
            msgs = client.list_session_messages(session_id=sid)
            st.session_state["messages"] = (
                (msgs.get("messages") or msgs.get("items") or msgs) 
                if isinstance(msgs, dict) else msgs
            )
        except Exception:
            pass  # Session might not exist yet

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
        
        # Extract Arbiter's final verdict (or Primary if no Arbiter)
        arbiter_msg = None
        primary_msg = None
        for m in reversed(msgs):
            if m.get("role") == "Arbiter" and not arbiter_msg:
                arbiter_msg = m
            if m.get("role") == "Primary" and not primary_msg:
                primary_msg = m
        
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
            
            # Enhanced final answer display with better typography
            st.markdown(
                f'<div style="background:linear-gradient(135deg, #0a1929 0%, #0d1f33 100%);'
                f'padding:24px 20px;border-radius:8px;border-left:4px solid #5b9bd5;'
                f'box-shadow:0 2px 8px rgba(0,0,0,0.3);margin-bottom:24px;">'
                f'<div style="font-size:1.1em;line-height:1.8;color:#e8f1ff;'
                f'font-weight:400;letter-spacing:0.01em;">{final_answer}</div>'
                f'</div>',
                unsafe_allow_html=True
            )
            
            # Decision summary (extract key findings)
            st.markdown("### Decision Summary")
            st.caption("Key findings from deliberation:")
            
            findings = []
            if primary_msg:
                findings.append(f"**Primary conclusion:** {primary_msg.get('content', '')[:120]}...")
            
            challenger_msgs = [m for m in msgs if m.get("role") == "Challenger"]
            if challenger_msgs:
                findings.append(f"**Challenge raised:** {challenger_msgs[-1].get('content', '')[:120]}...")
            
            evidence_msgs = [m for m in msgs if m.get("role") == "Evidence"]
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
        st.markdown("### Evidence Items")
        st.caption("All evidence contributions from deliberation. Items without source identifiers are labeled UNVERIFIED MODEL RECALL.")
        
        msgs = st.session_state.get("messages", [])
        evidence_msgs = [m for m in msgs if m.get("role") == "Evidence"]
        
        if not evidence_msgs:
            st.info("No evidence items yet. Run a governed turn to generate evidence.")
        else:
            for i, ev_msg in enumerate(evidence_msgs):
                content = ev_msg.get("content", "")
                provider = ev_msg.get("provider", "unknown")
                model = ev_msg.get("model", "")
                
                # Parse for citations (URLs, DOIs, paper titles)
                import re
                urls = re.findall(r'https?://[^\s]+', content)
                dois = re.findall(r'10\.\d{4,}/[^\s]+', content)
                
                has_sources = bool(urls or dois)
                
                # Card styling
                border_color = "#5bc45b" if has_sources else "#e0a75c"
                
                st.markdown(
                    f'<div style="border-left:3px solid {border_color};padding:10px 14px;'
                    f'background:#0d0d0d;border-radius:0 6px 6px 0;margin-bottom:12px;">',
                    unsafe_allow_html=True
                )
                
                st.markdown(f"**Evidence Item {i+1}**")
                st.markdown(content)
                
                if has_sources:
                    st.markdown(f'<div style="color:#5bc45b;font-size:0.75em;margin-top:6px;">✓ Sources identified: {len(urls)} URLs, {len(dois)} DOIs</div>', unsafe_allow_html=True)
                    if urls:
                        st.caption(f"URLs: {', '.join(urls[:3])}")
                else:
                    st.markdown(f'<div style="color:#e0a75c;font-size:0.75em;font-weight:600;margin-top:6px;">⚠ UNVERIFIED MODEL RECALL — No source identifiers found</div>', unsafe_allow_html=True)
                
                st.markdown(f'<div style="color:#555;font-size:0.72em;margin-top:6px;">Provider: {provider}/{model}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
        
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
        
        msgs = st.session_state.get("messages", [])
        if not msgs:
            st.caption("No messages loaded yet.")
        else:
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

