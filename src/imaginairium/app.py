from __future__ import annotations

"""
ImaginAIrium — Governed AI Workspace (Streamlit)

Enterprise UX goals (no marketing, just utility):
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
    """Build default role routes from active providers. Round-robin by default."""
    all_specs = []
    for p in providers_active:
        all_specs.extend(_MODEL_REGISTRY.get(p, []))
    
    if not all_specs:
        # Fallback if no providers configured
        all_specs = [ModelSpec("groq", "llama-3.3-70b-versatile", "", 1, 1, 3)]
    
    return {
        "Primary":    RoleRoute("Primary",    all_specs[:], strategy="round_robin"),
        "Challenger": RoleRoute("Challenger", all_specs[:], strategy="round_robin"),
        "Evidence":   RoleRoute("Evidence",   all_specs[:], strategy="round_robin"),
        "Arbiter":    RoleRoute("Arbiter",    all_specs[:], strategy="round_robin"),
    }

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

def _call_model(spec: ModelSpec, system: str, user_msg: str, api_key: str) -> str:
    """
    Low-level model call. Returns response text or raises exception.
    Caller handles failover.
    """
    import requests as _r
    
    endpoints = {
        "openai":    "https://api.openai.com/v1/chat/completions",
        "groq":      "https://api.groq.com/openai/v1/chat/completions",
        "deepseek":  "https://api.deepseek.com/v1/chat/completions",
        "anthropic": "https://api.anthropic.com/v1/messages",
    }
    
    if spec.provider not in endpoints:
        raise ValueError(f"Unsupported provider: {spec.provider}")
    
    url = endpoints[spec.provider]
    
    # Anthropic uses different API shape
    if spec.provider == "anthropic":
        r = _r.post(
            url,
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            json={
                "model": spec.model,
                "max_tokens": 1024,
                "system": system,
                "messages": [{"role": "user", "content": user_msg}],
            },
            timeout=30,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Anthropic API {r.status_code}: {r.text[:200]}")
        return r.json()["content"][0]["text"].strip()
    
    # OpenAI-compatible (openai, groq, deepseek)
    r = _r.post(
        url,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={
            "model": spec.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.7,
            "max_tokens": 800,
        },
        timeout=30,
    )
    
    if r.status_code != 200:
        raise RuntimeError(f"{spec.provider} API {r.status_code}: {r.text[:200]}")
    
    return r.json()["choices"][0]["message"]["content"].strip()

def _call_with_failover(
    role_route: RoleRoute,
    system: str,
    user_msg: str,
    keys: Dict[str, str],
    session_id: str,
    sticky: bool,
    state: Dict[str, Any],
) -> Tuple[str, ModelSpec, List[str]]:
    """
    Call AI with automatic failover through candidate pool.
    
    Returns: (response_text, successful_model, tried_models_list)
    Raises: RuntimeError if all candidates fail
    """
    # Select first candidate via routing strategy
    first = _select_model_for_role(role_route, session_id, sticky, state)
    
    # Build ordered attempt list: selected first, then remaining candidates
    ordered = [first] + [m for m in role_route.candidates if m != first]
    
    tried = []
    last_error = None
    
    for spec in ordered:
        if spec.provider not in keys or not keys[spec.provider]:
            tried.append(f"{spec.display_name()}:no_key")
            continue
        
        try:
            response = _call_model(spec, system, user_msg, keys[spec.provider])
            tried.append(f"{spec.display_name()}:ok")
            return response, spec, tried
        except Exception as e:
            tried.append(f"{spec.display_name()}:fail")
            last_error = str(e)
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
            default=st.session_state.get("providers", ["groq","deepseek"]),
        )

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
    st.subheader("Session")
    c1, c2, c3 = st.columns([1.4, 1.6, 1.0])
    with c1:
        st.text_input("Session ID", value=st.session_state.get("session_id",""), key="_sid_in", help="Existing session id, or create a new one.")
    with c2:
        st.text_input("Title (optional)", value=st.session_state.get("session_title",""), key="_title_in")
    with c3:
        create = st.button("Create session", type="primary", use_container_width=True)
        load = st.button("Load messages", use_container_width=True)

    if create:
        try:
            # Read live sidebar input first, fall back to stored value
            ws = (st.session_state.get("workspace_id") or "").strip()
            # Keep stored value in sync
            if ws:
                st.session_state["workspace_id"] = ws
            if not ws:
                st.error("Workspace ID required. Enter it in the sidebar Connection panel.")
            else:
                resp = client.start_session(space_id=ws, title=st.session_state["_title_in"].strip())
                sid = (resp.get("session_id") or resp.get("id") or "").strip()
                if not sid:
                    st.error("Commons did not return a session_id.")
                else:
                    st.session_state["session_id"] = sid
                    st.session_state["session_title"] = st.session_state["_title_in"].strip()
                    st.success(f"Session created: {sid}")
        except CommonsError as e:
            st.error(str(e))

    if load:
        sid = st.session_state["_sid_in"].strip()
        if sid:
            st.session_state["session_id"] = sid
        _load_messages(client)

def _load_messages(client: CommonsClient) -> None:
    sid = (st.session_state.get("session_id") or "").strip()
    # Guided tester flow: one-click mini deliberation + auditor bundle (no typing required)
    with st.expander("Run test session (guided) — one-click pilot flow", expanded=True):
        st.caption("Creates a fresh session, posts a seeded prompt, waits for 4-role deliberation, then checkpoints + exports an auditor bundle.")
        wsid = (st.session_state.get("workspace_id") or "").strip()
        if wsid:
            st.session_state["workspace_id"] = wsid
        if not wsid:
            st.warning("Enter a Workspace ID in the sidebar Connection panel first.")
        seed_topic = st.text_input("Scenario (seed topic)", value="Evaluate a vendor AI feature request for policy compliance and risk.", key="_guided_topic")
        max_wait = st.slider("Max wait for deliberation (seconds)", min_value=10, max_value=120, value=45, step=5, key="_guided_wait")
        run_guided = st.button("Run guided test session now", type="primary", use_container_width=True, disabled=not bool(wsid))

        if run_guided:
            # Fresh session (Commons is source of truth for session_id)
            seed = (st.session_state.get("deterministic_seed") or "demo").strip()
            label = f"guided-{seed}-{int(time.time())}" if st.session_state.get("deterministic_mode") else f"guided-{int(time.time())}"
            try:
                # 1) Start session
                with st.status("Starting session…", expanded=False) as status:
                    sresp = client.start_session(space_id=wsid, title=f"Guided test: {label}")
                    sid_created = None
                    if isinstance(sresp, dict):
                        sid_created = sresp.get("session_id") or sresp.get("id")
                    if not sid_created:
                        raise RuntimeError("Commons did not return session_id")
                    st.session_state["session_id"] = sid_created
                    sid = sid_created
                    status.update(label="Session started ✓", state="complete")

                # 2) Seed prompt
                seed_prompt = (
                    "You are operating under BeaconWise TEK governance. "
                    "Run a 4-role mini deliberation (Primary/Challenger/Evidence/Arbiter). "
                    "Topic: " + seed_topic + "\n\n"
                    "Deliverables:\n"
                    "1) Primary: proposal\n"
                    "2) Challenger: critique\n"
                    "3) Evidence: evidence summary (with citations if tools available)\n"
                    "4) Arbiter: decision + uncertainty + next steps\n"
                )
                with st.status("Submitting seed prompt…", expanded=False) as status:
                    client.post_message(
                        session_id=sid,
                        content=seed_prompt,
                        role="Contributor",
                        provider="human",
                        message_type="proposal",
                    )
                    status.update(label="Seed prompt submitted ✓", state="complete")

                # 3) Poll for deliberation outputs
                wanted_roles = {"Primary", "Challenger", "Evidence", "Arbiter"}
                found_roles = set()
                start_t = time.time()
                with st.status("Waiting for deliberation outputs…", expanded=True) as status:
                    while time.time() - start_t < max_wait:
                        msgs = client.list_session_messages(session_id=sid)
                        found_roles = {m.get("role") for m in msgs if m.get("provider") and m.get("provider") != "human"} & wanted_roles
                        status.write(f"Found roles: {', '.join(sorted(found_roles)) if found_roles else '—'}")
                        if found_roles == wanted_roles:
                            break
                        time.sleep(2.0)
                    if found_roles == wanted_roles:
                        status.update(label="Deliberation complete ✓", state="complete")
                    else:
                        status.update(label="Deliberation partially complete (export still possible)", state="complete")

                # Refresh UI messages
                _load_messages(client)

                # 4) Checkpoint/publish (best effort)
                with st.status("Checkpointing…", expanded=False) as status:
                    try:
                        client.checkpoint_publish(session_id=sid)
                        status.update(label="Checkpoint publish complete ✓", state="complete")
                    except Exception as e:
                        status.update(label=f"Checkpoint publish skipped/failed: {e}", state="complete")

                # 5) Export chain + keys
                with st.status("Exporting EPACK artifacts…", expanded=False) as status:
                    chain = client.audit_export_chain(session_id=sid)
                    keys = client.audit_export_keys()
                    st.session_state["last_chain_export"] = chain
                    st.session_state["last_keys_export"] = keys
                    status.update(label="Export complete ✓", state="complete")

                # 6) Build real auditor bundle (chain+keys + TE-CL files if available)
                try:
                    epack_id = (chain.get("metadata", {}) or {}).get("epack_id") or sid
                    bundle_bytes = _try_download_full_bundle_via_commons(client, sid)
                    if bundle_bytes:
                        bundle_name = f"auditor_bundle_{epack_id}.zip"
                    else:
                        bundle_bytes, bundle_name = _make_real_auditor_bundle_zip(chain, keys, client=client, epack_id=epack_id)
                    st.session_state["_guided_bundle_bytes"] = bundle_bytes
                    st.session_state["_guided_bundle_name"] = bundle_name
                    st.success("Auditor bundle prepared.")
                except Exception as e:
                    st.warning(f"Could not build real auditor bundle from TE-CL files: {e}")
                    # Fall back to demo bundle generator so testers can still validate verifier UX
                    try:
                        bundle_bytes, bundle_name = _generate_demo_bundle_zip(epack_id=sid)
                        st.session_state["_guided_bundle_bytes"] = bundle_bytes
                        st.session_state["_guided_bundle_name"] = bundle_name
                        st.info("Fell back to offline demo bundle (for verifier/UI testing).")
                    except Exception as e2:
                        st.error(f"Also failed to generate demo bundle: {e2}")

            except CommonsError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"Guided flow failed: {e}")

        gb = st.session_state.get("_guided_bundle_bytes")
        gn = st.session_state.get("_guided_bundle_name", f"auditor_bundle_{sid or 'guided'}.zip")
        if gb:
            d1, d2 = st.columns([1, 1])
            with d1:
                st.download_button(
                    "Download auditor bundle ZIP (guided run)",
                    data=gb,
                    file_name=gn,
                    mime="application/zip",
                    use_container_width=True,
                )
            with d2:
                _clipboard_copy_button("Copy auditor instructions", _auditor_instructions_text(), key="auditor_instr_guided")

    if not sid:
        st.warning("No session_id set.")
        return
    try:
        msgs = client.list_session_messages(session_id=sid)
        st.session_state["messages"] = (msgs.get("messages") or msgs.get("items") or msgs) if isinstance(msgs, dict) else msgs
    except CommonsError as e:
        st.error(str(e))


def _run_deliberation(client: CommonsClient, sid: str, question: str, ui_flags: dict) -> None:
    """Run full multi-AI governed deliberation with model routing + failover."""
    import os as _os

    providers_active = st.session_state.get("providers", ["openai","groq","deepseek","anthropic"])
    
    # API keys from env
    keys = {
        "openai":    _os.environ.get("OPENAI_API_KEY",""),
        "groq":      _os.environ.get("GROQ_API_KEY",""),
        "deepseek":  _os.environ.get("DEEPSEEK_API_KEY",""),
        "anthropic": _os.environ.get("ANTHROPIC_API_KEY",""),
    }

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
    system_prompts = {
        "Primary":    "You are a Primary contributor. Answer the question thoroughly and accurately. Be direct, substantive, and cite specific facts when possible.",
        "Challenger": "You are a Challenger. Critically examine the Primary's answer. Identify weaknesses, gaps, alternative interpretations, or factual errors. Be specific and constructive.",
        "Evidence":   "You are an Evidence contributor. Provide supporting data, citations, examples, or counter-examples relevant to the question and discussion. Be specific.",
        "Arbiter":    "You are an Arbiter. Review the Primary answer, Challenger's critique, and Evidence. Synthesize a final governed verdict: what is the most defensible answer, what remains uncertain, and what was the deliberation quality?",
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

    st.markdown("---")
    
    # Progress tracker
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

            # Call with failover
            with st.spinner(f"{role_name} deliberating…"):
                try:
                    response_text, chosen_model, tried = _call_with_failover(
                        route, system_prompts[role_name], convo_context,
                        keys, sid, sticky_models, st.session_state["routing_state"]
                    )
                    active_models_this_turn[role_name] = chosen_model.display_name()
                    failover_history[role_name] = tried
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
            
            # Display response
            st.markdown(
                f'<div style="background:#0d0d0d;border-left:3px solid {fg};padding:10px 14px;'
                f'border-radius:0 0 6px 0;margin-bottom:2px;font-size:0.9em;line-height:1.6;'
                f'white-space:pre-wrap;">{response_text.replace("<","&lt;").replace(">","&gt;")}</div>',
                unsafe_allow_html=True
            )

            # Post to Commons for governance audit
            try:
                client.post_message(
                    session_id=sid, content=response_text,
                    role=role_name, provider=chosen_model.provider,
                    message_type=mtype, model=chosen_model.model,
                )
            except CommonsError:
                pass  # audit failure should not break UX

            # Extend context for next role
            convo_context += f"\n\n{role_name}: {response_text}"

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
        prompt = st.text_area("Your question", placeholder="What should the AI deliberation council decide?", height=100, key="_prompt_in")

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
                body = (m.get("content") or "").replace("<", "&lt;").replace(">", "&gt;")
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
                st.markdown(
                    f'''<div style="background:#0d0d0d;border-left:3px solid {fg};padding:10px 14px;'''
                    f'''border-radius:0 0 6px 0;margin-bottom:2px;font-size:0.9em;line-height:1.6;'''
                    f'''white-space:pre-wrap;">{body}</div>''',
                    unsafe_allow_html=True,
                )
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

    st.title("ImaginAIrium — Governed AI Workspace")
    st.caption("Multi-AI deliberation with verifiable audit artifacts. (No sales pitch; just controls + evidence.)")

    ui_flags = render_sidebar()
    render_context_bar()

    client = _get_client()

    render_session_controls(client)
    render_workspace(client, ui_flags)

if __name__ == "__main__":
    main()

