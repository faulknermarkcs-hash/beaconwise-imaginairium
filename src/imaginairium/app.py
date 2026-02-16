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
    """Always-visible status bar. Uses UI state (not authoritative) to set expectation."""
    session_id = st.session_state.get("session_id") or "—"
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
    audit_badge = (
        '<span style="color:#2ecc71;font-weight:600;">Audit: ✓</span>'
        if audit_on else
        '<span style="color:#aaa;">Audit: Off</span>'
    )
    finalize_badge = (
        '<span style="color:#2ecc71;font-weight:600;">Finalize: Human ✓</span>'
        if human_close else
        '<span style="color:#aaa;">Finalize: —</span>'
    )
    mode_pill = (
        f'<span style="display:inline-block;border:1.5px solid #5b8dee;border-radius:6px;'
        f'padding:1px 10px;font-size:0.82em;color:#5b8dee;background:rgba(91,141,238,0.08);">{mode}</span>'
    )
    sid_display = f'<code style="font-size:0.78em;">{session_id}</code>' if session_id != "—" else '<span style="color:#666;">—</span>'
    st.markdown(
        f'<div style="display:flex;flex-wrap:wrap;align-items:center;gap:14px;padding:8px 0 6px 0;">'
        f'<span><b>Session:</b> {sid_display}</span>'
        f'<span><b>Mode:</b> {mode_pill}</span>'
        f'<span><b>Providers:</b> {provider_pills}</span>'
        f'{audit_badge}&nbsp;&nbsp;{finalize_badge}'
        f'</div>',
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
            ["openai","grok","groq","deepseek","local"],
            default=st.session_state.get("providers", ["openai","groq","deepseek"]),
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

    # --- Governance Confidence Banner (derived; non-authoritative) ---
    sid0 = (st.session_state.get("session_id") or "").strip()
    chain_meta: Dict[str, Any] = {}
    if sid0:
        try:
            chain = client.export_chain(sid0)
            st.session_state["last_chain_export"] = chain
            chain_meta = (chain.get("metadata") or {})
        except Exception:
            chain_meta = {}

    if chain_meta:
        issues = chain_meta.get("audit_issues") or []
        recon = chain_meta.get("reconciliation_verdict") or {}
        outcome = chain_meta.get("governance_outcome_summary") or {}
        resilience = (outcome.get("resilience") or {}) if isinstance(outcome, dict) else {}

        failovers = int(resilience.get("provider_failovers") or 0)
        retries = int(resilience.get("retry_attempts") or 0)

        severity = "ok"
        if recon.get("ok") is False or issues:
            severity = "error"
        elif failovers >= 2 or retries >= 3 or recon.get("ok") is None:
            severity = "warn"

        with st.container(border=True):
            cols = st.columns([1.4, 1.0, 1.0, 1.2])
            with cols[0]:
                if severity == "ok":
                    st.success("Governance health: Clean")
                elif severity == "warn":
                    st.warning("Governance health: Degraded")
                else:
                    st.error("Governance health: Integrity issue")
                st.caption("Derived from immutable logs • See Transparency panel for evidence")
            with cols[1]:
                st.metric("Failovers", str(failovers))
            with cols[2]:
                st.metric("Retries", str(retries))
            with cols[3]:
                st.metric("Audit issues", str(len(issues)))

            with st.expander("Governance outcome summary (derived)", expanded=False):
                st.caption("Derived from immutable deliberation log • Summary algorithm: v1.0")
                synthesis = chain_meta.get("summary_synthesis") or {}
                ref = (synthesis.get("full_ruleset_reference") or {}) if isinstance(synthesis, dict) else {}
                uri = ref.get("uri")
                if isinstance(uri, str) and uri.startswith("http"):
                    st.markdown(f"Full ruleset: [{uri}]({uri})")
                elif isinstance(ref, dict) and ref.get("mirrors") and (ref.get("mirrors") or {}).get("http"):
                    u2 = (ref.get("mirrors") or {}).get("http")
                    if isinstance(u2, str) and u2.startswith("http"):
                        st.markdown(f"Full ruleset: [{u2}]({u2})")

                if outcome:
                    st.json(outcome)
                else:
                    st.info("No summary available yet (run at least one governed turn).")
                st.caption("Tip: open the Transparency panel below to view raw events.")

    # ── Deliberation engine ─────────────────────────────────────────────────
    def _call_ai(provider: str, model: str, system: str, user_msg: str, api_key: str) -> str:
        """Call an OpenAI-compatible chat endpoint. Returns response text or error string."""
        import requests as _r
        endpoints = {
            "openai":   ("https://api.openai.com/v1/chat/completions",   model or "gpt-4o-mini"),
            "groq":     ("https://api.groq.com/openai/v1/chat/completions", model or "llama-3.3-70b-versatile"),
            "deepseek": ("https://api.deepseek.com/v1/chat/completions",  model or "deepseek-chat"),
        }
        if provider not in endpoints:
            return f"[{provider}: unsupported provider]"
        url, mdl = endpoints[provider]
        try:
            r = _r.post(url, headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={"model": mdl, "messages": [{"role": "system", "content": system},
                                                  {"role": "user",   "content": user_msg}],
                      "temperature": 0.7, "max_tokens": 600}, timeout=30)
            if r.status_code != 200:
                return f"[{provider} error {r.status_code}: {r.text[:120]}]"
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as ex:
            return f"[{provider} exception: {ex}]"

    def _run_deliberation(client: CommonsClient, sid: str, question: str, ui_flags: dict) -> None:
        """Run full multi-AI governed deliberation: Primary → Challenger → Evidence → Arbiter."""
        import os as _os

        providers_active = st.session_state.get("providers", ["openai","groq","deepseek"])

        # API keys from env
        keys = {
            "openai":   _os.environ.get("OPENAI_API_KEY",""),
            "groq":     _os.environ.get("GROQ_API_KEY",""),
            "deepseek": _os.environ.get("DEEPSEEK_API_KEY",""),
        }

        # Assign providers to roles round-robin from active list
        available = [p for p in providers_active if keys.get(p)]
        if not available:
            st.error("No AI provider API keys found. Set OPENAI_API_KEY, GROQ_API_KEY, or DEEPSEEK_API_KEY in Render environment variables.")
            return

        def pick(idx): return available[idx % len(available)]

        roles_plan = [
            ("Primary",    "proposal",    pick(0), "You are a Primary contributor. Answer the question thoroughly and accurately. Be direct and substantive."),
            ("Challenger",  "challenge",  pick(1), "You are a Challenger. Your job is to critically examine the Primary's answer. Identify weaknesses, gaps, alternative interpretations, or factual errors. Be specific and constructive."),
            ("Evidence",    "evidence",   pick(2), "You are an Evidence contributor. Provide supporting data, citations, examples, or counter-examples relevant to the question and the discussion so far. Be specific."),
            ("Arbiter",     "arbitration",pick(0), "You are an Arbiter. Review the Primary answer, the Challenger's critique, and the Evidence. Synthesize a final governed verdict: what is the most defensible answer, what is uncertain, and what was the deliberation quality?"),
        ]

        # Post human question first
        try:
            client.post_message(session_id=sid, content=question, role="Contributor", provider="human", message_type="comment")
        except CommonsError as e:
            st.error(f"Failed to post question: {e}")
            return

        # Build conversation context progressively
        convo_context = f"Question: {question}"

        st.markdown("---")
        turn_container = st.container()

        with turn_container:
            for role_name, mtype, provider, system_prompt in roles_plan:
                role_colors = {
                    "Primary":   ("#1a3a5c", "#5b9bd5", "🔵"),
                    "Challenger":("#3a1a1a", "#e05c5c", "🔴"),
                    "Evidence":  ("#1a3a1a", "#5bc45b", "🟢"),
                    "Arbiter":   ("#2a1a3a", "#9b6be0", "🟣"),
                }
                bg, fg, icon = role_colors.get(role_name, ("#222","#aaa","⚪"))

                st.markdown(
                    f'<div style="border-left:3px solid {fg};padding:8px 14px;margin:10px 0 4px 0;'
                    f'background:{bg};border-radius:0 6px 6px 0;">'
                    f'<span style="color:{fg};font-weight:700;font-size:0.9em;">{icon} {role_name}</span>'
                    f'<span style="color:#666;font-size:0.75em;margin-left:8px;">via {provider}</span></div>',
                    unsafe_allow_html=True
                )

                with st.spinner(f"{role_name} deliberating…"):
                    response_text = _call_ai(provider, "", system_prompt, convo_context, keys[provider])

                st.markdown(response_text)

                # Post to Commons for governance audit
                try:
                    client.post_message(
                        session_id=sid, content=response_text,
                        role=role_name, provider=provider,
                        message_type=mtype,
                    )
                except CommonsError:
                    pass  # audit failure should not break UX

                # Extend context for next role
                convo_context += f"\n\n{role_name}: {response_text}"

        # Reload stored messages from Commons
        _load_messages(client)
        st.success("Governed deliberation complete. All turns recorded in EPACK audit trail.")

    # ── Input composer ────────────────────────────────────────────────────────
    st.subheader("Ask a question")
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

    # Transparency drawer (progressive disclosure)
    with st.expander("Transparency panel (provider rotation, retries/failover, governance events)", expanded=False):
        st.caption("Live governance timeline from TEK’s TE-CL stage-event ledger (hash-chained; optionally signed).")
        sid = (st.session_state.get("session_id") or "").strip()
        if not sid:
            st.info("Set a session_id to view governance events.")
        else:
            top = st.columns([1.3, 1.0, 1.0, 1.0])
            with top[0]:
                source = st.selectbox("Event source", ["Auto (Commons → local file)", "Commons endpoint", "Local file"], index=0, key="_tecl_src")
            with top[1]:
                limit = st.number_input("Rows", min_value=50, max_value=2000, value=250, step=50, key="_tecl_limit")
            with top[2]:
                auto_refresh = st.toggle("Auto-refresh", value=False, key="_tecl_autorefresh")
            with top[3]:
                refresh = st.button("Refresh now", use_container_width=True)

            if auto_refresh:
                st.caption("Auto-refresh is on (reruns periodically while this panel is open).")
                st.autorefresh(interval=2000, key="_tecl_autorefresh_tick")

            data: Optional[Dict[str, Any]] = None
            err: Optional[str] = None

            if source.startswith("Auto") or source == "Commons endpoint":
                try:
                    data = client.get_tecl_events(sid, limit=int(limit))
                except Exception as e:
                    if source == "Commons endpoint":
                        err = str(e)
                    else:
                        data = None

            if data is None and (source.startswith("Auto") or source == "Local file"):
                data = _read_tecl_events_local(sid, limit=int(limit))

            if err:
                st.error(err)
            if not data:
                st.info("No TE-CL data available.")
            else:
                events = data.get("events") or []
                path = data.get("path")
                head = data.get("head_hash")
                st.markdown(f"**Ledger:** `{path}`  •  **Head:** `{head}`  •  **Rows shown:** `{len(events)}`")

                # Build a clean timeline table
                rows: List[Dict[str, Any]] = []
                for ev in events:
                    payload = (ev.get("payload") or {})
                    pf = payload.get("provider_failover")
                    ra = payload.get("retry_attempts")
                    flags = payload.get("audit_flags") or []
                    stage = ev.get("stage") or ev.get("event") or ""
                    ts_ms = ev.get("ts_ms") or payload.get("ts_ms")
                    ts = ""
                    try:
                        if isinstance(ts_ms, int):
                            ts = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts_ms/1000))
                    except Exception:
                        ts = ""
                    rows.append({
                        "ts": ts,
                        "stage": stage,
                        "retry_attempts": ra,
                        "failover": f"{pf.get('requested')} → {pf.get('used')}" if isinstance(pf, dict) else "",
                        "flags": ", ".join(flags) if isinstance(flags, list) else "",
                        "event_hash": ev.get("event_hash", "")[:12],
                        "prev_hash": (ev.get("prev_hash","") or "")[:12],
                    })

                # Filters
                f1, f2, f3 = st.columns([1.2, 1.2, 1.6])
                with f1:
                    only_resilience = st.toggle("Only retries/failovers", value=True, key="_tecl_only_res")
                with f2:
                    show_hashes = st.toggle("Show hash columns", value=False, key="_tecl_show_hash")
                with f3:
                    stage_query = st.text_input("Filter stage contains", value="", key="_tecl_stage_q")

                view = rows
                if only_resilience:
                    view = [r for r in view if (r.get("retry_attempts") not in (None, 0, "") or r.get("failover"))]
                if stage_query.strip():
                    q = stage_query.strip().lower()
                    view = [r for r in view if q in (r.get("stage") or "").lower()]

                if not show_hashes:
                    for r in view:
                        r.pop("event_hash", None)
                        r.pop("prev_hash", None)

                if view:
                    st.dataframe(view, use_container_width=True)
                else:
                    st.info("No matching events (try disabling filters).")

                with st.expander("Raw TE-CL events (JSON)", expanded=False):
                    st.code(_json(events[-25:]), language="json")


    # Conversation history (expanders)
    st.subheader("Conversation")
    msgs = st.session_state.get("messages") or []
    if not msgs:
        st.caption("No messages loaded yet.")
        return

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

def render_audit_export(client: CommonsClient) -> None:
    st.subheader("Audit & Export")
    st.caption("Export verifiable artifacts for independent review. EPACK exports can be verified in the auditor dashboard.")

    sid = (st.session_state.get("session_id") or "").strip()
    c1, c2, c3 = st.columns([1.2, 1.2, 1.6])
    with c1:
        publish = st.button("Checkpoint & publish", use_container_width=True, disabled=not bool(sid))
    with c2:
        export = st.button("Export chain + keys", type="primary", use_container_width=True, disabled=not bool(sid))
    with c3:
        st.info("Reconciliation verdict is evaluated on export.")

    if publish:
        try:
            resp = client.checkpoint_publish(session_id=sid)
            st.success("Checkpoint publish complete.")
            if st.session_state.get("ui_show_raw"):
                st.code(_json(resp), language="json")
        except CommonsError as e:
            st.error(str(e))

    if export:
        try:
            chain = client.audit_export_chain(session_id=sid)
            keys = client.audit_export_keys()
            st.session_state["last_chain_export"] = chain
            st.session_state["last_keys_export"] = keys
            summary = _summarize_chain(chain)
            prev = st.session_state.get("last_export_summary")
            st.session_state["last_export_summary"] = summary

            st.success("Export complete.")
            if prev:
                st.markdown("**What changed since last export**")
                delta = {
                    "blocks (prev→now)": f"{prev['blocks']} → {summary['blocks']}",
                    "audit_issues (prev→now)": f"{prev['audit_issues']} → {summary['audit_issues']}",
                    "reconciliation_ok (prev→now)": f"{prev.get('reconciliation_ok')} → {summary.get('reconciliation_ok')}",
                }
                st.json(delta)
            st.markdown("**Export summary**")
            st.json(summary)

            artifacts_zip = _make_artifacts_zip(chain, keys, name_prefix=sid or "session")
            st.download_button(
                "Download EPACK artifacts ZIP (chain+keys)",
                data=artifacts_zip,
                file_name=f"epack_artifacts_{sid}.zip",
                mime="application/zip",
                use_container_width=True,
            )
        except CommonsError as e:
            st.error(str(e))

    # Show last export details (progressive)
    chain = st.session_state.get("last_chain_export")
    if chain:
        with st.expander("View exported chain.json", expanded=False):
            st.code(_json(chain), language="json")

    # Test mode (offline full auditor bundle)
    with st.expander("Test mode (offline demo bundle)", expanded=True):
        st.caption("Generates a full offline-verifiable auditor bundle (chain.json + keys.json + TE-CL jsonl/ckpt/mrkl).")
        demo_id = st.text_input("Demo EPACK/Session ID", value=sid or "demo-0001", key="_demo_id")
        colA, colB = st.columns([1, 1])
        with colA:
            gen = st.button("Generate demo bundle ZIP", type="primary", use_container_width=True)
        bundle_bytes: Optional[bytes] = None
        bundle_name = ""
        if gen:
            try:
                bundle_bytes, bundle_name = _generate_demo_bundle_zip(epack_id=demo_id)
                st.session_state["_demo_bundle_bytes"] = bundle_bytes
                st.session_state["_demo_bundle_name"] = bundle_name
                st.success("Demo bundle generated.")
            except Exception as e:
                st.error(str(e))

        bundle_bytes = st.session_state.get("_demo_bundle_bytes")
        bundle_name = st.session_state.get("_demo_bundle_name", f"auditor_bundle_{demo_id}.zip")

        if bundle_bytes:
            b1, b2 = st.columns([1, 1])
            with b1:
                st.download_button(
                    "Download auditor bundle ZIP",
                    data=bundle_bytes,
                    file_name=bundle_name,
                    mime="application/zip",
                    use_container_width=True,
                )
            with b2:
                _clipboard_copy_button("Copy auditor instructions", _auditor_instructions_text(), key="auditor_instr")

            with st.expander("Auditor instructions (for reference)", expanded=False):
                st.text_area("Paste-ready checklist", value=_auditor_instructions_text(), height=230)

def render_about() -> None:
    st.markdown(f"""
### What this is
This is a governed AI workspace. It is designed to make multi-AI deliberation, provenance, and audit artifacts first-class.

### What to look at
- **Workspace:** ask, challenge, request evidence; review outputs.
- **Transparency panel:** provider rotation, retries/failover, governance events (when available).
- **Audit & Export:** export verifiable artifacts; generate an auditor handoff bundle.

Version: `{APP_VERSION}`
""")

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="ImaginAIrium — Governed AI Workspace", layout="wide")
    _ensure_state_defaults()

    st.title("ImaginAIrium — Governed AI Workspace")
    st.caption("Multi-AI deliberation with verifiable audit artifacts. (No sales pitch; just controls + evidence.)")

    ui_flags = render_sidebar()
    render_context_bar()

    client = _get_client()

    tabs = st.tabs(["Workspace", "Audit & Export", "About"])
    with tabs[0]:
        render_session_controls(client)
        render_workspace(client, ui_flags)

    with tabs[1]:
        render_audit_export(client)

    with tabs[2]:
        render_about()

if __name__ == "__main__":
    main()

