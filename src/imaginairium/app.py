"""ImaginAIrium (MVP vertical slice)

Streamlit UI that talks to the Commons FastAPI server.

Run:
  1) Backend
     cd workspace/commons
     uvicorn api.main:app --reload --port 8000

  2) Frontend
     cd workspace/imaginairium
     streamlit run src/imaginairium/app.py
"""
import io
import zipfile
from datetime import datetime, timezone

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import streamlit as st

from imaginairium.api_client import CommonsClient

# ---------------------------------------------------------------------------
# Env-aware defaults
# ---------------------------------------------------------------------------
_DEFAULT_COMMONS_URL = (
    os.environ.get("IMAGINAIRIUM_COMMONS_URL")
    or os.environ.get("COMMONS_PUBLIC_URL")
    or "http://127.0.0.1:8000"
)

_is_localhost = lambda url: not url or "127.0.0.1" in url or "localhost" in url


# ---------------------------------------------------------------------------
# Staging helpers — Streamlit 1.30+ forbids writing to a session_state key
# that is already bound to a rendered widget.  We stage new values under a
# "_stage_*" key and flush them BEFORE the widgets are instantiated each run.
# ---------------------------------------------------------------------------

def _flush_staged() -> None:
    """Apply any staged ID updates before widgets render."""
    for field in ("workspace_id", "session_id", "token", "base_url"):
        stage_key = f"_stage_{field}"
        if stage_key in st.session_state:
            st.session_state[field] = st.session_state.pop(stage_key)

    # Also override localhost URL with env var if applicable
    if _is_localhost(st.session_state.get("base_url")) and not _is_localhost(_DEFAULT_COMMONS_URL):
        st.session_state["base_url"] = _DEFAULT_COMMONS_URL


def _stage(field: str, value: Any) -> None:
    """Stage a value to be written to session state on the next rerun."""
    if value:
        st.session_state[f"_stage_{field}"] = value


# Flush before any widget renders
_flush_staged()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_client() -> CommonsClient:
    base_url = st.session_state.get("base_url") or _DEFAULT_COMMONS_URL
    token = st.session_state.get("token") or ""
    return CommonsClient(base_url=base_url, bearer_token=token)


def _render_response(title: str, data: Dict[str, Any]) -> None:
    st.markdown(f"#### {title}")
    st.code(json.dumps(data, indent=2, sort_keys=True), language="json")


# ---------------------------------------------------------------------------
# Page layout
# ---------------------------------------------------------------------------

st.set_page_config(page_title="ImaginAIrium — Governed Co-Creation", layout="wide")
st.title("ImaginAIrium")
st.caption("MVP vertical slice: Workspaces → Sessions → Send & Checkpoint → Export chain/keys")


with st.sidebar:
    st.subheader("Connection")
    st.text_input("Commons API base URL", key="base_url")
    st.text_input("Bearer token", key="token", type="password")
    st.divider()
    st.subheader("Active IDs")
    st.text_input("Workspace ID", key="workspace_id")
    st.text_input("Session ID", key="session_id")


tab_ws, tab_session, tab_audit = st.tabs(["Workspaces", "Session", "Audit"])


# =========================
# Workspaces
# =========================
with tab_ws:
    st.markdown("### Workspace bootstrap")
    st.info(
        "MVP note: workspace creation is currently 'bootstrap'-style in commons. "
        "Use this to get a workspace_id and (optionally) a role token."
    )

    c1, c2 = st.columns(2)
    with c1:
        ws_name = st.text_input("Workspace name", value="demo")
        created_by = st.text_input("Created by (bootstrap only)", value="owner1")
        if st.button("Create workspace", type="primary"):
            try:
                client = _get_client()
                res = client.create_workspace(name=ws_name, created_by=created_by)
                # Stage — never write directly to widget-bound keys
                _stage("workspace_id", res.get("workspace_id"))
                maybe_token = res.get("workspace_token") or res.get("token") or res.get("bearer_token")
                if maybe_token and not st.session_state.get("token"):
                    _stage("token", maybe_token)
                _render_response("Workspace created", res)
                st.rerun()
            except Exception as e:
                st.error(str(e))

    with c2:
        st.markdown("#### Workspace members")
        ws_id = st.session_state.get("workspace_id") or ""
        if not ws_id:
            st.caption("Enter/create a workspace first.")
        else:
            if st.button("Load members"):
                try:
                    client = _get_client()
                    res = client.list_members(workspace_id=ws_id)
                    _render_response("Members", res)
                except Exception as e:
                    st.error(str(e))


# =========================
# Session
# =========================
with tab_session:
    st.markdown("### Session loop")
    ws_id = st.session_state.get("workspace_id") or ""
    if not ws_id:
        st.warning("Set a workspace_id in the sidebar (or create one in the Workspaces tab).")
    else:
        goal = st.text_input("Goal (optional)", value="")
        if st.button("Create session"):
            try:
                client = _get_client()
                res = client.create_session(workspace_id=ws_id, goal=goal)
                _stage("session_id", res.get("session_id"))
                _render_response("Session created", res)
                st.rerun()
            except Exception as e:
                st.error(str(e))

        session_id = st.session_state.get("session_id") or ""
        st.divider()
        if not session_id:
            st.caption("Create a session to start sending messages.")
        else:
            st.markdown(f"**Active session:** `{session_id}`")

            # ----------------------------------------------------------------
            # TEK role guide
            # ----------------------------------------------------------------
            with st.expander("ℹ️ TEK roles — what the checkpoint requires", expanded=False):
                st.markdown("""
A governed session needs **at least one message per required role** before a checkpoint can PASS:

| Role | Message type | Purpose |
|------|-------------|---------|
| **Primary** | `proposal` | Proposes the idea / output |
| **Challenger** | `challenge` | Critiques or stress-tests it |
| **Evidence** | `evidence` | Provides supporting data |
| **Arbiter** | `arbitration` | Makes the final decision |

Each role should be held by a **different principal** (different tokens).  
`Contributor` / `comment` messages are always allowed but don't satisfy validator requirements.
                """)

            # ----------------------------------------------------------------
            # Message composer
            # ----------------------------------------------------------------
            c_left, c_right = st.columns([2, 1])
            with c_left:
                message = st.text_area(
                    "Message content",
                    height=140,
                    placeholder="Write your message...",
                    key="msg_content",
                )
            with c_right:
                role = st.selectbox(
                    "Role",
                    ["Primary", "Challenger", "Evidence", "Arbiter", "Contributor"],
                    index=4,  # default Contributor
                    key="msg_role",
                )
                message_type = st.selectbox(
                    "Message type",
                    ["proposal", "challenge", "evidence", "arbitration", "comment"],
                    index=4,  # default comment
                    key="msg_type",
                )
                provider = st.selectbox(
                    "Provider",
                    ["human", "anthropic", "openai"],
                    index=0,
                    key="msg_provider",
                )

            # Auto-sync role → message_type for convenience
            _role_type_map = {
                "Primary": "proposal",
                "Challenger": "challenge",
                "Evidence": "evidence",
                "Arbiter": "arbitration",
                "Contributor": "comment",
            }
            if st.session_state.get("msg_role") in _role_type_map:
                expected_type = _role_type_map[st.session_state["msg_role"]]
                if st.session_state.get("msg_type") != expected_type:
                    st.caption(f"💡 Suggested message type for {role}: **{expected_type}**")

            b1, b2, b3 = st.columns([1, 1, 1])
            with b1:
                if st.button("Send", use_container_width=True):
                    try:
                        client = _get_client()
                        res = client.post_message(
                            session_id=session_id,
                            content=message,
                            role=role,
                            message_type=message_type,
                            provider=provider,
                        )
                        _render_response("Message accepted", res)
                    except Exception as e:
                        st.error(str(e))

            with b2:
                if st.button("Send & Checkpoint", type="primary", use_container_width=True):
                    try:
                        client = _get_client()
                        send_res = client.post_message(
                            session_id=session_id,
                            content=message,
                            role=role,
                            message_type=message_type,
                            provider=provider,
                        )
                        cp_res = client.checkpoint_publish(session_id=session_id)
                        _render_response("Message accepted", send_res)

                        # Colour-code checkpoint outcome
                        status = cp_res.get("status", "")
                        if status == "published":
                            st.success("✅ Checkpoint PASSED — session published")
                        elif status == "blocked":
                            st.error("🔴 Checkpoint BLOCKED by TEK validators")
                        elif status == "deferred":
                            st.warning("🟡 Checkpoint DEFERRED — manual review required")
                        _render_response("Checkpoint result", cp_res)
                    except Exception as e:
                        st.error(str(e))

            with b3:
                if st.button("Show history", use_container_width=True):
                    try:
                        client = _get_client()
                        msgs = client.list_session_messages(session_id=session_id)
                        # Display as readable table not raw JSON
                        if msgs:
                            st.markdown(f"**{len(msgs)} message(s) in session:**")
                            for m in msgs:
                                badge = {
                                    "Primary": "🟦",
                                    "Challenger": "🟥",
                                    "Evidence": "🟩",
                                    "Arbiter": "🟨",
                                }.get(m.get("role", ""), "⬜")
                                st.markdown(
                                    f"{badge} **{m.get('role','?')}** "
                                    f"({m.get('message_type','?')}) "
                                    f"— {m.get('content','')[:120]}"
                                )
                        else:
                            st.caption("No messages yet.")
                    except Exception as e:
                        st.error(str(e))
def _audit_report_text(session_id: str, chain: Dict[str, Any], keys: Dict[str, Any]) -> str:
    blocks = chain.get("blocks", []) or []
    signer_set = sorted({b.get("signer") for b in blocks if b.get("signer")})
    signed_count = sum(1 for b in blocks if b.get("signature"))
    unsigned_count = len(blocks) - signed_count

    # Keys registry shape can vary; try to estimate counts safely
    key_signers = list(keys.keys()) if isinstance(keys, dict) else []
    key_signer_count = len(key_signers)

    now = datetime.now(timezone.utc).isoformat()

    return "\n".join([
        "TEK Audit Bundle Report",
        "=" * 72,
        f"Session ID:         {session_id}",
        f"Generated (UTC):    {now}",
        "",
        "Chain summary",
        "-" * 72,
        f"Blocks:             {len(blocks)}",
        f"Signed blocks:      {signed_count}",
        f"Unsigned blocks:    {unsigned_count}",
        f"Distinct signers:   {len(signer_set)}",
        f"Signer set:         {', '.join(signer_set) if signer_set else '(none)'}",
        "",
        "Key registry summary",
        "-" * 72,
        f"Signer entries:     {key_signer_count}",
        "",
        "How to verify",
        "-" * 72,
        "1) Unzip this bundle",
        "2) Run:",
        "   python3 tek-audit/verify_chain.py chain.json keys.json",
        "",
        "Notes",
        "-" * 72,
        "- This report does NOT prove validator logic correctness.",
        "- It proves integrity/signature structure for the exported chain + keys.",
        "",
    ])


def _make_audit_bundle_zip(session_id: str, chain: Dict[str, Any], keys: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("chain.json", json.dumps(chain, indent=2, sort_keys=True))
        z.writestr("keys.json", json.dumps(keys, indent=2, sort_keys=True))
        z.writestr("audit_report.txt", _audit_report_text(session_id, chain, keys))
    return buf.getvalue()

# =========================
# Audit
# =========================
with tab_audit:
    st.markdown("### Audit export")
    session_id = st.session_state.get("session_id") or ""
    if not session_id:
        st.warning("Set a session_id in the sidebar (or create one in the Session tab).")
    else:
        st.markdown(f"Exports are generated from **session** `{session_id}`.")

        client = _get_client()

        # Fetch once, reuse across buttons (fast + consistent)
        def _fetch_exports() -> tuple[Dict[str, Any], Dict[str, Any]]:
            chain = client.audit_export_chain(session_id=session_id)
            keys = client.audit_export_keys()
            return chain, keys

        c1, c2 = st.columns(2)

        with c1:
            if st.button("Export chain.json", use_container_width=True):
                try:
                    chain, _keys = _fetch_exports()
                    st.download_button(
                        label="Download chain.json",
                        data=json.dumps(chain, indent=2, sort_keys=True).encode("utf-8"),
                        file_name="chain.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                    _render_response("Exported chain", chain)
                except Exception as e:
                    st.error(str(e))

        with c2:
            if st.button("Export keys.json", use_container_width=True):
                try:
                    _chain, keys = _fetch_exports()
                    st.download_button(
                        label="Download keys.json",
                        data=json.dumps(keys, indent=2, sort_keys=True).encode("utf-8"),
                        file_name="keys.json",
                        mime="application/json",
                        use_container_width=True,
                    )
                    _render_response("Exported keys", keys)
                except Exception as e:
                    st.error(str(e))

        st.divider()

        # ✅ NEW: One-click audit bundle
        st.markdown("### One-click audit bundle")
        st.caption("Downloads a zip containing chain.json + keys.json + audit_report.txt")

        if st.button("Download audit bundle (.zip)", type="primary", use_container_width=True):
            try:
                chain, keys = _fetch_exports()
                bundle_bytes = _make_audit_bundle_zip(session_id=session_id, chain=chain, keys=keys)
                st.download_button(
                    label="Click to download audit_bundle.zip",
                    data=bundle_bytes,
                    file_name="audit_bundle.zip",
                    mime="application/zip",
                    use_container_width=True,
                )
                st.success("Audit bundle prepared ✅")
            except Exception as e:
                st.error(str(e))

        st.divider()
        st.markdown("#### External verification")
        st.code(
            """# From the repo root (where tek-audit/ exists):
python3 tek-audit/verify_chain.py chain.json keys.json
""",
            language="bash",
        )
