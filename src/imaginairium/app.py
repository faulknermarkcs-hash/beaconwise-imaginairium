from __future__ import annotations

"""
ImaginAIrium MVP vertical slice
Streamlit UI talking to Commons (M3 FastAPI backend)

Features:
- Workspace bootstrap
- Session creation
- Governed messaging loop
- TEK checkpoint validation
- Audit export (chain.json + keys.json)
- One-click audit bundle ZIP
"""

import io
import json
import os
import zipfile
from datetime import datetime, timezone
from typing import Any, Dict

import streamlit as st
from imaginairium.api_client import CommonsClient


# ---------------------------------------------------------------------------
# Environment defaults
# ---------------------------------------------------------------------------

_DEFAULT_COMMONS_URL = (
    os.environ.get("IMAGINAIRIUM_COMMONS_URL")
    or os.environ.get("COMMONS_PUBLIC_URL")
    or "http://127.0.0.1:8000"
)


def _is_localhost(url: str | None) -> bool:
    return not url or "127.0.0.1" in url or "localhost" in url


# ---------------------------------------------------------------------------
# Streamlit session staging helpers
# ---------------------------------------------------------------------------

def _flush_staged() -> None:
    """Apply staged session values before widgets render."""
    for field in ("workspace_id", "session_id", "token", "base_url"):
        stage_key = f"_stage_{field}"
        if stage_key in st.session_state:
            st.session_state[field] = st.session_state.pop(stage_key)

    if _is_localhost(st.session_state.get("base_url")) and not _is_localhost(_DEFAULT_COMMONS_URL):
        st.session_state["base_url"] = _DEFAULT_COMMONS_URL


def _stage(field: str, value: Any) -> None:
    if value:
        st.session_state[f"_stage_{field}"] = value


_flush_staged()


# ---------------------------------------------------------------------------
# Client helper
# ---------------------------------------------------------------------------

def _get_client() -> CommonsClient:
    base_url = st.session_state.get("base_url") or _DEFAULT_COMMONS_URL
    token = st.session_state.get("token") or ""
    return CommonsClient(base_url=base_url, bearer_token=token)


def _render_response(title: str, data: Dict[str, Any]) -> None:
    st.markdown(f"#### {title}")
    st.code(json.dumps(data, indent=2, sort_keys=True), language="json")


# ---------------------------------------------------------------------------
# Audit bundle helpers
# ---------------------------------------------------------------------------

def _audit_report_text(session_id: str, chain: Dict[str, Any], keys: Dict[str, Any]) -> str:
    blocks = chain.get("blocks", []) or []
    signer_set = sorted({b.get("signer") for b in blocks if b.get("signer")})
    signed_count = sum(1 for b in blocks if b.get("signature"))
    unsigned_count = len(blocks) - signed_count

    now = datetime.now(timezone.utc).isoformat()

    return "\n".join([
        "TEK Audit Bundle Report",
        "=" * 72,
        f"Session ID: {session_id}",
        f"Generated: {now}",
        "",
        f"Blocks: {len(blocks)}",
        f"Signed blocks: {signed_count}",
        f"Unsigned blocks: {unsigned_count}",
        f"Distinct signers: {len(signer_set)}",
        "",
        "Verification:",
        "python3 tek-audit/verify_chain.py chain.json keys.json",
        "",
    ])


def _make_audit_bundle_zip(session_id: str, chain: Dict[str, Any], keys: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("chain.json", json.dumps(chain, indent=2))
        z.writestr("keys.json", json.dumps(keys, indent=2))
        z.writestr("audit_report.txt", _audit_report_text(session_id, chain, keys))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------

st.set_page_config(page_title="ImaginAIrium", layout="wide")
st.title("ImaginAIrium")
st.caption("Governed AI co-creation workspace — MVP")


# Sidebar
with st.sidebar:
    st.subheader("Connection")
    st.text_input("Commons API URL", key="base_url")
    st.text_input("Bearer token", key="token", type="password")

    st.divider()
    st.subheader("Active IDs")
    st.text_input("Workspace ID", key="workspace_id")
    st.text_input("Session ID", key="session_id")


tab_ws, tab_session, tab_audit = st.tabs(["Workspaces", "Session", "Audit"])


# ---------------------------------------------------------------------------
# WORKSPACES
# ---------------------------------------------------------------------------

with tab_ws:
    st.markdown("### Workspace bootstrap")

    ws_name = st.text_input("Workspace name", value="demo")
    created_by = st.text_input("Created by", value="owner1")

    if st.button("Create workspace", type="primary"):
        try:
            client = _get_client()
            res = client.create_workspace(name=ws_name, created_by=created_by)

            _stage("workspace_id", res.get("workspace_id"))
            maybe_token = res.get("workspace_token") or res.get("token")
            if maybe_token:
                _stage("token", maybe_token)

            _render_response("Workspace created", res)
            st.rerun()

        except Exception as e:
            st.error(str(e))


# ---------------------------------------------------------------------------
# SESSION LOOP
# ---------------------------------------------------------------------------

with tab_session:
    st.markdown("### Session loop")

    ws_id = st.session_state.get("workspace_id")
    if not ws_id:
        st.warning("Create a workspace first.")
    else:
        goal = st.text_input("Goal")

        if st.button("Create session"):
            try:
                client = _get_client()
                res = client.create_session(workspace_id=ws_id, goal=goal)
                _stage("session_id", res.get("session_id"))
                _render_response("Session created", res)
                st.rerun()

            except Exception as e:
                st.error(str(e))

        session_id = st.session_state.get("session_id")
        if session_id:
            st.divider()
            st.markdown(f"Active session: `{session_id}`")

            message = st.text_area("Message")
            role = st.selectbox(
                "Role",
                ["Primary", "Challenger", "Evidence", "Arbiter", "Contributor"],
                index=4,
            )

            message_type_map = {
                "Primary": "proposal",
                "Challenger": "challenge",
                "Evidence": "evidence",
                "Arbiter": "arbitration",
                "Contributor": "comment",
            }

            message_type = message_type_map[role]

            c1, c2, c3 = st.columns(3)

            with c1:
                if st.button("Send"):
                    try:
                        client = _get_client()
                        res = client.post_message(
                            session_id=session_id,
                            content=message,
                            role=role,
                            message_type=message_type,
                        )
                        _render_response("Message accepted", res)
                    except Exception as e:
                        st.error(str(e))

            with c2:
                if st.button("Send & Checkpoint", type="primary"):
                    try:
                        client = _get_client()
                        send_res = client.post_message(
                            session_id=session_id,
                            content=message,
                            role=role,
                            message_type=message_type,
                        )

                        cp_res = client.checkpoint_publish(session_id=session_id)

                        _render_response("Message accepted", send_res)
                        _render_response("Checkpoint", cp_res)

                    except Exception as e:
                        st.error(str(e))

            with c3:
                if st.button("Show history"):
                    try:
                        client = _get_client()
                        msgs = client.list_session_messages(session_id)
                        st.json(msgs)
                    except Exception as e:
                        st.error(str(e))


# ---------------------------------------------------------------------------
# AUDIT TAB
# ---------------------------------------------------------------------------

with tab_audit:
    st.markdown("### Audit export")

    session_id = st.session_state.get("session_id")
    if not session_id:
        st.warning("Create a session first.")
    else:
        client = _get_client()

        def fetch():
            return (
                client.audit_export_chain(session_id),
                client.audit_export_keys(),
            )

        c1, c2 = st.columns(2)

        with c1:
            if st.button("Export chain.json"):
                chain, _ = fetch()
                st.download_button(
                    "Download chain.json",
                    json.dumps(chain, indent=2),
                    "chain.json",
                )

        with c2:
            if st.button("Export keys.json"):
                _, keys = fetch()
                st.download_button(
                    "Download keys.json",
                    json.dumps(keys, indent=2),
                    "keys.json",
                )

        st.divider()

        if st.button("Download audit bundle (.zip)", type="primary"):
            try:
                chain, keys = fetch()
                bundle = _make_audit_bundle_zip(session_id, chain, keys)

                st.download_button(
                    "Download audit_bundle.zip",
                    bundle,
                    "audit_bundle.zip",
                    mime="application/zip",
                )

                st.success("Audit bundle ready.")

            except Exception as e:
                st.error(str(e))

        st.code(
            "python3 tek-audit/verify_chain.py chain.json keys.json",
            language="bash",
        )
