from __future__ import annotations

"""
ImaginAIrium (MVP vertical slice)

Streamlit UI that talks to the Commons FastAPI server.
Includes TEK audit bundle export.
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
# Env defaults
# ---------------------------------------------------------------------------

_DEFAULT_COMMONS_URL = (
    os.environ.get("IMAGINAIRIUM_COMMONS_URL")
    or os.environ.get("COMMONS_PUBLIC_URL")
    or "http://127.0.0.1:8000"
)

_is_localhost = lambda url: not url or "127.0.0.1" in url or "localhost" in url


# ---------------------------------------------------------------------------
# Session staging helpers
# ---------------------------------------------------------------------------

def _flush_staged():
    for field in ("workspace_id", "session_id", "token", "base_url"):
        k = f"_stage_{field}"
        if k in st.session_state:
            st.session_state[field] = st.session_state.pop(k)

    if _is_localhost(st.session_state.get("base_url")) and not _is_localhost(_DEFAULT_COMMONS_URL):
        st.session_state["base_url"] = _DEFAULT_COMMONS_URL


def _stage(field: str, value: Any):
    if value:
        st.session_state[f"_stage_{field}"] = value


_flush_staged()


# ---------------------------------------------------------------------------
# Commons client
# ---------------------------------------------------------------------------

def _get_client() -> CommonsClient:
    base_url = st.session_state.get("base_url") or _DEFAULT_COMMONS_URL
    token = st.session_state.get("token") or ""
    return CommonsClient(base_url=base_url, bearer_token=token)


def _render_response(title: str, data: Dict[str, Any]):
    st.markdown(f"#### {title}")
    st.code(json.dumps(data, indent=2), language="json")


# ---------------------------------------------------------------------------
# Audit helpers
# ---------------------------------------------------------------------------

def _audit_report_text(session_id: str, chain: Dict[str, Any], keys: Dict[str, Any]) -> str:
    blocks = chain.get("blocks", []) or []
    signer_set = sorted({b.get("signer") for b in blocks if b.get("signer")})
    signed_count = sum(1 for b in blocks if b.get("signature"))

    now = datetime.now(timezone.utc).isoformat()

    return "\n".join([
        "TEK Audit Bundle Report",
        "=" * 70,
        f"Session ID: {session_id}",
        f"Generated: {now}",
        "",
        f"Blocks: {len(blocks)}",
        f"Signed blocks: {signed_count}",
        f"Distinct signers: {len(signer_set)}",
        "",
        "Verify locally:",
        "python3 tek-audit/verify_chain.py chain.json keys.json",
    ])


def _make_audit_bundle_zip(session_id: str, chain: Dict[str, Any], keys: Dict[str, Any]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("chain.json", json.dumps(chain, indent=2))
        z.writestr("keys.json", json.dumps(keys, indent=2))
        z.writestr("audit_report.txt", _audit_report_text(session_id, chain, keys))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

st.set_page_config(page_title="ImaginAIrium — Governed Co-Creation", layout="wide")
st.title("ImaginAIrium")

with st.sidebar:
    st.subheader("Connection")
    st.text_input("Commons URL", key="base_url")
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

    if st.button("Create workspace"):
        try:
            res = _get_client().create_workspace(ws_name, created_by)
            _stage("workspace_id", res.get("workspace_id"))
            _stage("token", res.get("workspace_token"))
            _render_response("Workspace created", res)
            st.rerun()
        except Exception as e:
            st.error(str(e))


# ---------------------------------------------------------------------------
# SESSION
# ---------------------------------------------------------------------------

with tab_session:
    ws_id = st.session_state.get("workspace_id")
    if not ws_id:
        st.warning("Create/select workspace first.")
    else:
        if st.button("Create session"):
            res = _get_client().create_session(ws_id)
            _stage("session_id", res.get("session_id"))
            _render_response("Session created", res)
            st.rerun()

        session_id = st.session_state.get("session_id")
        if session_id:
            message = st.text_area("Message")
            role = st.selectbox("Role", ["Primary", "Challenger", "Evidence", "Arbiter", "Contributor"])
            message_type = st.selectbox("Type", ["proposal", "challenge", "evidence", "arbitration", "comment"])

            if st.button("Send"):
                res = _get_client().post_message(session_id, message, role, message_type=message_type)
                _render_response("Message", res)

            if st.button("Send & Checkpoint"):
                client = _get_client()
                client.post_message(session_id, message, role, message_type=message_type)
                cp = client.checkpoint_publish(session_id)
                _render_response("Checkpoint", cp)


# ---------------------------------------------------------------------------
# AUDIT TAB
# ---------------------------------------------------------------------------

with tab_audit:
    session_id = st.session_state.get("session_id")
    if not session_id:
        st.warning("Create session first.")
    else:
        client = _get_client()

        if st.button("Download chain.json"):
            chain = client.audit_export_chain(session_id)
            st.download_button("Download", json.dumps(chain), "chain.json")

        if st.button("Download keys.json"):
            keys = client.audit_export_keys()
            st.download_button("Download", json.dumps(keys), "keys.json")

        st.divider()

        if st.button("Download audit bundle (.zip)", type="primary"):
            chain = client.audit_export_chain(session_id)
            keys = client.audit_export_keys()
            bundle = _make_audit_bundle_zip(session_id, chain, keys)

            st.download_button(
                "Download audit_bundle.zip",
                bundle,
                "audit_bundle.zip",
                mime="application/zip",
            )

            st.success("Audit bundle ready")
