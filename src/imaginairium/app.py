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

from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

import streamlit as st

from imaginairium.api_client import CommonsClient

# Resolve Commons URL: env var wins over hardcoded localhost.
# Render sets IMAGINAIRIUM_COMMONS_URL; COMMONS_PUBLIC_URL is a fallback.
_DEFAULT_COMMONS_URL = (
    os.environ.get("IMAGINAIRIUM_COMMONS_URL")
    or os.environ.get("COMMONS_PUBLIC_URL")
    or "http://127.0.0.1:8000"
)


def _get_client() -> CommonsClient:
    base_url = st.session_state.get("base_url") or _DEFAULT_COMMONS_URL
    token = st.session_state.get("token") or ""
    return CommonsClient(base_url=base_url, bearer_token=token)


def _render_response(title: str, data: Dict[str, Any]) -> None:
    st.markdown(f"#### {title}")
    st.code(json.dumps(data, indent=2, sort_keys=True), language="json")


# ---------------------------------------------------------------------------
# Session state initialization — runs once per session.
# Ensures env-var URL wins even if Streamlit has cached "localhost" in session state.
# This must run BEFORE any st.text_input with key="base_url" renders.
# ---------------------------------------------------------------------------
_is_localhost = lambda url: not url or "127.0.0.1" in url or "localhost" in url

if _is_localhost(st.session_state.get("base_url")) and not _is_localhost(_DEFAULT_COMMONS_URL):
    st.session_state["base_url"] = _DEFAULT_COMMONS_URL


st.set_page_config(page_title="ImaginAIrium — Governed Co-Creation", layout="wide")
st.title("ImaginAIrium")
st.caption("MVP vertical slice: Workspaces → Sessions → Send & Checkpoint → Export chain/keys")


with st.sidebar:
    st.subheader("Connection")
    st.text_input("Commons API base URL", key="base_url", value=st.session_state.get("base_url", _DEFAULT_COMMONS_URL))
    st.text_input("Bearer token", key="token", type="password", value=st.session_state.get("token", ""))
    st.divider()
    st.subheader("Active IDs")
    st.text_input("Workspace ID", key="workspace_id", value=st.session_state.get("workspace_id", ""))
    st.text_input("Session ID", key="session_id", value=st.session_state.get("session_id", ""))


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
                st.session_state.workspace_id = res.get("workspace_id") or st.session_state.get("workspace_id", "")
                # commons may return a token for the creator in some configurations
                maybe_token = res.get("workspace_token") or res.get("token") or res.get("bearer_token")
                if maybe_token and not st.session_state.get("token"):
                    st.session_state.token = maybe_token
                _render_response("Workspace created", res)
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
                st.session_state.session_id = res.get("session_id") or st.session_state.get("session_id", "")
                _render_response("Session created", res)
            except Exception as e:
                st.error(str(e))

        session_id = st.session_state.get("session_id") or ""
        st.divider()
        if not session_id:
            st.caption("Create a session to start sending messages.")
        else:
            st.markdown(f"**Active session:** `{session_id}`")
            message = st.text_area("Message", height=140, placeholder="Write something to test the governed loop...")

            b1, b2, b3 = st.columns([1, 1, 2])
            with b1:
                if st.button("Send", use_container_width=True):
                    try:
                        client = _get_client()
                        res = client.post_message(session_id=session_id, content=message)
                        _render_response("Message accepted", res)
                    except Exception as e:
                        st.error(str(e))

            with b2:
                if st.button("Send & Checkpoint", type="primary", use_container_width=True):
                    try:
                        client = _get_client()
                        send_res = client.post_message(session_id=session_id, content=message)
                        cp_res = client.checkpoint_publish(session_id=session_id)
                        _render_response("Message accepted", send_res)
                        _render_response("Checkpoint published", cp_res)
                    except Exception as e:
                        st.error(str(e))

            with b3:
                if st.button("Refresh message history", use_container_width=True):
                    try:
                        client = _get_client()
                        res = client.list_session_messages(session_id=session_id)
                        _render_response("Messages", res)
                    except Exception as e:
                        st.error(str(e))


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
        c1, c2 = st.columns(2)

        with c1:
            if st.button("Export chain.json", use_container_width=True):
                try:
                    chain = client.audit_export_chain(session_id=session_id)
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
                    keys = client.audit_export_keys()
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
        st.markdown("#### External verification")
        st.code(
            """# From the repo root (where tek-audit/ exists):
python3 tek-audit/verify_chain.py chain.json keys.json
""",
            language="bash",
        )
