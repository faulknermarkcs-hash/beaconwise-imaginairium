from __future__ import annotations

"""
ImaginAIrium — Governed AI Workspace (Streamlit)

Enterprise UX goals (no marketing, just utility):
- Make governance state obvious at all times (context bar).
- Keep primary workflow simple (ask → governed turn → review).
- Progressive disclosure for transparency (events/audit details when needed).
- One-click auditor handoff (demo bundle + copy instruction blocks).
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

import streamlit as st

from imaginairium.api_client import CommonsClient, CommonsError


# ---------------------------------------------------------------------------
# Defaults / Session State
# ---------------------------------------------------------------------------

_DEFAULT_COMMONS_URL = os.environ.get("COMMONS_URL", "https://beaconwise-commons.onrender.com").strip()


def ensure_state() -> None:
    st.session_state.setdefault("base_url", _DEFAULT_COMMONS_URL)
    st.session_state.setdefault("token", os.environ.get("COMMONS_TOKEN", ""))
    st.session_state.setdefault("workspace_id", os.environ.get("WORKSPACE_ID", ""))
    st.session_state.setdefault("session_id", "")
    st.session_state.setdefault("governance_mode", "Balanced")
    st.session_state.setdefault("audit_recording", True)
    st.session_state.setdefault("human_finalization_required", True)
    st.session_state.setdefault("deterministic_mode", False)
    st.session_state.setdefault("deterministic_seed", "demo-seed")

    # UI toggles
    st.session_state.setdefault("ui_show_why", True)
    st.session_state.setdefault("ui_show_changes", True)
    st.session_state.setdefault("ui_show_raw", False)

    # Current thread
    st.session_state.setdefault("messages", [])  # local display cache


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> Dict[str, Any]:
    st.sidebar.header("Connection")
    st.sidebar.text_input("Commons URL", value=st.session_state["base_url"], key="_url_in")
    st.sidebar.text_input("API Token", value=st.session_state["token"], type="password", key="_tok_in")
    st.sidebar.text_input(
        "Workspace ID (not email)",
        value=st.session_state["workspace_id"],
        key="_ws_in",
        help="Must be the workspace_id returned by Commons (e.g. ws_<uuid>). Not an email address.",
    )

    cols = st.sidebar.columns([1, 1])

    with cols[0]:
        if st.button("Apply connection"):
            base_url = st.session_state["_url_in"].strip() or _DEFAULT_COMMONS_URL
            token = st.session_state["_tok_in"].strip()
            workspace_id = st.session_state["_ws_in"].strip()
            # Guard: users frequently paste email here; block obvious mistakes.
            if "@" in workspace_id and not workspace_id.startswith("ws_"):
                st.sidebar.error(
                    "Workspace ID looks like an email. Click ‘Bootstrap workspace’ or paste the workspace_id returned by Commons."
                )
                st.stop()
            st.session_state["base_url"] = base_url
            st.session_state["token"] = token
            st.session_state["workspace_id"] = workspace_id

    with cols[1]:
        if st.button("Bootstrap workspace"):
            try:
                tmp_client = CommonsClient(
                    base_url=(st.session_state["_url_in"].strip() or _DEFAULT_COMMONS_URL),
                    bearer_token="",
                )
                # If the user typed an email into the Workspace ID field, treat it as created_by.
                created_by = (st.session_state.get("_ws_in") or "").strip() or "public@example.com"
                resp = tmp_client.create_workspace(name="Public Workspace", created_by=created_by)
                wsid = (resp.get("workspace_id") or resp.get("id") or "").strip()
                tok = (resp.get("workspace_token") or resp.get("token") or "").strip()
                if not wsid or not tok:
                    st.sidebar.error("Commons did not return workspace_id + workspace_token.")
                else:
                    st.session_state["workspace_id"] = wsid
                    st.session_state["token"] = tok
                    st.session_state["session_id"] = ""
                    st.sidebar.success("Workspace bootstrapped ✓")
            except CommonsError as e:
                st.sidebar.error(str(e))

    st.sidebar.header("Governance Controls")
    st.session_state["governance_mode"] = st.sidebar.selectbox(
        "Governance mode",
        ["Strict", "Balanced", "Fast"],
        index=["Strict", "Balanced", "Fast"].index(st.session_state.get("governance_mode", "Balanced")),
    )
    st.session_state["audit_recording"] = st.sidebar.toggle(
        "Record audit trail (EPACK)", value=st.session_state.get("audit_recording", True)
    )
    st.session_state["human_finalization_required"] = st.sidebar.toggle(
        "Require human finalization", value=st.session_state.get("human_finalization_required", True)
    )

    st.sidebar.subheader("Determinism (tester mode)")
    st.session_state["deterministic_mode"] = st.sidebar.toggle(
        "Deterministic demo mode",
        value=st.session_state.get("deterministic_mode", False),
        help="Best-effort reproducibility. Locks the guided scenario seed and displays it in exports.",
    )
    st.session_state["deterministic_seed"] = st.sidebar.text_input(
        "Seed",
        value=st.session_state.get("deterministic_seed", "demo-seed"),
        disabled=not st.session_state["deterministic_mode"],
        help="If enabled, the guided session uses this seed in the scenario id/title.",
    )

    st.sidebar.subheader("Transparency")
    st.session_state["ui_show_why"] = st.sidebar.toggle(
        "Show “Why this answer?”", value=st.session_state.get("ui_show_why", True)
    )
    st.session_state["ui_show_changes"] = st.sidebar.toggle(
        "Show “What changed?”", value=st.session_state.get("ui_show_changes", True)
    )
    st.session_state["ui_show_raw"] = st.sidebar.toggle(
        "Show raw JSON metadata", value=st.session_state.get("ui_show_raw", False)
    )

    with st.sidebar.expander("Trust scope (read this)", expanded=False):
        st.markdown(
            """
This UI is a *governed workspace* front-end. It does not claim the model is trustworthy.
Trust is earned through **auditability**, **evidence routing**, and **human finalization**.
"""
        )

    return {
        "base_url": st.session_state["base_url"],
        "token": st.session_state["token"],
        "workspace_id": st.session_state["workspace_id"],
    }


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------

def _json_block(obj: Any) -> None:
    st.code(json.dumps(obj, indent=2, sort_keys=True), language="json")


def _top_context_bar() -> None:
    cols = st.columns([2, 2, 2, 2])
    cols[0].metric("Mode", st.session_state.get("governance_mode", "Balanced"))
    cols[1].metric("Audit", "ON" if st.session_state.get("audit_recording", True) else "OFF")
    cols[2].metric("Human finalize", "ON" if st.session_state.get("human_finalization_required", True) else "OFF")
    sid = (st.session_state.get("session_id") or "").strip()
    cols[3].metric("Session", sid if sid else "—")


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="ImaginAIrium — Governed AI Workspace", layout="wide")
    ensure_state()

    render_sidebar()
    _top_context_bar()

    # Build a client from current state
    client = CommonsClient(
        base_url=st.session_state["base_url"],
        bearer_token=st.session_state["token"],
    )

    # Session controls (manual)
    st.header("Session")

    c1, c2 = st.columns([2, 3])
    with c1:
        st.text_input("Session ID", value=st.session_state.get("session_id", ""), key="_sid_in")
    with c2:
        if st.button("Create session"):
            ws = (st.session_state.get("workspace_id") or "").strip()
            if not ws:
                st.error("Set Workspace ID first (or click Bootstrap workspace).")
            elif "@" in ws and not ws.startswith("ws_"):
                st.error("Workspace ID looks like an email. Click ‘Bootstrap workspace’ or paste a real workspace_id.")
            else:
                try:
                    resp = client.start_session(space_id=ws, title="Manual session")
                    sid = (resp.get("session_id") or resp.get("id") or "").strip()
                    if not sid:
                        st.error("Commons did not return a session_id.")
                    else:
                        st.session_state["session_id"] = sid
                        st.success(f"Session created: {sid}")
                except CommonsError as e:
                    st.error(str(e))

    if st.button("Load messages"):
        sid = (st.session_state.get("_sid_in") or "").strip()
        if sid:
            st.session_state["session_id"] = sid
            st.success("Session ID set.")
        else:
            st.warning("Enter a session id.")

    st.divider()

    # -----------------------------------------------------------------------
    # Ask / Challenge / Evidence
    # -----------------------------------------------------------------------
    st.header("Ask / Challenge / Evidence")

    prompt = st.text_area("Your input", key="_prompt_in", height=120)

    role = st.selectbox("Role", ["Contributor", "Reviewer", "Auditor"], index=0)
    mtype = st.selectbox("Type", ["comment", "challenge", "evidence"], index=0)

    cA, cB, cC = st.columns([2, 2, 2])
    send = cA.button("Run governed turn")
    evidence_only = cB.button("Evidence-only")
    alt = cC.button("Alternate perspective")

    if send or evidence_only or alt:
        sid = (st.session_state.get("session_id") or "").strip()
        if not prompt.strip():
            st.warning("Enter a prompt.")
        else:
            try:
                # Auto-create a session if missing (prevents UX dead-end)
                if not sid:
                    ws = (st.session_state.get("workspace_id") or "").strip()
                    if not ws:
                        st.error("Set Workspace ID (or click Bootstrap workspace) first.")
                        st.stop()
                    if "@" in ws and not ws.startswith("ws_"):
                        st.error("Workspace ID looks like an email. Click ‘Bootstrap workspace’ or paste a real workspace_id.")
                        st.stop()
                    sresp = client.start_session(space_id=ws, title="Auto session")
                    sid = (sresp.get("session_id") or sresp.get("id") or "").strip()
                    if not sid:
                        st.error("Commons did not return a session_id.")
                        st.stop()
                    st.session_state["session_id"] = sid

                if evidence_only:
                    role2, mtype2 = "Evidence", "evidence"
                elif alt:
                    role2, mtype2 = "Challenger", "challenge"
                else:
                    role2, mtype2 = role, mtype

                resp = client.run_governed_turn(
                    session_id=sid,
                    user_input=prompt.strip(),
                    role=role2,
                    mtype=mtype2,
                    governance_mode=st.session_state.get("governance_mode", "Balanced"),
                    record_audit_trail=st.session_state.get("audit_recording", True),
                    require_human_finalization=st.session_state.get("human_finalization_required", True),
                    deterministic_mode=st.session_state.get("deterministic_mode", False),
                    deterministic_seed=st.session_state.get("deterministic_seed", "demo-seed"),
                )

                # Display response
                st.subheader("Governed result")
                if isinstance(resp, dict):
                    # Common keys: output/answer/result, events/audit
                    answer = resp.get("answer") or resp.get("output") or resp.get("result") or ""
                    if answer:
                        st.markdown(answer)
                    else:
                        st.info("No answer field found. Showing raw response below.")

                    if st.session_state.get("ui_show_raw", False):
                        st.caption("Raw response")
                        _json_block(resp)
                else:
                    st.write(resp)

            except CommonsError as e:
                st.error(str(e))

    st.divider()
    st.caption("ImaginAIrium — governed workspace UI")


if __name__ == "__main__":
    main()
