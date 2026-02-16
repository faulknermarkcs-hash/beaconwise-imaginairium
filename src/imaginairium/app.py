from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, Optional

import streamlit as st

# IMPORTANT: absolute import (Render/Streamlit runs this as a script)
from imaginairium.api_client import CommonsClient, CommonsError


# -----------------------------
# Defaults
# -----------------------------

DEFAULT_COMMONS_URL = os.environ.get("COMMONS_URL", "https://beaconwise-commons.onrender.com").strip()

DEFAULT_PROVIDERS = os.environ.get("PROVIDER_LABELS", "openai · groq · deepseek").strip()
DEFAULT_MODE = os.environ.get("DEFAULT_GOV_MODE", "Balanced").strip()  # Strict | Balanced | Fast

APP_TITLE = "ImaginAIrium — Governed AI\nWorkspace"
APP_SUBTITLE = "Multi-AI deliberation with verifiable audit artifacts. (No sales pitch; just controls + evidence.)"


# -----------------------------
# Session state init
# -----------------------------

def init_state() -> None:
    st.session_state.setdefault("base_url", DEFAULT_COMMONS_URL)
    st.session_state.setdefault("token", os.environ.get("COMMONS_TOKEN", ""))
    st.session_state.setdefault("workspace_id", os.environ.get("WORKSPACE_ID", ""))
    st.session_state.setdefault("session_id", "")
    st.session_state.setdefault("mode", DEFAULT_MODE)

    st.session_state.setdefault("record_audit", True)
    st.session_state.setdefault("require_human_finalize", True)

    st.session_state.setdefault("deterministic_mode", False)
    st.session_state.setdefault("seed", "demo-seed")

    # UI cache / display
    st.session_state.setdefault("last_turn", None)
    st.session_state.setdefault("last_error", "")
    st.session_state.setdefault("messages_loaded", False)


# -----------------------------
# UI Styling (to match screenshot)
# -----------------------------

def inject_css() -> None:
    st.markdown(
        """
<style>
/* tighten overall vertical whitespace */
.block-container { padding-top: 2rem; padding-bottom: 2rem; }

/* make headings feel like a product console */
h1 { line-height: 1.05; letter-spacing: -0.02em; }
h2, h3 { letter-spacing: -0.01em; }

/* "status chips" */
.bw-chip {
  display: inline-block;
  padding: 0.20rem 0.55rem;
  border-radius: 999px;
  background: rgba(255, 255, 255, 0.06);
  border: 1px solid rgba(255, 255, 255, 0.10);
  font-size: 0.85rem;
  margin-right: 0.35rem;
  margin-bottom: 0.25rem;
}
.bw-chip strong { opacity: 0.9; margin-right: 0.35rem; }
.bw-chip .ok { color: #7ee787; font-weight: 700; }
.bw-chip .warn { color: #ffa657; font-weight: 700; }
.bw-chip .bad { color: #ff7b72; font-weight: 700; }

/* section dividers (thin rule like screenshot) */
.bw-hr {
  height: 1px;
  background: rgba(255,255,255,0.10);
  border: none;
  margin: 1rem 0 1rem 0;
}

/* buttons a bit more "enterprise" */
.stButton button {
  border-radius: 10px !important;
  padding: 0.6rem 1rem !important;
  font-weight: 600 !important;
}

/* make text inputs / areas match */
textarea, input {
  border-radius: 12px !important;
}

/* reduce tab padding a bit */
.stTabs [data-baseweb="tab"] { padding-top: 10px; padding-bottom: 10px; }

/* small caption style */
.bw-muted { opacity: 0.8; font-size: 0.92rem; }
</style>
""",
        unsafe_allow_html=True,
    )


# -----------------------------
# Helpers
# -----------------------------

def looks_like_email(s: str) -> bool:
    s = (s or "").strip()
    return "@" in s and not s.startswith("ws_")

def must_have_workspace_id() -> Optional[str]:
    ws = (st.session_state.get("workspace_id") or "").strip()
    if not ws:
        st.error("Set Workspace ID (or click Bootstrap workspace) first.")
        return None
    if looks_like_email(ws):
        st.error("Workspace ID looks like an email. Click ‘Bootstrap workspace’ or paste a real workspace_id.")
        return None
    return ws

def client() -> CommonsClient:
    return CommonsClient(
        base_url=(st.session_state.get("base_url") or DEFAULT_COMMONS_URL).strip(),
        bearer_token=(st.session_state.get("token") or "").strip(),
    )

def status_chip(label: str, value_html: str) -> str:
    return f'<span class="bw-chip"><strong>{label}</strong>{value_html}</span>'

def top_status_row() -> None:
    sid = (st.session_state.get("session_id") or "").strip()
    mode = (st.session_state.get("mode") or "Balanced").strip()
    audit = st.session_state.get("record_audit", True)
    human = st.session_state.get("require_human_finalize", True)

    sid_v = sid if sid else "—"
    mode_v = f'<span class="bw-chip">{mode}</span>'  # mode already shown as chip-like label in screenshot

    chips = []
    chips.append(status_chip("Session:", sid_v))
    chips.append(status_chip("Mode:", mode))
    chips.append(status_chip("Providers:", DEFAULT_PROVIDERS))
    chips.append(status_chip("Audit:", '<span class="ok">✓</span>' if audit else '<span class="warn">OFF</span>'))
    chips.append(status_chip("Finalize:", f'Human <span class="ok">✓</span>' if human else '<span class="warn">OFF</span>'))

    st.markdown(" ".join(chips), unsafe_allow_html=True)

def thin_divider() -> None:
    st.markdown('<hr class="bw-hr">', unsafe_allow_html=True)

def json_panel(obj: Any, title: str = "Raw JSON") -> None:
    with st.expander(title, expanded=False):
        st.code(json.dumps(obj, indent=2, sort_keys=True), language="json")


# -----------------------------
# Sidebar: connection + controls
# -----------------------------

def sidebar() -> None:
    with st.sidebar:
        st.header("Connection")

        st.text_input("Commons URL", value=st.session_state["base_url"], key="_url_in")
        st.text_input("API Token", value=st.session_state["token"], type="password", key="_tok_in")
        st.text_input(
            "Workspace ID (not email)",
            value=st.session_state["workspace_id"],
            key="_ws_in",
            help="Must be the workspace_id returned by Commons (e.g. ws_<uuid>). Not an email address.",
        )

        c1, c2 = st.columns(2)
        with c1:
            if st.button("Apply connection"):
                base_url = (st.session_state["_url_in"] or "").strip() or DEFAULT_COMMONS_URL
                tok = (st.session_state["_tok_in"] or "").strip()
                ws = (st.session_state["_ws_in"] or "").strip()

                if looks_like_email(ws):
                    st.error("Workspace ID looks like an email. Use ‘Bootstrap workspace’ or paste a real workspace_id.")
                    st.stop()

                st.session_state["base_url"] = base_url
                st.session_state["token"] = tok
                st.session_state["workspace_id"] = ws

        with c2:
            if st.button("Bootstrap workspace"):
                try:
                    tmp = CommonsClient(base_url=((st.session_state["_url_in"] or "").strip() or DEFAULT_COMMONS_URL), bearer_token="")
                    created_by = (st.session_state.get("_ws_in") or "").strip() or "public@example.com"
                    resp = tmp.create_workspace(name="Public Workspace", created_by=created_by)
                    wsid = (resp.get("workspace_id") or resp.get("id") or "").strip()
                    tok = (resp.get("workspace_token") or resp.get("token") or "").strip()
                    if not wsid or not tok:
                        st.error("Commons did not return workspace_id + workspace_token.")
                        st.stop()
                    st.session_state["workspace_id"] = wsid
                    st.session_state["token"] = tok
                    st.session_state["session_id"] = ""
                    st.success("Workspace bootstrapped ✓")
                except CommonsError as e:
                    st.error(str(e))

        st.header("Governance Controls")
        st.selectbox("Governance mode", ["Strict", "Balanced", "Fast"], index=["Strict","Balanced","Fast"].index(st.session_state["mode"]), key="mode")

        st.toggle("Record audit trail (EPACK)", value=st.session_state["record_audit"], key="record_audit")
        st.toggle("Require human finalization", value=st.session_state["require_human_finalize"], key="require_human_finalize")

        st.subheader("Determinism (tester mode)")
        st.toggle("Deterministic demo mode", value=st.session_state["deterministic_mode"], key="deterministic_mode")
        st.text_input("Seed", value=st.session_state["seed"], key="seed", disabled=not st.session_state["deterministic_mode"])

        with st.expander("Regulator demo checklist", expanded=False):
            st.markdown(
                "- Demonstrate **audit recording ON**\n"
                "- Show **human finalization required**\n"
                "- Run **Evidence-only** and show citations/links\n"
                "- Show **Audit & Export** tab contents\n"
                "- Export a JSON bundle for reviewer handoff\n"
            )


# -----------------------------
# Workspace tab content
# -----------------------------

def workspace_tab() -> None:
    st.subheader("Session")

    # session controls row
    r1 = st.columns([2, 3, 2, 2])
    with r1[0]:
        st.text_input("Session ID", value=st.session_state.get("session_id", ""), key="_sid_in")
    with r1[1]:
        st.text_input("Title (optional)", value="", key="_title_in")
    with r1[2]:
        if st.button("Create session", use_container_width=True):
            ws = must_have_workspace_id()
            if not ws:
                return
            try:
                resp = client().start_session(space_id=ws, title=(st.session_state.get("_title_in") or "Session"))
                sid = (resp.get("session_id") or resp.get("id") or "").strip()
                if not sid:
                    st.error("Commons did not return a session_id.")
                    return
                st.session_state["session_id"] = sid
                st.success(f"Session created: {sid}")
            except CommonsError as e:
                st.error(str(e))
    with r1[3]:
        if st.button("Load messages", use_container_width=True):
            sid = (st.session_state.get("_sid_in") or "").strip()
            if not sid:
                st.warning("Enter a session id.")
                return
            st.session_state["session_id"] = sid
            st.session_state["messages_loaded"] = True
            st.success("Session loaded.")

    thin_divider()

    st.subheader("Ask / Challenge / Evidence")

    prompt = st.text_area("Your input", value="", height=120, key="_prompt_in")

    c2 = st.columns([2, 2, 2])
    role = st.selectbox("Role", ["Contributor", "Reviewer", "Auditor"], index=0, key="_role_in")
    mtype = st.selectbox("Type", ["comment", "challenge", "evidence"], index=0, key="_type_in")

    run_btn = c2[0].button("Run governed turn", use_container_width=True)
    ev_btn = c2[1].button("Evidence-only", use_container_width=True)
    alt_btn = c2[2].button("Alternate perspective", use_container_width=True)

    if run_btn or ev_btn or alt_btn:
        if not prompt.strip():
            st.warning("Enter a prompt.")
            return

        # auto session create if missing (enterprise demo UX)
        sid = (st.session_state.get("session_id") or "").strip()
        if not sid:
            ws = must_have_workspace_id()
            if not ws:
                return
            try:
                resp = client().start_session(space_id=ws, title="Auto session")
                sid = (resp.get("session_id") or resp.get("id") or "").strip()
                if not sid:
                    st.error("Commons did not return a session_id.")
                    return
                st.session_state["session_id"] = sid
            except CommonsError as e:
                st.error(str(e))
                return

        if ev_btn:
            role2, type2 = "Evidence", "evidence"
        elif alt_btn:
            role2, type2 = "Challenger", "challenge"
        else:
            role2, type2 = role, mtype

        try:
            resp = client().run_governed_turn(
                session_id=sid,
                user_input=prompt.strip(),
                role=role2,
                mtype=type2,
                governance_mode=st.session_state.get("mode", "Balanced"),
                record_audit_trail=st.session_state.get("record_audit", True),
                require_human_finalization=st.session_state.get("require_human_finalize", True),
                deterministic_mode=st.session_state.get("deterministic_mode", False),
                deterministic_seed=st.session_state.get("seed", "demo-seed"),
            )
            st.session_state["last_turn"] = resp
        except CommonsError as e:
            st.session_state["last_error"] = str(e)
            st.error(str(e))
            return

    # Show last turn result
    last = st.session_state.get("last_turn")
    if last:
        thin_divider()
        st.subheader("Governed result")

        answer = ""
        if isinstance(last, dict):
            answer = last.get("answer") or last.get("output") or last.get("result") or ""
        if answer:
            st.markdown(answer)
        else:
            st.info("No answer field found. Showing raw response.")
            json_panel(last, "Raw response (no answer field)")

        # Optional transparency panels
        if isinstance(last, dict):
            # Common keys across builds: evidence, citations, audit, events, decision, etc.
            if last.get("evidence") or last.get("citations"):
                json_panel({"evidence": last.get("evidence"), "citations": last.get("citations")}, "Evidence & citations")

            if last.get("audit") or last.get("events"):
                json_panel({"audit": last.get("audit"), "events": last.get("events")}, "Audit / events")


# -----------------------------
# Audit & Export tab content
# -----------------------------

def audit_export_tab() -> None:
    st.subheader("Audit & Export")

    last = st.session_state.get("last_turn")
    sid = (st.session_state.get("session_id") or "").strip()

    st.markdown('<div class="bw-muted">For regulator demos: export the last turn bundle + show audit flags in the status bar.</div>', unsafe_allow_html=True)
    thin_divider()

    if not last:
        st.info("No governed turn yet. Run one in the Workspace tab to generate an audit bundle.")
        return

    st.markdown("### Current bundle")
    json_panel(
        {
            "workspace_id": st.session_state.get("workspace_id"),
            "session_id": sid,
            "mode": st.session_state.get("mode"),
            "record_audit": st.session_state.get("record_audit"),
            "require_human_finalize": st.session_state.get("require_human_finalize"),
            "turn": last,
        },
        "View bundle JSON",
    )

    # downloadable export
    bundle_bytes = json.dumps(
        {
            "workspace_id": st.session_state.get("workspace_id"),
            "session_id": sid,
            "mode": st.session_state.get("mode"),
            "record_audit": st.session_state.get("record_audit"),
            "require_human_finalize": st.session_state.get("require_human_finalize"),
            "turn": last,
        },
        indent=2,
        sort_keys=True,
    ).encode("utf-8")

    st.download_button(
        "Download audit bundle (JSON)",
        data=bundle_bytes,
        file_name=f"audit_bundle_{sid or 'no_session'}.json",
        mime="application/json",
        use_container_width=True,
    )

    thin_divider()

    st.markdown("### Demo script (copy/paste)")
    st.code(
        "\n".join(
            [
                "1) Confirm status bar shows Audit ✓ and Finalize Human ✓",
                "2) Run an Evidence-only query, show citations/evidence panel",
                "3) Run an Alternate perspective query, show governance output",
                "4) Download audit bundle JSON and hand to reviewer",
            ]
        ),
        language="text",
    )


# -----------------------------
# About tab content
# -----------------------------

def about_tab() -> None:
    st.subheader("About")
    st.markdown(
        """
**ImaginAIrium** is a governed workspace UI.

- It does *not* claim model truth.
- It makes **auditability**, **evidence**, and **human finalization** visible and enforceable.
- It is designed for **review**, **oversight**, and **exportable artifacts**.

**Regulator legibility**
- Mode + audit flags always visible
- One-click export bundle
- Evidence-only and challenger modes are first-class

**Enterprise posture**
- Clear separation of workspace/session
- Predictable flows (no dead ends)
- Low cognitive load UI
"""
    )


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    st.set_page_config(page_title="ImaginAIrium — Governed AI Workspace", layout="wide")
    init_state()
    inject_css()
    sidebar()

    # Title / subtitle like screenshot
    st.markdown(f"# {APP_TITLE}")
    st.markdown(f'<div class="bw-muted">{APP_SUBTITLE}</div>', unsafe_allow_html=True)

    # status row like screenshot
    st.write("")  # small spacing
    top_status_row()
    thin_divider()

    tabs = st.tabs(["Workspace", "Audit & Export", "About"])

    with tabs[0]:
        workspace_tab()

    with tabs[1]:
        audit_export_tab()

    with tabs[2]:
        about_tab()


if __name__ == "__main__":
    main()
