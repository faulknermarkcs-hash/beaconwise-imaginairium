from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import requests


class CommonsError(RuntimeError):
    pass


# Legacy compat — kept for any callers that still use ClientConfig
@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    token: str


class CommonsClient:
    def __init__(
        self,
        base_url: str,
        bearer_token: str = "",
        timeout_s: int = 20,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._token = bearer_token or ""
        self._timeout = timeout_s

    # ------------------------------------------------------------------
    # Internal HTTP helpers
    # ------------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        """Return headers for authenticated requests.

        IMPORTANT: Do NOT send an Authorization header when token is empty.
        Some gateways treat an empty Bearer token as an explicit (invalid) token
        and will reject even endpoints intended to be unauthenticated (bootstrap).
        """
        h: Dict[str, str] = {}
        tok = (self._token or "").strip()
        if tok:
            h["Authorization"] = f"Bearer {tok}"
        return h

    def _url(self, path: str) -> str:
        return f"{self._base}{path}"

    def _raise(self, r: requests.Response) -> None:
        try:
            detail = r.json()
        except Exception:
            detail = {"detail": r.text}
        raise CommonsError(f"HTTP {r.status_code}: {detail}")

    def _get(self, path: str) -> requests.Response:
        r = requests.get(self._url(path), headers=self._headers(), timeout=self._timeout)
        if r.status_code >= 400:
            self._raise(r)
        return r

    def _post(self, path: str, payload: Dict[str, Any]) -> requests.Response:
        r = requests.post(self._url(path), headers=self._headers(), json=payload, timeout=self._timeout)
        if r.status_code >= 400:
            self._raise(r)
        return r

    def _post_noauth(self, path: str, payload: Dict[str, Any]) -> requests.Response:
        """POST without authentication headers (for bootstrap endpoints)."""
        r = requests.post(self._url(path), json=payload, timeout=self._timeout)
        if r.status_code >= 400:
            self._raise(r)
        return r

    # ------------------------------------------------------------------
    # Workspaces
    # ------------------------------------------------------------------

    def create_workspace(
        self,
        name: str,
        created_by: str,
        policy: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        POST /workspaces/

        Bootstrap endpoint: no prior token required.
        Server issues a scoped token for the creator.
        GW-03: created_by accepted here ONLY because no token exists yet.
        """
        payload: Dict[str, Any] = {"name": name, "created_by": created_by}
        if policy:
            payload["policy"] = policy
        return self._post_noauth("/workspaces/", payload).json()

    # Legacy alias
    def bootstrap_workspace(self, created_by: str, name: str = "", **kwargs: Any) -> Dict[str, Any]:
        return self.create_workspace(name=name or "Workspace", created_by=created_by, **kwargs)

    def list_workspaces(self) -> List[Dict[str, Any]]:
        return self._get("/workspaces/").json()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def create_session(
        self,
        workspace_id: str,
        goal: str,
        title: str = "",
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"workspace_id": workspace_id, "goal": goal}
        if title:
            payload["title"] = title
        return self._post("/sessions/", payload).json()

    # Legacy alias
    def start_session(self, space_id: str, title: str = "") -> Dict[str, Any]:
        # Server accepts either goal/title depending on version.
        # Use a safe default goal.
        return self.create_session(workspace_id=space_id, goal="governed session", title=title or "Session")

    def get_session(self, session_id: str) -> Dict[str, Any]:
        return self._get(f"/sessions/{session_id}").json()

    def list_sessions(self, workspace_id: str) -> List[Dict[str, Any]]:
        return self._get(f"/workspaces/{workspace_id}/sessions").json()

    # ------------------------------------------------------------------
    # Messages / Turns
    # ------------------------------------------------------------------

    def post_message(
        self,
        session_id: str,
        role: str,
        mtype: str,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "session_id": session_id,
            "role": role,
            "type": mtype,
            "content": content,
        }
        if metadata:
            payload["metadata"] = metadata
        return self._post("/messages/", payload).json()

    def run_governed_turn(
        self,
        session_id: str,
        user_input: str,
        role: str = "Contributor",
        mtype: str = "comment",
        governance_mode: str = "Balanced",
        record_audit_trail: bool = True,
        require_human_finalization: bool = True,
        deterministic_mode: bool = False,
        deterministic_seed: str = "demo-seed",
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "session_id": session_id,
            "input": user_input,
            "role": role,
            "type": mtype,
            "governance_mode": governance_mode,
            "record_audit_trail": record_audit_trail,
            "require_human_finalization": require_human_finalization,
            "deterministic_mode": deterministic_mode,
            "deterministic_seed": deterministic_seed,
        }
        return self._post("/turns/run", payload).json()


def client_from_env() -> CommonsClient:
    base = os.environ.get("COMMONS_URL", "").strip()
    tok = os.environ.get("COMMONS_TOKEN", "").strip()
    if not base:
        raise CommonsError("COMMONS_URL is not set")
    return CommonsClient(base_url=base, bearer_token=tok)
