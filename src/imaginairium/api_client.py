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
        base_url: Optional[str] = None,
        bearer_token: Optional[str] = None,
        # Legacy: CommonsClient(config=ClientConfig(...))
        config: Any = None,
    ):
        if config is not None:
            self._base = getattr(config, "base_url", "").rstrip("/")
            self._token = getattr(config, "token", "")
        else:
            self._base = (base_url or os.environ.get("IMAGINAIRIUM_COMMONS_URL", "http://127.0.0.1:8000")).rstrip("/")
            self._token = bearer_token or os.environ.get("IMAGINAIRIUM_API_TOKEN", "")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    def _url(self, path: str) -> str:
        return f"{self._base}{path}"

    def _raise(self, r: requests.Response) -> None:
        try:
            detail = r.json()
        except Exception:
            detail = r.text
        raise CommonsError(f"HTTP {r.status_code}: {detail}")

    def _get(self, path: str) -> requests.Response:
        timeout_s = float(os.environ.get("IMAGINAIRIUM_HTTP_TIMEOUT_S", "60"))
        r = requests.get(self._url(path), headers=self._headers(), timeout=timeout_s)
        if r.status_code >= 400:
            self._raise(r)
        return r

    def _post(self, path: str, payload: Dict[str, Any]) -> requests.Response:
        timeout_s = float(os.environ.get("IMAGINAIRIUM_HTTP_TIMEOUT_S", "90"))
        r = requests.post(self._url(path), headers=self._headers(), json=payload, timeout=timeout_s)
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
        return self._post("/workspaces/", payload).json()

    # Legacy alias
    def bootstrap_workspace(self, created_by: str, name: str = "", **kwargs: Any) -> Dict[str, Any]:
        return self.create_workspace(name=name or "Workspace", created_by=created_by)

    def list_members(self, workspace_id: str) -> Dict[str, Any]:
        """GET /workspaces/{workspace_id}/members"""
        return self._get(f"/workspaces/{workspace_id}/members").json()

    # ------------------------------------------------------------------
    # Sessions
    # ------------------------------------------------------------------

    def create_session(
        self,
        workspace_id: str,
        goal: str = "",
        title: str = "",
    ) -> Dict[str, Any]:
        """
        POST /sessions/
        space_id = workspace_id (Commons resolves workspace from token;
        body space_id selects sub-space, defaults to workspace itself).
        """
        return self._post("/sessions/", {
            "space_id": workspace_id,
            "title": title or goal or "",
        }).json()

    # Legacy alias
    def start_session(self, space_id: str, title: str = "") -> Dict[str, Any]:
        return self.create_session(workspace_id=space_id, title=title)

    def post_message(
        self,
        session_id: str,
        content: str,
        role: str = "Contributor",
        provider: str = "human",
        model: Optional[str] = None,
        message_type: str = "comment",
    ) -> Dict[str, Any]:
        """
        POST /sessions/{session_id}/messages
        GW-03: principal_id NOT in payload — resolved from token server-side.
        RED-01: content scanned server-side before storage.
        """
        return self._post(f"/sessions/{session_id}/messages", {
            "role": role,
            "content": content,
            "provider": provider,
            "model": model,
            "message_type": message_type,
        }).json()

    def list_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        """GET /sessions/{session_id}/messages"""
        return self._get(f"/sessions/{session_id}/messages").json()

    # Legacy alias
    def list_messages(self, session_id: str) -> List[Dict[str, Any]]:
        return self.list_session_messages(session_id)

    def checkpoint_publish(self, session_id: str) -> Dict[str, Any]:
        """POST /sessions/{session_id}/checkpoints/publish"""
        return self._post(f"/sessions/{session_id}/checkpoints/publish", {}).json()

    # ------------------------------------------------------------------
    # Audit export (external verification)
    # ------------------------------------------------------------------

    def audit_export_chain(self, session_id: str) -> Dict[str, Any]:
        """
        GET /audit/chain/{session_id}
        Portable EPACK chain for external verification via tek-audit CLI.
        """
        return self._get(f"/audit/chain/{session_id}").json()

    def audit_export_keys(self) -> Dict[str, Any]:
        """
        GET /audit/keys
        Public key registry — NO private key material.
        Safe to share with external auditors.
        """
        return self._get("/audit/keys").json()


    # ------------------------------------------------------------------
    # TE-CL convenience endpoints (UI)
    # ------------------------------------------------------------------

    def get_tecl_events(self, epack_id: str, limit: int = 200) -> Dict[str, Any]:
        """Fetch recent TE-CL stage events for an EPACK id (UI convenience, not audit-grade verification)."""
        url = f"{self._base}/tecl/events/{epack_id}"
        timeout_s = float(os.environ.get("IMAGINAIRIUM_HTTP_TIMEOUT_S", "60"))
        r = requests.get(url, headers=self._headers(), params={"limit": limit}, timeout=timeout_s)
        # Commons may not implement TE-CL endpoints yet. Treat as optional telemetry.
        if r.status_code == 404:
            return {}
        if r.status_code != 200:
            raise CommonsError(f"TE-CL events fetch failed: {r.status_code} {r.text}")
        return r.json()


    def get_tecl_bundle(self, epack_id: str) -> bytes:
        """Download TE-CL artifacts ZIP for an EPACK id (UI convenience)."""
        url = f"{self._base}/tecl/bundle/{epack_id}"
        timeout_s = float(os.environ.get("IMAGINAIRIUM_HTTP_TIMEOUT_S", "90"))
        r = requests.get(url, headers=self._headers(), timeout=timeout_s)
        # Commons may not implement TE-CL endpoints yet. Treat as optional.
        if r.status_code == 404:
            return b""
        if r.status_code != 200:
            raise CommonsError(f"TE-CL bundle fetch failed: {r.status_code} {r.text}")
        return r.content


    def get_auditor_bundle(self, session_id: str) -> bytes:
        """Download a full auditor bundle ZIP in a single call."""
        r = self._get(f"/audit/bundle/{session_id}")
        return r.content

    # ------------------------------------------------------------------
    # Governed inference (INF-01 — key isolation)
    # ------------------------------------------------------------------

    def infer(
        self,
        *,
        session_id: str,
        role: str,
        prompt: str,
        system: str = "",
        provider: str = "groq",
        model: Optional[str] = None,
        message_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        POST /sessions/{session_id}/inference

        INF-01: All AI model calls must go through this method.
        Commons holds provider API keys; this client never touches them.

        Returns:
            {
                "response":   "<model response text>",
                "provider":   "<provider used>",
                "model":      "<model used>",
                "message_id": "<stored message UUID>",
                "role":       "<role>",
                "governed":   True,
            }
        """
        payload: Dict[str, Any] = {
            "role":     role,
            "prompt":   prompt,
            "system":   system,
            "provider": provider,
        }
        if model:
            payload["model"] = model
        if message_type:
            payload["message_type"] = message_type

        return self._post(f"/sessions/{session_id}/inference", payload).json()
