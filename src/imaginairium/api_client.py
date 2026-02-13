"""
HTTP client for the Commons (M3) service.

Interface contract:
- Principal identity NEVER sent in request body. Token-only.
- Auth: Bearer token always in Authorization header.
- All identity is resolved server-side from the token.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional, List

import requests


class CommonsError(RuntimeError):
    pass


# Legacy compat — keep if older code references ClientConfig
@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    token: str


class CommonsClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        bearer_token: Optional[str] = None,
        config: Optional[Any] = None,
    ):
        # Backward compatibility mode
        if config is not None:
            self._base = getattr(config, "base_url", "").rstrip("/")
            self._token = getattr(config, "token", "")
            return

        # Environment-driven config (Render-safe)
        base = base_url or os.environ.get("IMAGINAIRIUM_COMMONS_URL")
        if not base:
            raise RuntimeError(
                "Missing IMAGINAIRIUM_COMMONS_URL environment variable."
            )

        self._base = base.rstrip("/")
        self._token = bearer_token or os.environ.get("IMAGINAIRIUM_API_TOKEN", "")

    # ------------------------------------------------------------------

    def _headers(self) -> Dict[str, str]:
        if not self._token:
            return {}
        return {"Authorization": f"Bearer {self._token}"}

    def _url(self, path: str) -> str:
        return f"{self._base}{path}"

    def _raise(self, r: requests.Response):
        try:
            detail = r.json()
        except Exception:
            detail = r.text
        raise CommonsError(f"HTTP {r.status_code}: {detail}")

    def _get(self, path: str) -> requests.Response:
        r = requests.get(self._url(path), headers=self._headers(), timeout=20)
        if r.status_code >= 400:
            self._raise(r)
        return r

    def _post(self, path: str, payload: Dict[str, Any]) -> requests.Response:
        r = requests.post(
            self._url(path),
            headers=self._headers(),
            json=payload,
            timeout=20,
        )
        if r.status_code >= 400:
            self._raise(r)
        return r

    # ------------------------------------------------------------------
    # Workspace APIs
    # ------------------------------------------------------------------

    def create_workspace(
        self,
        name: str,
        created_by: str,
        policy: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload = {
            "name": name,
            "created_by": created_by,
        }
        if policy:
            payload["policy"] = policy

        return self._post("/workspaces/", payload).json()

    def get_workspace(self, workspace_id: str) -> Dict[str, Any]:
        return self._get(f"/workspaces/{workspace_id}").json()

    def list_members(self, workspace_id: str) -> List[Dict[str, Any]]:
        return self._get(f"/workspaces/{workspace_id}/members").json()

    def set_member_role(
        self,
        workspace_id: str,
        user_id: str,
        role: str,
    ) -> Dict[str, Any]:
        payload = {"role": role}
        return self._post(
            f"/workspaces/{workspace_id}/members/{user_id}",
            payload,
        ).json()
