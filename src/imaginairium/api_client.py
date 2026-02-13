"""
imaginairium/api_client.py — HTTP client for the Commons service.

Behavior:
- Reads Commons base URL from environment in this priority order:
  1) IMAGINAIRIUM_COMMONS_URL
  2) COMMONS_PUBLIC_URL
  3) COMMONS_INTERNAL_URL
  4) http://127.0.0.1:8000 (LOCAL DEV ONLY)

- On Render/production, it will NOT silently fall back to localhost.
  It will raise a clear error telling you which env vars it found.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import requests


class CommonsError(RuntimeError):
    pass


def _is_truthy(s: Optional[str]) -> bool:
    return bool(s and str(s).strip())


def _pick_commons_base_url() -> str:
    # Priority order — supports your new COMMONS_* vars too
    candidates = [
        ("IMAGINAIRIUM_COMMONS_URL", os.getenv("IMAGINAIRIUM_COMMONS_URL")),
        ("COMMONS_PUBLIC_URL", os.getenv("COMMONS_PUBLIC_URL")),
        ("COMMONS_INTERNAL_URL", os.getenv("COMMONS_INTERNAL_URL")),
    ]

    for k, v in candidates:
        if _is_truthy(v):
            return str(v).strip().rstrip("/")

    # If nothing provided, default to localhost (dev)
    return "http://127.0.0.1:8000"


def _in_production() -> bool:
    # Render sets RENDER=1 (commonly), and PORT is almost always present.
    # We'll treat presence of PORT as "likely deployed".
    return _is_truthy(os.getenv("RENDER")) or _is_truthy(os.getenv("PORT"))


@dataclass(frozen=True)
class ClientConfig:
    base_url: str
    token: str = ""


class CommonsClient:
    def __init__(
        self,
        base_url: Optional[str] = None,
        bearer_token: Optional[str] = None,
        config: Any = None,  # legacy compat
        timeout_s: int = 20,
    ):
        self._timeout = timeout_s

        # Legacy compat: CommonsClient(config=ClientConfig(...))
        if config is not None:
            base = getattr(config, "base_url", "") or ""
            token = getattr(config, "token", "") or ""
        else:
            base = (base_url or _pick_commons_base_url() or "").strip()
            token = (bearer_token or os.getenv("IMAGINAIRIUM_API_TOKEN") or "").strip()

        base = base.rstrip("/")

        # DEBUG LOG — shows up in Render logs so you can see what it read
        env_snapshot = {
            "IMAGINAIRIUM_COMMONS_URL": os.getenv("IMAGINAIRIUM_COMMONS_URL"),
            "COMMONS_PUBLIC_URL": os.getenv("COMMONS_PUBLIC_URL"),
            "COMMONS_INTERNAL_URL": os.getenv("COMMONS_INTERNAL_URL"),
            "RENDER": os.getenv("RENDER"),
            "PORT": os.getenv("PORT"),
        }
        print(f"[CommonsClient] base_url_resolved={base!r} env_snapshot={env_snapshot}")

        # Production safety: never silently use localhost on Render
        if _in_production() and base.startswith("http://127.0.0.1"):
            raise CommonsError(
                "Commons base URL resolved to localhost in production. "
                "Set one of: IMAGINAIRIUM_COMMONS_URL or COMMONS_PUBLIC_URL "
                f"(env seen: {env_snapshot})."
            )

        self._base = base
        self._token = token

    def _headers(self) -> Dict[str, str]:
        h = {}
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    def _url(self, path: str) -> str:
        if not path.startswith("/"):
            path = "/" + path
        return f"{self._base}{path}"

    def _raise(self, r: requests.Response) -> None:
        try:
            detail = r.json()
        except Exception:
            detail = r.text
        raise CommonsError(f"HTTP {r.status_code}: {detail}")

    def _get(self, path: str) -> requests.Response:
        r = requests.get(self._url(path), headers=self._headers(), timeout=self._timeout)
        if r.status_code >= 400:
            self._raise(r)
        return r

    def _post(self, path: str, payload: Dict[str, Any]) -> requests.Response:
        r = requests.post(
            self._url(path),
            headers=self._headers(),
            json=payload,
            timeout=self._timeout,
        )
        if r.status_code >= 400:
            self._raise(r)
        return r

    # ---- Workspaces ----
    def create_workspace(self, name: str, created_by: str, policy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        payload: Dict[str, Any] = {"name": name, "created_by": created_by}
        if policy is not None:
            payload["policy"] = policy
        return self._post("/workspaces/", payload).json()

    def get_workspace(self, workspace_id: str) -> Dict[str, Any]:
        return self._get(f"/workspaces/{workspace_id}").json()
