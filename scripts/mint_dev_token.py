#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# This script is intentionally "dev only".
# It imports Commons token minting locally to generate a Bearer token for testing ImaginAIrium.

HERE = Path(__file__).resolve()
WORKSPACE_ROOT = HERE.parents[2]  # imaginairium/
DEV_WORKSPACE = WORKSPACE_ROOT.parent  # imaginairium_workspace/
COMMONS_SRC = DEV_WORKSPACE / "commons" / "src"

if str(COMMONS_SRC) not in sys.path:
    sys.path.insert(0, str(COMMONS_SRC))

from gateway.tokens import mint_token  # type: ignore


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--principal", required=True, help="principal_id (user id)")
    ap.add_argument("--workspace", required=True, help="workspace_id")
    ap.add_argument("--scopes", default="thread:read thread:write checkpoint:publish members:read", help="space-separated scopes")
    ap.add_argument("--ttl", type=int, default=3600 * 6, help="token TTL seconds")
    ap.add_argument("--out", default="", help="write token JSON to a file")
    args = ap.parse_args()

    token = mint_token(
        principal_id=args.principal,
        workspace_id=args.workspace,
        scopes=args.scopes.split(),
        ttl_seconds=args.ttl,
    )

    payload = {"token": token, "principal_id": args.principal, "workspace_id": args.workspace, "scopes": args.scopes.split(), "ttl_seconds": args.ttl}
    data = json.dumps(payload, indent=2)

    if args.out:
        Path(args.out).write_text(data)
        print(f"Wrote {args.out}")
    else:
        print(data)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
