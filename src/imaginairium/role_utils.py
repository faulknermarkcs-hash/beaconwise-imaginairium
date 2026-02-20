
from __future__ import annotations
import re
from typing import Any, Dict, List, Sequence, Optional

def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())

def canonical_role(role: Any) -> str:
    r = _clean(str(role or ""))
    if not r: return ""
    if "evid" in r or "citat" in r or "source" in r: return "Evidence"
    if "arbit" in r or "judge" in r or "final" in r or "decision" in r: return "Arbiter"
    if "challeng" in r or "critic" in r or "red" in r: return "Challenger"
    if "primary" in r or "lead" in r or "main" in r: return "Primary"
    return str(role)

def normalize_messages(payload: Any) -> List[Dict[str, Any]]:
    if isinstance(payload, dict):
        payload = payload.get("messages") or payload.get("items") or payload.get("data") or []
    if not isinstance(payload, list):
        return []
    out=[]
    for m in payload:
        if isinstance(m, dict):
            mm=dict(m)
            mm["role_raw"]=mm.get("role")
            mm["role"]=canonical_role(mm.get("role"))
            out.append(mm)
    return out

def select_by_role(msgs: Sequence[Dict[str,Any]], *targets:str):
    t={canonical_role(x) for x in targets}
    return [m for m in msgs if canonical_role(m.get("role")) in t]

def latest_by_role(msgs: Sequence[Dict[str,Any]], *targets:str):
    t={canonical_role(x) for x in targets}
    for m in reversed(list(msgs)):
        if canonical_role(m.get("role")) in t:
            return m
    return None
