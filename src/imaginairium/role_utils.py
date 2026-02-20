from __future__ import annotations

import re
from typing import Any, Dict, List, Sequence, Optional

CANON = ("Primary","Challenger","Evidence","Arbiter")

def _clean(s: str) -> str:
    s = (s or "").strip().lower()
    s = re.sub(r"[^\w\s\-:/\.]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def canonical_role(role: Any) -> str:
    if role is None:
        return ""
    raw = str(role).strip()
    if not raw:
        return ""
    r = _clean(raw)

    # direct/common
    if r in ("primary","lead","leader","main"):
        return "Primary"
    if r in ("challenger","challenge","critic","redteam","red_team","skeptic"):
        return "Challenger"
    if r in ("evidence","sources","citations","grounding","support"):
        return "Evidence"
    if r in ("arbiter","judge","adjudicator","final","decision","verdict"):
        return "Arbiter"

    # composites / keywords
    if "primary" in r or "lead" in r or "main" in r:
        return "Primary"
    if "challeng" in r or "critic" in r or ("red" in r and "team" in r) or "skeptic" in r:
        return "Challenger"
    if "eviden" in r or "citat" in r or "source" in r or "ground" in r:
        return "Evidence"
    if "arbit" in r or "judge" in r or "final" in r or "decis" in r or "verdict" in r:
        return "Arbiter"

    return raw  # unknown

def message_role_guess(m: Dict[str, Any]) -> str:
    for k in ("role","panel_role","role_name","type","stage","tag","message_type"):
        canon = canonical_role(m.get(k))
        if canon:
            return canon
    return canonical_role(m.get("role"))

def normalize_messages(payload: Any) -> List[Dict[str, Any]]:
    if not payload:
        return []
    msgs = payload
    if isinstance(payload, dict):
        msgs = payload.get("messages") or payload.get("items") or payload.get("data") or []
    if not isinstance(msgs, list):
        return []
    out: List[Dict[str, Any]] = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        mm = dict(m)
        mm["role_raw"] = mm.get("role")
        mm["role"] = message_role_guess(mm) or mm.get("role_raw") or ""
        out.append(mm)
    return out

def select_by_role(msgs: Sequence[Dict[str,Any]], *targets: str) -> List[Dict[str,Any]]:
    t = {canonical_role(x) for x in targets if x}
    out=[]
    for m in msgs:
        r = canonical_role(m.get("role") or m.get("role_raw"))
        if r in t:
            out.append(m)
    return out

def latest_by_role(msgs: Sequence[Dict[str,Any]], *targets: str) -> Optional[Dict[str,Any]]:
    t = {canonical_role(x) for x in targets if x}
    for m in reversed(list(msgs)):
        r = canonical_role(m.get("role") or m.get("role_raw"))
        if r in t:
            return m
    return None
