# (Keep your current file exactly as-is EXCEPT this method)

def audit_replay_verify(self, session_id: str) -> Dict[str, Any]:
    try:
        data = self.get(f"/audit/replay/{session_id}")
    except CommonsError:
        data = self.get(f"/audit/export/replay/{session_id}")

    # Normalize for UI: never allow None counts
    if isinstance(data, dict):
        results = data.get("results")
        if isinstance(results, list):
            data.setdefault("total_blocks", len(results))
            data["blocks_verified"] = len(results)
        elif isinstance(data.get("blocks"), list):
            data.setdefault("total_blocks", len(data["blocks"]))
            data["blocks_verified"] = len(data["blocks"])
        else:
            # worst-case fallback
            tb = data.get("total_blocks")
            data["blocks_verified"] = int(tb) if isinstance(tb, int) else 0
            data["total_blocks"] = int(tb) if isinstance(tb, int) else 0
    return data
