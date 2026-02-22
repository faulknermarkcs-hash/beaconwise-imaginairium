
import requests


class CommonsClient:
    def __init__(self, base_url: str, token: str):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {token}"}

    def infer(self, session_id: str, content: str):
        url = f"{self.base_url}/sessions/{session_id}/infer"
        r = requests.post(url, json={"content": content}, headers=self.headers)
        r.raise_for_status()
        return r.json()

    def export_chain(self, session_id: str):
        url = f"{self.base_url}/audit/chain/{session_id}"
        r = requests.get(url, headers=self.headers)
        r.raise_for_status()
        return r.json()
