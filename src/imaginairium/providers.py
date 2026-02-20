# providers.py
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol
import time


class ProviderClient(Protocol):
    """
    Adapter contract. Implement one per provider (OpenAI/Groq/Anthropic/Deepseek).
    """
    def complete(self, *, model: str, prompt: str, timeout_s: float, meta: Optional[Dict[str, Any]] = None) -> str:
        ...


@dataclass
class ProviderRegistry:
    """
    Holds instantiated clients. Keeps orchestrator clean.
    """
    clients: Dict[str, ProviderClient]

    def get(self, name: str) -> ProviderClient:
        if name not in self.clients:
            raise KeyError(f"Provider client not registered: {name}")
        return self.clients[name]


# ---- Minimal stub clients (replace with your real adapters) ----

class DummyClient:
    def __init__(self, name: str):
        self.name = name

    def complete(self, *, model: str, prompt: str, timeout_s: float, meta: Optional[Dict[str, Any]] = None) -> str:
        # simulate latency + output
        time.sleep(min(0.25, timeout_s))
        return f"[{self.name}:{model}] {prompt[:160]}..."


def build_default_registry() -> ProviderRegistry:
    # replace with your actual provider clients
    return ProviderRegistry(
        clients={
            "openai": DummyClient("openai"),
            "groq": DummyClient("groq"),
            "anthropic": DummyClient("anthropic"),
            "deepseek": DummyClient("deepseek"),
        }
    )
