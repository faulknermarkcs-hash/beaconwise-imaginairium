"""ImaginAIrium orchestration package.

Goals:
 - Fast (<10s typical) multi-provider cycles via parallel + hedged requests.
 - Reliability: sane retries/backoff, per-provider health scoring, graceful fallbacks.
 - No Streamlit state reads in worker tasks.
"""

from .runner import OrchestratorRunner
from .routing import ProviderHealth, RoutingStats, choose_providers_for_role

__all__ = [
    "OrchestratorRunner",
    "ProviderHealth",
    "RoutingStats",
    "choose_providers_for_role",
]
