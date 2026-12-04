"""Self-improvement loop: tune policy parameters with held-out validation and persist winners."""

from app.improvement.loop import ImprovementResult, improve_policy
from app.improvement.search_space import SEARCH_SPACES, ParamSpec, tunable_policy_ids
from app.improvement.store import TunedEntry, load_tuned, save_tuned, tuned_store_path

__all__ = [
    "SEARCH_SPACES",
    "ImprovementResult",
    "ParamSpec",
    "TunedEntry",
    "improve_policy",
    "load_tuned",
    "save_tuned",
    "tunable_policy_ids",
    "tuned_store_path",
]
