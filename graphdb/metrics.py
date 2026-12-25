"""
graphdb/metrics.py
The numbers shown with each answer: tokens, speed, timing and what the answer was built from.

Token counts for the whole prompt and the answer come from Ollama itself. The split of the prompt into
parts (question, history, graph facts, ...) is an estimate at about four characters per token.
"""

from typing import Dict, Optional

from graphdb.conversation import estimate_tokens
from graphdb.llm import NUM_CTX

PART_ORDER = ("question", "history", "graph", "semantic", "communities")


def build_metrics(llm: Dict, timing: Dict, trace: Dict, parts: Dict, searched: Optional[str] = None,
                  limit: int = NUM_CTX) -> Dict:
    """Assemble the metrics record stored with an answer and sent to the browser."""
    prompt_estimate = estimate_tokens(parts.get("prompt", ""))
    reported = int(llm.get("prompt_eval_count") or 0)
    # Ollama counts only freshly evaluated tokens when it reuses its cache from a previous request, so a
    # number far below our own estimate is treated as unreliable and the estimate is used instead.
    exact = reported >= 0.6 * prompt_estimate and reported > 0
    prompt_tokens = reported if exact else prompt_estimate
    completion = int(llm.get("eval_count") or 0)

    eval_s = (llm.get("eval_duration") or 0) / 1e9
    breakdown = {name: estimate_tokens(parts.get(name, "")) for name in PART_ORDER}
    breakdown["instructions"] = max(0, prompt_estimate - sum(breakdown.values()))

    return {
        "tokens": {"prompt": prompt_tokens, "completion": completion, "total": prompt_tokens + completion,
                   "limit": limit, "exact": exact},
        "speed": {"tokens_per_s": round(completion / eval_s, 1) if completion and eval_s > 0 else None},
        "timing": {k: round(v, 2) for k, v in timing.items() if v is not None},
        "breakdown": breakdown,
        "trace": {**trace, "searched": searched},
    }
