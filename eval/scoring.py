"""Scoring helpers for the retrieval test bed (pure functions, no database needed)."""
import statistics
from collections import defaultdict
from typing import Dict, List, Tuple


def check(answer: str, must: List[List[str]]) -> Tuple[bool, List[List[str]]]:
    """Pass when every fact group has at least one alternative in the answer. Returns (passed, missing groups)."""
    text = (answer or "").lower().replace("‑", "-").replace("–", "-")
    missing = [group for group in must if not any(alt.lower() in text for alt in group)]
    return (not missing, missing)


def summarize(rows: List[Dict]) -> Dict:
    """rows: one dict per (question, mode) with keys mode, category, passed, judge (optional), retrieval_s, answer_s, context_chars."""
    out: Dict[str, Dict] = {}
    for mode in sorted({r["mode"] for r in rows}):
        sel = [r for r in rows if r["mode"] == mode]
        judged = [r for r in sel if r.get("judge") is not None]
        by_cat = defaultdict(lambda: [0, 0])
        for r in sel:
            by_cat[r["category"]][1] += 1
            by_cat[r["category"]][0] += int(r["passed"])
        out[mode] = {
            "questions": len(sel),
            "passed": sum(int(r["passed"]) for r in sel),
            "judge_passed": sum(int(r["judge"]) for r in judged) if judged else None,
            "median_total_s": round(statistics.median(r["retrieval_s"] + r["answer_s"] for r in sel), 1),
            "median_context_chars": int(statistics.median(r["context_chars"] for r in sel)),
            "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by_cat.items()},
        }
    return out
