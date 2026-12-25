"""
graphdb/conversation.py
Short-term chat memory: pick the recent turns that fit a token budget, and rewrite a follow-up
question ("and who was on the crew?") into one that makes sense on its own, so retrieval can find
the right entities.

Token counts here are estimates (about four characters per token); Ollama only reports exact
counts after a call. The budget is deliberately small so the answer prompt always has room for
the retrieved context.
"""

import logging
from typing import Dict, List, Optional, Tuple

from graphdb.llm import CHAT_MODEL, chat

logger = logging.getLogger(__name__)

HISTORY_TOKEN_BUDGET = 1200   # recent turns placed in the answer prompt
MAX_TURNS = 8                 # at most this many messages (4 exchanges) are considered
ANSWER_CLIP_CHARS = 500       # long earlier answers are clipped so they don't eat the budget
QUESTION_CLIP_CHARS = 300

Turn = Tuple[str, str]        # (role, text)


def estimate_tokens(text: str) -> int:
    return (len(text) + 3) // 4


def recent_turns(messages: List[Dict], budget_tokens: int = HISTORY_TOKEN_BUDGET,
                 max_turns: int = MAX_TURNS) -> List[Turn]:
    """Newest-first walk over saved messages, keeping what fits the budget; returned oldest-first.
    Errors, stopped answers and empty messages are skipped."""
    kept: List[Turn] = []
    used = 0
    for m in reversed(messages):
        if m.get("status") not in (None, "done") or not (m.get("content") or "").strip():
            continue
        text = m["content"].strip()
        limit = ANSWER_CLIP_CHARS if m["role"] == "assistant" else QUESTION_CLIP_CHARS
        if len(text) > limit:
            text = text[:limit].rstrip() + "…"
        cost = estimate_tokens(text) + 4
        if used + cost > budget_tokens or len(kept) >= max_turns:
            break
        kept.append((m["role"], text))
        used += cost
    kept.reverse()
    # a history must start with a question, not with a dangling answer
    while kept and kept[0][0] != "user":
        kept.pop(0)
    return kept


def format_history(turns: List[Turn]) -> str:
    return "\n".join(f"{'User' if role == 'user' else 'Assistant'}: {text}" for role, text in turns)


REWRITE_PROMPT = """Here is a conversation between a user and an assistant that answers questions about the user's documents.

{history}

The user now asks: {query}

Rewrite the user's new question so it can be understood without the conversation: replace pronouns and vague references
("he", "that mission", "it") with the names they refer to. If the question already stands on its own, repeat it unchanged.
Keep it a single question. Output only the question, nothing else.

Standalone question:"""


def rewrite_followup(turns: List[Turn], query: str, model: str = CHAT_MODEL) -> str:
    """Return a standalone version of `query`, or `query` itself when there is no history or the rewrite looks wrong."""
    if not turns:
        return query
    try:
        raw = chat(model, REWRITE_PROMPT.format(history=format_history(turns), query=query), temperature=0)
    except Exception as e:
        logger.warning(f"[CONVERSATION] rewrite failed, using the original question: {e}")
        return query
    lines = raw.strip().splitlines()
    rewritten = lines[0].strip().strip('"\u201c\u201d').strip() if lines else ""
    if not rewritten or len(rewritten) > 3 * len(query) + 200:
        return query
    return rewritten


def differs(original: str, rewritten: Optional[str]) -> bool:
    norm = lambda s: " ".join((s or "").lower().split()).rstrip("?.! ")
    return bool(rewritten) and norm(original) != norm(rewritten)
