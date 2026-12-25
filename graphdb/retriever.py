"""
graphdb/retriever.py
GraphRAG-style retrieval: local search (entity neighborhood) + 
global search (community summaries).
"""

import logging
from typing import List, Dict, Optional

from graphdb.embeddings import embeddings_enabled
from graphdb.llm import CHAT_MODEL, CHAT_THINK, chat, chat_stream, embed
from graphdb.model import graphdb

logger = logging.getLogger(__name__)

def _call_ollama(model: str, prompt: str, timeout: int = 300) -> str:
    return chat(model, prompt, timeout=timeout)


# ── Entity extraction from query ────────────────────────────────────

ENTITY_EXTRACT_PROMPT = """Extract the key entities from this question. Return ONLY a comma-separated list of entity names, nothing else.

Question: {query}

Entities:"""


def extract_query_entities(query: str, model: str = CHAT_MODEL) -> List[str]:
    """Extract entity names from a user query."""
    prompt = ENTITY_EXTRACT_PROMPT.format(query=query)
    try:
        raw = _call_ollama(model, prompt)
        # Parse comma-separated list
        entities = [e.strip().lower() for e in raw.split(",") if e.strip()]
        # Also try keyword matching against the graph
        words = query.lower().split()
        for word in words:
            if len(word) > 3:  # Skip short words
                matches = graphdb.search_entities(word, limit=3)
                for m in matches:
                    if m["name"] not in entities:
                        entities.append(m["name"])

        logger.debug(f"[RETRIEVE] Query entities: {entities}")
        return entities[:10]  # Cap at 10
    except Exception as e:
        logger.warning(f"[RETRIEVE] Entity extraction failed: {e}")
        # Fallback: just use query words
        return [w.lower() for w in query.split() if len(w) > 3][:5]


# ── Context building ────────────────────────────────────────────────

def build_local_context(entities: List[str], hops: int = 2, trace: Optional[list] = None) -> str:
    """
    Local search: gather neighborhoods for matched entities.
    Returns formatted context string.
    """
    context_parts = []

    for entity_name in entities:
        # Try exact match first, then fuzzy
        neighborhood = graphdb.get_entity_neighborhood(entity_name, hops=hops)

        if not neighborhood["neighbors"] and not neighborhood["chunks"]:
            # Try fuzzy search
            matches = graphdb.search_entities(entity_name, limit=1)
            if matches:
                neighborhood = graphdb.get_entity_neighborhood(matches[0]["name"], hops=hops)

        if neighborhood["neighbors"] or neighborhood["chunks"]:
            parts = [f"\n== Entity: {neighborhood['entity']} =="]

            if neighborhood["relationships"]:
                parts.append("Relationships:")
                for rel in neighborhood["relationships"][:10]:
                    parts.append(
                        f"  {rel['source']} --[{rel['relation']}]--> {rel['target']}"
                        f"{': ' + rel.get('description', '') if rel.get('description') else ''}"
                    )

            if neighborhood["chunks"]:
                parts.append("Source text:")
                for chunk in neighborhood["chunks"][:3]:
                    # Truncate chunks to save context window
                    text = chunk["text"][:300]
                    parts.append(f"  [{chunk['source']}] {text}")

            context_parts.append("\n".join(parts))
            if trace is not None:
                trace.append({"entity": neighborhood["entity"],
                              "relationships": min(len(neighborhood["relationships"]), 10),
                              "passages": min(len(neighborhood["chunks"]), 3)})

    return "\n\n".join(context_parts) if context_parts else ""


def build_global_context(entities: Optional[List[str]] = None, trace: Optional[list] = None) -> str:
    """
    Global search: gather community summaries.
    If entities provided, get their communities. Otherwise get all.
    """
    summaries = []

    if entities:
        for ent in entities:
            comms = graphdb.get_community_summaries(entity_name=ent)
            for c in comms:
                if c["summary"] not in [s["summary"] for s in summaries]:
                    summaries.append(c)
    
    if not summaries:
        # Fallback to all communities
        summaries = graphdb.get_community_summaries()

    if not summaries:
        return ""

    parts = ["\n== Knowledge Graph Communities =="]
    for s in summaries[:5]:  # Cap at 5 summaries
        if trace is not None:
            trace.append({"id": s["id"], "members": s["member_count"]})
        parts.append(f"[Community {s['id']}, {s['member_count']} entities]: {s['summary']}")

    return "\n".join(parts)


def build_vector_context(query: str, k: int = 4, already_shown: str = "", trace: Optional[list] = None) -> str:
    """
    Semantic search: the k chunks closest to the question by embedding similarity.
    Returns "" when embeddings are disabled, unavailable, or nothing new is found.
    """
    if not embeddings_enabled():
        return ""
    try:
        hits = graphdb.vector_search_chunks(embed([query])[0], k=k)
    except Exception as e:
        logger.warning(f"[RETRIEVE] Vector search failed: {e}")
        return ""

    # Drop chunks already shown through the entity path (it cuts chunk text to 300 chars)
    shown = [h for h in hits if h["text"] and h["text"][:300] not in already_shown]
    if trace is not None:
        trace.extend({"source": h["source"], "score": round(float(h["score"]), 3),
                      "preview": " ".join(h["text"][:140].split())} for h in shown)
    return "\n".join(f"  [{h['source']}] {h['text'][:600]}" for h in shown)


# ── Main retrieval + answer ─────────────────────────────────────────

ANSWER_PROMPT = """You are a helpful assistant answering questions using knowledge from a graph database.

Use the following context to answer the question. If the context doesn't contain enough information, say so honestly.

CONTEXT:
{context}

QUESTION: {query}

Answer based on the context above:"""

ANSWER_PROMPT_WITH_HISTORY = """You are a helpful assistant answering questions using knowledge from a graph database.

Use the following context to answer the question. If the context doesn't contain enough information, say so honestly.
The conversation so far is only there so you understand what the user is referring to; facts must come from the context.

CONVERSATION SO FAR:
{history}

CONTEXT:
{context}

QUESTION: {query}
{understood}
Answer based on the context above:"""


MODES = ("hybrid", "graph", "vector")


def build_context(
    query: str,
    model: str = CHAT_MODEL,
    mode: str = "hybrid",
    hops: int = 2,
    history: str = "",
    search_query: Optional[str] = None,
    trace: Optional[dict] = None,
) -> Dict:
    """Gather everything the answer prompt will be given.

    mode="hybrid": entity (local) + semantic (vector) + community (global) context, the normal path.
    mode="graph":  entity and community context only, as before vector search existed.
    mode="vector": only the semantically similar chunks.
    `search_query` is a standalone version of a follow-up question; retrieval uses it instead of `query`.
    `history` only shrinks the context budget here. If `trace` is a dict, it records what was retrieved.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    search = search_query or query
    entities: List[str] = []
    local_ctx = vector_ctx = global_ctx = ""
    if trace is None:
        trace = {}
    trace.update({"entities": [], "graph": [], "communities": [], "semantic": []})

    if mode != "vector":
        entities = extract_query_entities(search, model)
        trace["entities"] = entities
        logger.info(f"[RETRIEVE] Extracted entities: {entities}")
        local_ctx = build_local_context(entities, hops=hops, trace=trace["graph"])
        logger.info(f"[RETRIEVE] Local context: {len(local_ctx)} chars")

    if mode != "graph":
        # no-op when EMBED_MODEL is unset
        vector_ctx = build_vector_context(search, already_shown=local_ctx, trace=trace["semantic"])
        logger.info(f"[RETRIEVE] Vector context: {len(vector_ctx)} chars")

    if mode != "vector":
        # With no entity match, "all communities" would be unrelated to the question,
        # so rely on the semantic matches instead when we have them.
        if not local_ctx and vector_ctx:
            global_ctx = ""
        else:
            global_ctx = build_global_context(entities, trace=trace["communities"])
        logger.info(f"[RETRIEVE] Global context: {len(global_ctx)} chars")

    full_context = ""
    if local_ctx:
        full_context += "--- Local Knowledge ---\n" + local_ctx + "\n\n"
    if vector_ctx:
        full_context += "--- Semantic Matches ---\n" + vector_ctx + "\n\n"
    if global_ctx:
        full_context += "--- Global Knowledge ---\n" + global_ctx

    if not full_context.strip():
        full_context = "(No relevant information found in the knowledge graph)"
        logger.warning("[RETRIEVE] No context found for query")

    # Truncate if too long for model context window. The history takes part of the same budget.
    limit = max(8000, 16000 - len(history))
    truncated = len(full_context) > limit
    if truncated:
        full_context = full_context[:limit] + "\n... (truncated)"

    return {"entities": entities, "local": local_ctx, "vector": vector_ctx, "global": global_ctx,
            "context": full_context, "truncated": truncated}


def retrieve_and_answer(
    query: str,
    model: str = CHAT_MODEL,
    stream: bool = True,
    hops: int = 2,
    mode: str = "hybrid",
    history: str = "",
    search_query: Optional[str] = None,
    metrics: Optional[dict] = None,
):
    """
    Full GraphRAG retrieval pipeline:
    1. Extract entities from query
    2. Build local context (entity neighborhoods + source chunks)
    3. Add semantically similar chunks (when EMBED_MODEL is set)
    4. Build global context (community summaries)
    5. Combine and send to LLM
    `mode` ("hybrid", "graph" or "vector") restricts which sources are used; see build_context.
    `search_query` is a standalone version of a follow-up question (see graphdb.conversation); retrieval
    uses it, while `history` (the recent turns, already trimmed to a token budget) goes into the prompt.
    If a dict is passed as `metrics`, it is filled with what was retrieved (`trace`), the pieces the prompt
    was built from (`parts`) and, once the streamed answer ends, Ollama's token counters (`llm`).
    """
    logger.info(f"[RETRIEVE] Query: {query}")
    search = search_query or query
    trace: dict = {}
    ctx = build_context(query, model=model, mode=mode, hops=hops, history=history,
                        search_query=search_query, trace=trace)

    if history:
        understood = f"(Understood as: {search})\n" if search != query else ""
        prompt = ANSWER_PROMPT_WITH_HISTORY.format(history=history, context=ctx["context"], query=query,
                                                   understood=understood)
    else:
        prompt = ANSWER_PROMPT.format(context=ctx["context"], query=query)
    logger.debug(f"[RETRIEVE] Final prompt: {len(prompt)} chars")

    llm_stats: dict = {}
    if metrics is not None:
        trace.update({"context_chars": len(ctx["context"]), "truncated": ctx["truncated"]})
        metrics.update({
            "trace": trace, "llm": llm_stats,
            "parts": {"question": query, "history": history, "graph": ctx["local"], "semantic": ctx["vector"],
                      "communities": ctx["global"], "prompt": prompt},
        })

    # Answer
    if stream:
        return chat_stream(model, prompt, think=CHAT_THINK, stats=llm_stats)
    else:
        return chat(model, prompt, temperature=0.1, think=CHAT_THINK)
