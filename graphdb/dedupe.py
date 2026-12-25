"""
graphdb/dedupe.py
Merge duplicate entities that the extractor wrote under different names.

Two stages, both conservative:
  1. Exact variants: names that are identical once case, a leading "the", possessives,
     quotes and punctuation are ignored ("moon" / "the moon"). Merged automatically.
  2. Aliases: a shorter name whose words all appear in a longer name of the same type
     ("armstrong" / "neil armstrong"). Each pair is confirmed by the local model, and a
     short name that could belong to two different people or things is left alone.

Nothing is changed unless apply=True, so the default run is a dry-run report.
"""

import logging
import re
import unicodedata
from typing import Callable, Dict, List, Optional

from graphdb.llm import CHAT_MODEL, chat
from graphdb.model import graphdb

logger = logging.getLogger(__name__)


# ── helpers ─────────────────────────────────────────────────────────

def name_key(name: str) -> str:
    """Spelling-insensitive key: letters and digits only, ignoring article, possessive, quotes."""
    n = unicodedata.normalize("NFKD", name).lower()
    n = re.sub(r"['’]s\b", "", n)
    n = re.sub(r"^(?:the|a|an)\s+", "", n)
    return re.sub(r"[^a-z0-9]+", "", n)


def tokens(name: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKD", name).lower())


def types_compatible(a: Optional[str], b: Optional[str]) -> bool:
    return a == b or a in (None, "", "OTHER") or b in (None, "", "OTHER")


def pick_canonical(group: List[Dict]) -> Dict:
    """Keep the name the graph already uses most; then prefer a real type, then the longer name."""
    return max(group, key=lambda e: (e.get("mentions", 0), e.get("type") not in (None, "", "OTHER"), len(e["name"])))


def exact_groups(entities: List[Dict]) -> List[List[Dict]]:
    groups: Dict[str, List[Dict]] = {}
    for e in entities:
        k = name_key(e["name"])
        if k:
            groups.setdefault(k, []).append(e)
    return [g for g in groups.values() if len(g) > 1]


def alias_candidates(entities: List[Dict]) -> List[tuple]:
    """(short, long) pairs: same-type names where every word of the short one is in the long one."""
    pairs = []
    prepared = [(e, set(tokens(e["name"]))) for e in entities]
    for i, (a, ta) in enumerate(prepared):
        for b, tb in prepared[i + 1:]:
            if not ta or not tb or ta == tb:
                continue
            (short, ts), (long_, tl) = ((a, ta), (b, tb)) if len(ta) < len(tb) else ((b, tb), (a, ta))
            if not ts < tl:                                   # short must be a strict subset
                continue
            if any(t.isdigit() for t in tl - ts):             # "apollo 11" vs "apollo 11 samples" is fine; "apollo" vs "apollo 11" is not
                continue
            if sum(len(t) for t in ts) < 4 or all(t.isdigit() for t in ts):
                continue
            if not types_compatible(short.get("type"), long_.get("type")):
                continue
            pairs.append((short, long_))
    return pairs


JUDGE_PROMPT = """Two names were extracted from the same set of documents. Are they two names for the very same thing?

Answer YES only if B is just a longer, shorter or differently written name for A
(for example "armstrong" and "neil armstrong", or "leiden" and "leiden algorithm").
Answer NO if one is a facility, office, branch, department, product version, component or event that belongs
to or happens in the other (a distribution center in a city, a university, a rocket stage),
or if the shorter name is a generic word that could refer to many different things.

A: "{a}" ({ta}) {da}
B: "{b}" ({tb}) {db}

Answer with only YES or NO."""


def judge_same(a: Dict, b: Dict, model: str = CHAT_MODEL) -> bool:
    prompt = JUDGE_PROMPT.format(
        a=a["name"], ta=a.get("type") or "?", da=("- " + a["description"][:120]) if a.get("description") else "",
        b=b["name"], tb=b.get("type") or "?", db=("- " + b["description"][:120]) if b.get("description") else "")
    try:
        return chat(model, prompt, temperature=0).strip().upper().startswith("YES")
    except Exception as e:
        logger.warning(f"[DEDUPE] judge failed for {a['name']!r}/{b['name']!r}: {e}")
        return False


def _comparable(a: str, b: str) -> bool:
    ta, tb = set(tokens(a)), set(tokens(b))
    return ta <= tb or tb <= ta


# ── planning and applying ───────────────────────────────────────────

def plan_merges(entities: List[Dict], use_llm: bool = True, model: str = CHAT_MODEL,
                judge: Optional[Callable[[Dict, Dict], bool]] = None) -> Dict:
    """Decide what to merge without touching the graph. Returns merges and unreviewed candidates."""
    judge = judge or (lambda a, b: judge_same(a, b, model))
    merges: List[Dict] = []
    dropped = set()

    # Stage 1: exact variants
    for group in exact_groups(entities):
        keep = pick_canonical(group)
        for e in group:
            if e["name"] != keep["name"]:
                merges.append({"keep": keep["name"], "drop": e["name"], "reason": "same name after cleanup"})
                dropped.add(e["name"])

    remaining = [e for e in entities if e["name"] not in dropped]

    # Stage 2: aliases confirmed by the model
    pairs = alias_candidates(remaining)
    unreviewed: List[Dict] = []
    if not use_llm:
        unreviewed = [{"short": s["name"], "long": l["name"]} for s, l in pairs]
    else:
        confirmed: Dict[str, List[Dict]] = {}
        for short, long_ in pairs:
            if judge(short, long_):
                confirmed.setdefault(short["name"], []).append(long_)
        by_name = {e["name"]: e for e in remaining}
        parent: Dict[str, str] = {}

        def find(x):
            while parent.get(x, x) != x:
                x = parent[x]
            return x

        for short_name, longs in confirmed.items():
            names = [l["name"] for l in longs]
            if any(not _comparable(x, y) for i, x in enumerate(names) for y in names[i + 1:]):
                logger.info(f"[DEDUPE] {short_name!r} could mean several things, skipped: {names}")
                continue
            for n in names:
                parent[find(short_name)] = find(n)
        clusters: Dict[str, List[Dict]] = {}
        for n in list(parent):
            for x in (n, parent[n]):
                clusters.setdefault(find(x), [])
        members = set(parent) | set(parent.values())
        for n in members:
            clusters.setdefault(find(n), [])
            if by_name[n] not in clusters[find(n)]:
                clusters[find(n)].append(by_name[n])
        for group in clusters.values():
            if len(group) < 2:
                continue
            keep = pick_canonical(group)
            for e in group:
                if e["name"] != keep["name"]:
                    merges.append({"keep": keep["name"], "drop": e["name"], "reason": "confirmed alias"})

    return {"merges": merges, "unreviewed": unreviewed}


def run_dedupe(apply: bool = False, use_llm: bool = True, model: str = CHAT_MODEL) -> Dict:
    entities = graphdb.entity_inventory()
    plan = plan_merges(entities, use_llm=use_llm, model=model)
    applied = 0
    if apply:
        for m in plan["merges"]:
            graphdb.merge_entities(m["keep"], m["drop"])
            applied += 1
        logger.info(f"[DEDUPE] merged {applied} duplicate entities")
    return {"entities": len(entities), "merges": plan["merges"], "unreviewed": plan["unreviewed"],
            "applied": applied, "dry_run": not apply}
