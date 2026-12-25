"""
Retrieval test bed: ask a fixed question set in graph-only, vector-only and hybrid mode and score the answers.

  uv run python eval/run_eval.py                       # all three modes, keyword scoring
  uv run python eval/run_eval.py --judge               # also ask the local model to grade each answer
  uv run python eval/run_eval.py --modes graph,hybrid --limit 4

Needs Neo4j and Ollama running and the matching documents ingested (questions_apollo.json is for the Apollo demo
pack). Vector and hybrid modes need EMBED_MODEL in .env. Results go to eval/results/ (not committed).
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.scoring import check, summarize  # noqa: E402

JUDGE_PROMPT = """Question: {q}
Gold answer: {gold}
Candidate answer: {ans}

Does the candidate answer state the key facts of the gold answer? Extra detail is fine; a wrong or missing key fact is not.
Answer with only YES or NO."""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", default=os.path.join(os.path.dirname(__file__), "questions_apollo.json"))
    ap.add_argument("--modes", default="graph,vector,hybrid")
    ap.add_argument("--limit", type=int, default=0, help="only the first N questions")
    ap.add_argument("--judge", action="store_true", help="also grade each answer with the local model")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "results"))
    args = ap.parse_args()

    from graphdb.embeddings import embeddings_enabled
    from graphdb.llm import CHAT_MODEL, chat
    from graphdb.retriever import ANSWER_PROMPT, build_context

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if not embeddings_enabled():
        skipped = [m for m in modes if m != "graph"]
        if skipped:
            print(f"EMBED_MODEL is not set, skipping: {', '.join(skipped)}")
        modes = [m for m in modes if m == "graph"]
    spec = json.load(open(args.questions, encoding="utf-8"))
    questions = spec["questions"][: args.limit or None]
    print(f"{spec['name']}: {len(questions)} questions x {len(modes)} modes ({', '.join(modes)})\n")

    rows = []
    for q in questions:
        for mode in modes:
            t0 = time.time()
            ctx = build_context(q["question"], model=CHAT_MODEL, mode=mode)
            t1 = time.time()
            answer = chat(CHAT_MODEL, ANSWER_PROMPT.format(context=ctx["context"], query=q["question"]), temperature=0.1)
            t2 = time.time()
            passed, missing = check(answer, q["must"])
            judge = None
            if args.judge:
                verdict = chat(CHAT_MODEL, JUDGE_PROMPT.format(q=q["question"], gold=q["gold"], ans=answer), temperature=0)
                judge = verdict.strip().upper().startswith("YES")
            rows.append({"id": q["id"], "category": q["category"], "question": q["question"], "mode": mode,
                         "passed": passed, "missing": missing, "judge": judge, "answer": answer,
                         "retrieval_s": round(t1 - t0, 2), "answer_s": round(t2 - t1, 2),
                         "context_chars": len(ctx["context"]), "entities": ctx["entities"]})
            print(f"Q{q['id']:<2} {mode:<7} {'PASS' if passed else 'miss'}  {t2 - t0:5.1f}s  ctx {len(ctx['context']):>5} chars"
                  + (f"  judge={'yes' if judge else 'no'}" if judge is not None else "")
                  + (f"  missing {missing}" if missing else ""), flush=True)

    summary = summarize(rows)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    os.makedirs(args.out, exist_ok=True)
    json.dump({"when": stamp, "model": CHAT_MODEL, "summary": summary, "rows": rows},
              open(os.path.join(args.out, f"{stamp}.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    cats = sorted({r["category"] for r in rows})
    lines = [f"# Retrieval test bed: {spec['name']}", f"Model: {CHAT_MODEL}. {len(questions)} questions.", "",
             "| Mode | Passed | Judge | Median time | Median context |" + "".join(f" {c} |" for c in cats),
             "|---|---|---|---|---|" + "---|" * len(cats)]
    for mode, s in summary.items():
        judge = f"{s['judge_passed']}/{s['questions']}" if s["judge_passed"] is not None else "n/a"
        lines.append(f"| {mode} | {s['passed']}/{s['questions']} | {judge} | {s['median_total_s']} s | {s['median_context_chars']} chars |"
                     + "".join(f" {s['by_category'].get(c, '-')} |" for c in cats))
    misses = [r for r in rows if not r["passed"]]
    if misses:
        lines += ["", "## Misses", ""] + [f"- Q{r['id']} ({r['mode']}): missing {r['missing']}" for r in misses]
    report = "\n".join(lines) + "\n"
    open(os.path.join(args.out, f"{stamp}.md"), "w", encoding="utf-8").write(report)
    print("\n" + report)
    print(f"Saved eval/results/{stamp}.json and .md")


if __name__ == "__main__":
    main()
