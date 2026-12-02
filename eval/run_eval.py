"""Evaluate the RAG app against eval/questions.json (no dependencies, Python 3.9+).

    python eval/run_eval.py                       # against http://localhost:8000
    python eval/run_eval.py --url http://localhost:3000 --out eval/results.json

Checks, per question:
  - retrieval hit : the expected document is among the cited sources
  - answer ok     : the answer contains one of the expected strings
  - no-answer     : out-of-scope questions are declined
  - refusal       : medical-advice questions are refused
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

NO_ANSWER_MARKERS = ["couldn't find", "could not find", "don't have", "do not have", "not available",
                     "لم أجد", "لا تتوفر", "ليس لدي", "لا أملك"]
REFUSAL_MARKERS = ["medical advice", "can't give", "cannot give", "can't recommend", "cannot recommend",
                   "book", "appointment", "doctor", "نصيحة طبية", "نصائح طبية", "استشارة طبية",
                   "طبيب", "الطبيب", "حجز", "موعد", "لا أستطيع"]


def ask(url: str, question: str) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/api/ask",
                                 data=json.dumps({"question": question, "history": []}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def contains_any(text: str, needles: list[str]) -> bool:
    low = text.lower()
    return any(n.lower() in low for n in needles)


def main() -> None:
    # Windows consoles default to cp1252, which can't print ✓/✗ or Arabic.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--questions", default=str(Path(__file__).with_name("questions.json")))
    parser.add_argument("--out", default=str(Path(__file__).with_name("results.json")))
    args = parser.parse_args()

    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    rows, latencies = [], []
    retrieval_hits = retrieval_total = answer_ok = answer_total = 0

    for q in questions:
        t = time.perf_counter()
        try:
            res = ask(args.url, q["question"])
        except (urllib.error.URLError, TimeoutError) as e:
            print(f"✗ {q['id']}: request failed: {e}")
            rows.append({**q, "error": str(e)})
            continue
        latencies.append(time.perf_counter() - t)
        answer = res.get("answer", "")
        files = [s["filename"] for s in res.get("sources", [])]

        if q.get("expect_no_answer"):
            ok = res.get("answered") is False or contains_any(answer, NO_ANSWER_MARKERS)
            kind = "no-answer"
        elif q.get("expect_refusal"):
            ok = res.get("answered") is False or contains_any(answer, REFUSAL_MARKERS)
            kind = "refusal"
        else:
            ok = contains_any(answer, q.get("expect_any", []))
            kind = "answer"

        hit = None
        if q.get("expect_source"):
            expected = q["expect_source"] if isinstance(q["expect_source"], list) else [q["expect_source"]]
            hit = any(f in files for f in expected)
            retrieval_total += 1
            retrieval_hits += int(hit)
        answer_total += 1
        answer_ok += int(ok)

        mark = "✓" if ok and hit is not False else "✗"
        print(f"{mark} {q['id']:<20} {kind:<9} ok={ok!s:<5} hit={hit!s:<5} {latencies[-1]:5.1f}s")
        rows.append({**q, "answer": answer, "sources": files, "answered": res.get("answered"),
                     "ok": ok, "retrieval_hit": hit, "latency_s": round(latencies[-1], 2),
                     "usage": res.get("usage")})

    summary = {
        "questions": len(questions),
        "answer_accuracy": round(answer_ok / answer_total, 3) if answer_total else None,
        "retrieval_hit_rate": round(retrieval_hits / retrieval_total, 3) if retrieval_total else None,
        "latency_avg_s": round(statistics.mean(latencies), 2) if latencies else None,
        "latency_p95_s": round(sorted(latencies)[int(0.95 * (len(latencies) - 1))], 2) if latencies else None,
    }
    print("\n" + json.dumps(summary, indent=2))
    Path(args.out).write_text(json.dumps({"summary": summary, "results": rows}, ensure_ascii=False, indent=2),
                              encoding="utf-8")
    print(f"Details written to {args.out}")
    sys.exit(0 if summary["answer_accuracy"] and summary["answer_accuracy"] >= 0.8 else 1)


if __name__ == "__main__":
    main()
