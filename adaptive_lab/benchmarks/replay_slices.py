"""Offline replay: did traced answers query the rows the question asked for?

Reads only the committed results and answer key. No LLM calls, no NAB data needed.

Two checks, over the three exact-tool conditions (C9, C10, C11) and both models:

1. Semantic check on T4 ("median of the last 10% minus median of the first 20%").
   An answer is TRACED when it equals (median call a) - (median call b) for two of
   that question's recorded median calls, at the answer's own decimal precision.
   A traced answer has EXACT SLICES when some such pair covered exactly the row
   counts the question names (last N rows, first M rows). Otherwise it is OFF.
   This compares row counts only; a query with the right count but shifted time
   boundaries is not detected here.

2. Interpretative check on yes/no questions: answers that said "yes" although every
   count-style tool result in that question returned zero.

Usage:
    python adaptive_lab/benchmarks/replay_slices.py
    python adaptive_lab/benchmarks/replay_slices.py --dir /path/to/benchmarks --list
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from pathlib import Path

MODELS = ("deepseek-v4p1-flash", "minimax-m3p1-flash")
CONDITIONS = (
    ("bucketed_exact_aggregate", "C9 buckets + exact"),
    ("packet_exact_aggregate", "C10 packet + exact"),
    ("metadata_exact_aggregate", "C11 metadata + exact"),
)
ROWS_RE = re.compile(r"last (\d[\d,]*) rows\).*first (\d[\d,]*) rows\)", re.S)
COUNT_OPS = ("count", "count_above", "crossings_above")


def _tool_results(record: dict) -> list[dict]:
    """Parsed JSON results of a record's tool calls (unparseable previews are skipped)."""
    out = []
    for call in record.get("tool_calls") or []:
        try:
            parsed = json.loads(call.get("result_preview") or "")
        except (TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            out.append(parsed)
    return out


def _decimals(value: float) -> int:
    text = str(value)
    if "e" in text.lower() or "." not in text:
        return 0
    return len(text.split(".")[1])


def replay(bench_dir: Path) -> dict:
    key = json.loads((bench_dir / "qa_answer_key.json").read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in key["questions"]}
    rows, off_cases, misread_cases = [], [], []

    for model in MODELS:
        results = json.loads(
            (bench_dir / f"qa_results_{model}_estimate_ok.json").read_text(encoding="utf-8")
        )
        for cond, label in CONDITIONS:
            row = dict(model=model, condition=label, n=0, traced=0, exact=0, off=0,
                       off_graded_correct=0, off_le2=0, off_gt2=0)
            for rec in results["records"][cond]:
                q = questions[rec["id"]]
                tool_results = _tool_results(rec)

                if q.get("answer_type") == "yes_no":
                    counts = [r for r in tool_results if r.get("op") in COUNT_OPS and "result" in r]
                    said_yes = str(rec.get("parsed")).strip().lower() in ("yes", "true")
                    if counts and all(r["result"] == 0 for r in counts) and said_yes:
                        misread_cases.append((model, label, rec["id"], q.get("ground_truth"), rec.get("correct")))

                if rec.get("template") != "T4":
                    continue
                row["n"] += 1
                match = ROWS_RE.search(q["question"])
                if not match:
                    continue
                want_last, want_first = (int(g.replace(",", "")) for g in match.groups())
                answer = rec.get("parsed")
                if isinstance(answer, bool) or not isinstance(answer, (int, float)):
                    continue
                medians = [r for r in tool_results
                           if r.get("op") == "median" and isinstance(r.get("result"), (int, float))]
                dec = _decimals(answer)
                pairs = [(a, b) for a, b in itertools.permutations(medians, 2)
                         if round(a["result"] - b["result"], dec) == round(answer, dec)]
                if not pairs:
                    continue
                row["traced"] += 1
                if any(a.get("count") == want_last and b.get("count") == want_first for a, b in pairs):
                    row["exact"] += 1
                    continue
                row["off"] += 1
                if rec.get("correct"):
                    row["off_graded_correct"] += 1
                deviation, (a, b) = min(
                    ((abs(a.get("count", 0) - want_last) + abs(b.get("count", 0) - want_first), (a, b))
                     for a, b in pairs),
                    key=lambda item: item[0],
                )
                row["off_le2" if deviation <= 2 else "off_gt2"] += 1
                off_cases.append(dict(
                    model=model, condition=label, id=rec["id"],
                    want=(want_last, want_first), got=(a.get("count"), b.get("count")),
                    answer=answer, truth=q.get("ground_truth"), graded_correct=bool(rec.get("correct")),
                ))
            rows.append(row)

    totals = {k: sum(r[k] for r in rows) for k in
              ("n", "traced", "exact", "off", "off_graded_correct", "off_le2", "off_gt2")}
    return dict(rows=rows, totals=totals, off_cases=off_cases, misread_cases=misread_cases)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Folder holding qa_answer_key.json and the qa_results files.")
    parser.add_argument("--list", action="store_true", help="List every off-slice and misread case.")
    args = parser.parse_args()
    out = replay(args.dir)

    print("### Slice replay: did traced T4 answers query the rows the question named?\n")
    print("| Model | Condition | T4 answers | Traced | Exact slices | Off | Off, graded correct | Off by <=2 rows | Off by >2 rows |")
    print("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in out["rows"]:
        print(f"| `{r['model']}` | {r['condition']} | {r['n']} | {r['traced']} | {r['exact']} | {r['off']} "
              f"| {r['off_graded_correct']} | {r['off_le2']} | {r['off_gt2']} |")
    t = out["totals"]
    print(f"| **Total** | | **{t['n']}** | **{t['traced']}** | **{t['exact']}** | **{t['off']}** "
          f"| **{t['off_graded_correct']}** | **{t['off_le2']}** | **{t['off_gt2']}** |")
    print(f"\n{t['off']} of {t['traced']} traced answers queried a different number of rows than the "
          f"question named; {t['off_graded_correct']} of those {t['off']} were graded correct.")
    print("CAVEAT: row counts only. A query with the right count but shifted time boundaries is not detected.")

    m = out["misread_cases"]
    by_model = {model: sum(1 for c in m if c[0] == model) for model in MODELS}
    print(f"\n### Misread results: 'yes' after every count returned zero\n")
    print(f"{len(m)} answers ({', '.join(f'{k}: {v}' for k, v in by_model.items())}); "
          f"{sum(1 for c in m if c[4])} of them graded correct.")

    if args.list:
        print("\n### Off-slice cases (want = last, first rows; got = rows queried)\n")
        for c in out["off_cases"]:
            print(f"- {c['model']} | {c['condition']} | {c['id']}: want {c['want']}, got {c['got']}, "
                  f"answer {c['answer']}, truth {c['truth']}, graded_correct={c['graded_correct']}")
        print("\n### Misread cases\n")
        for model, label, qid, truth, correct in m:
            print(f"- {model} | {label} | {qid}: said yes, truth {truth}, graded_correct={correct}")


if __name__ == "__main__":
    main()
