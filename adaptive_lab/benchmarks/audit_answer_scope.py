#!/usr/bin/env python3
"""Audit saved Adaptive Lab runs with Python 3.10+ and the standard library.

From a kalman-mcp checkout, run
    python adaptive_lab/benchmarks/audit_answer_scope.py adaptive_lab/benchmarks
Add --details to list flagged attempts. No network, model calls or writes.

Written by an outside reviewer against the results committed at
d0ac4526ec91f79cfd87b333bda1660f6602b589 (unchanged since). This is a
post-hoc matching exercise. A possible source pair is not proof the model
relied on it. For T4, check the requested counts and outer timestamps from
the metadata prompts. This assumes contiguous range queries on one stream.
For T6, consider successful count_above calls matching the prompt exactly.
"""
import argparse
import json
import re
from collections import Counter
from decimal import Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP
from itertools import permutations
from pathlib import Path

MODELS = ("deepseek-v4p1-flash", "minimax-m3p1-flash")
MODES = ("bucketed", "packet", "metadata")
NUMBER = re.compile(r'"answer"\s*:\s*"?([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)')
SPAN = re.compile(r"start=([0-9: -]{19}) end=([0-9: -]{19})")
SIZES = re.compile(r"last (\d+) rows.*?first (\d+) rows")
THRESHOLD = re.compile(r"strictly exceed ([\d.eE+-]+)\?")


def written_number(record):
    if record.get("declined") or record.get("truncated"):
        return None
    values = NUMBER.findall(record.get("reply") or "")
    if values:
        return Decimal(values[-1])
    value = record.get("parsed")
    return Decimal(str(value)) if type(value) in (int, float) else None


def matches(value, difference):
    # Same final-precision rule as adaptive_lab/provenance.py.
    quantum = Decimal(1).scaleb(min(0, value.as_tuple().exponent))
    d = Decimal(str(difference))
    return any(d.quantize(quantum, rounding=mode) == value
               for mode in (ROUND_HALF_UP, ROUND_HALF_EVEN))


def results(record, operation):
    for call in record["tool_calls"]:
        args = call.get("args") or {}
        if call["tool"] != "exact_aggregate" or args.get("op") != operation:
            continue
        raw = call.get("result_preview", "").strip()
        if raw.startswith(("BUDGET EXHAUSTED", "ERROR")):
            continue
        # Fail visibly if a future preview has been cut short.
        obj = json.loads(raw)
        if "error" not in obj and obj["stream"] == record["streams"][0]:
            yield args, obj


def classify(record, span):
    value = written_number(record)
    if value is None:
        return "untraced", None
    last_n, first_n = map(int, SIZES.search(record["prompt"]).groups())
    medians = [obj for _, obj in results(record, "median")]
    pairs = [(a, b) for a, b in permutations(medians, 2)
             if matches(value, b["result"] - a["result"])]
    if not pairs:
        return "untraced", None
    # Use the best available evidence among all matching ordered pairs.
    gap = min(max(abs(a["count"] - first_n), abs(b["count"] - last_n))
              for a, b in pairs)
    if gap:
        return "row_count", gap
    if any((a["count"], b["count"]) == (first_n, last_n)
           and (a["t_start"], b["t_end"]) == span for a, b in pairs):
        return "aligned", 0
    return "boundary", 0


def check_threshold(record):
    meta = record["meta"]
    cutoff = Decimal(THRESHOLD.search(record["prompt"])[1])
    values = {obj["result"] for args, obj in results(record, "count_above")
              if args.get("t_start") == meta["t0"] and args.get("t_end") == meta["t1"]
              and Decimal(str(args["threshold"])) == cutoff}
    if len(values) > 1:
        raise ValueError(f"Conflicting counts for {record['id']}")
    return next(iter(values), None)


def audit(root, details=False):
    t4, t6, mismatch_ids = Counter(), Counter(), set()
    for model in MODELS:
        path = root / f"qa_results_{model}_estimate_ok.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        records = data["records"]
        spans = {r["id"]: SPAN.search(r["prompt"]).groups()
                 for r in records["metadata_exact_aggregate"] if r["template"] == "T4"}
        for mode in MODES:
            seen = set()
            for r in records[mode + "_exact_aggregate"]:
                if r["template"] not in ("T4", "T6"):
                    continue
                identifier = (model, mode, r["id"])
                if r["id"] in seen or r.get("api_error") or r.get("not_runnable"):
                    raise ValueError(f"Unexpected record {identifier}")
                seen.add(r["id"])
                if r["template"] == "T6":
                    t6["attempts"] += 1
                    result = check_threshold(r)
                    if result is not None:
                        t6["matched_count"] += 1
                    if result == 0:
                        t6[model, "zero"] += 1
                        if r["parsed"] == "yes":
                            t6[model, "contradictions"] += 1
                            mismatch_ids.add(r["id"])
                            if details:
                                print(*identifier, "zero reported as yes")
                    continue
                t4["attempts"] += 1
                status, gap = classify(r, spans[r["id"]])
                t4[status] += 1
                if status in ("row_count", "boundary"):
                    if gap and gap <= 2:
                        t4["small_gap"] += 1
                    outcome = "failed"
                    if r["correct"] and not r["truncated"] and not r["declined"]:
                        outcome = ("equals_key" if written_number(r) == Decimal(str(r["ground_truth"]))
                                   else "tolerance_only")
                    t4[status, outcome] += 1
                    if details:
                        print(*identifier, status, outcome)
    print("T4 attempts", t4["attempts"], "traced", t4["attempts"] - t4["untraced"],
          "aligned", t4["aligned"], "untraced", t4["untraced"])
    for status in ("row_count", "boundary"):
        print(status, t4[status], "equals key", t4[status, "equals_key"],
              "tolerance only", t4[status, "tolerance_only"], "failed", t4[status, "failed"])
    print("Count mismatches within two rows per slice", t4["small_gap"])
    print("T6 attempts", t6["attempts"], "with matched count", t6["matched_count"])
    for model in MODELS:
        print(model, "zero results", t6[model, "zero"], "answered yes", t6[model, "contradictions"])
    print("Distinct affected T6 questions", len(mismatch_ids))
    return t4, t6


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", type=Path, nargs="?", default=Path("adaptive_lab/benchmarks"))
    parser.add_argument("--details", action="store_true")
    options = parser.parse_args()
    audit(options.benchmarks, options.details)
