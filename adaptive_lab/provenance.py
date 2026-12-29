"""Session-scoped call ledger and deterministic `verify_answer` provenance checker.

Every `exact_aggregate` tool call on the MCP server is recorded in a bounded
per-session ledger (`max_calls_per_session=200`, `max_sessions=50`, oldest
evicted). `verify_answer` recomputes each numeric claim strictly from the
caller's named `source_calls` — it never searches the ledger for a value that
happens to match.
"""

from __future__ import annotations

import math
import re
from collections import OrderedDict
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, ROUND_HALF_UP
from typing import Any

MAX_CALLS_PER_SESSION = 200
MAX_SESSIONS = 50
DEFAULT_SESSION_ID = "default"

VALID_HOW_OPS: tuple[str, ...] = ("returned", "diff", "ratio", "pct_change", "sum")

VERIFICATION_NOTE = (
    "Verified means each number traces to a tool call. "
    "It does not mean the answer addresses the question."
)


def claim_decimal_places(raw_value: int | float | str) -> int:
    """Return the number of decimal places `raw_value` was written with."""
    if isinstance(raw_value, bool):
        raise ValueError("Claim value must be numeric, not bool.")
    if isinstance(raw_value, int):
        return 0
    s = str(raw_value).strip()
    try:
        d = Decimal(s)
    except InvalidOperation as exc:
        raise ValueError(f"Non-numeric claim value: {raw_value!r}") from exc
    if not d.is_finite():
        raise ValueError(f"Non-finite claim value: {raw_value!r}")
    exp = d.as_tuple().exponent
    if not isinstance(exp, int):
        raise ValueError(f"Non-finite claim value: {raw_value!r}")
    return max(0, -exp)


def matches_at_claim_precision(claim_value: int | float | str, recomputed: float | int) -> bool:
    """Return True iff `claim_value` equals `recomputed` rounded to `claim_value`'s decimal places.

    Uses exact Decimal quantization (accepting both HALF_UP and HALF_EVEN on exact .5 ties)
    so binary float artifacts never cause false mismatches.
    """
    if isinstance(claim_value, bool) or isinstance(recomputed, bool):
        return False
    if not math.isfinite(float(recomputed)):
        return False
    try:
        decimals = claim_decimal_places(claim_value)
        claim_dec = Decimal(str(claim_value).strip())
        recomp_dec = Decimal(str(recomputed))
    except (ValueError, InvalidOperation):
        return False

    quant = Decimal(1) if decimals == 0 else Decimal(10) ** (-decimals)
    q_up = recomp_dec.quantize(quant, rounding=ROUND_HALF_UP)
    q_even = recomp_dec.quantize(quant, rounding=ROUND_HALF_EVEN)
    return claim_dec == q_up or claim_dec == q_even


def extract_numeric_value_from_returned(returned: dict[str, Any]) -> float | int | None:
    """Extract the primary numeric value from an `exact_aggregate` response dict.

    For `argmax`/`argmin`, `result` is a timestamp and `value` holds the extreme's number.
    For all other ops (`min`, `max`, `mean`, `median`, `count`, `count_above`, `crossings_above`),
    `result` is the numeric aggregate.
    """
    if not isinstance(returned, dict) or "error" in returned:
        return None
    op = str(returned.get("op") or "").strip().lower()
    if op in ("argmax", "argmin"):
        val = returned.get("value")
    else:
        val = returned.get("result")
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    if not math.isfinite(float(val)):
        return None
    return val


class CallLedger:
    """Bounded in-memory per-session ledger of `exact_aggregate` calls."""

    def __init__(
        self,
        *,
        max_calls_per_session: int = MAX_CALLS_PER_SESSION,
        max_sessions: int = MAX_SESSIONS,
    ) -> None:
        self.max_calls_per_session = max(1, int(max_calls_per_session))
        self.max_sessions = max(1, int(max_sessions))
        # session_id -> {"next_id": int, "calls": OrderedDict[int, dict]}
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def _get_or_create_session(self, session_id: str) -> dict[str, Any]:
        sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID
        if sid in self._sessions:
            self._sessions.move_to_end(sid)
            return self._sessions[sid]
        sess = {"next_id": 1, "calls": OrderedDict()}
        self._sessions[sid] = sess
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return sess

    def record_call(
        self,
        *,
        session_id: str | None,
        op: str,
        stream: str | None,
        t_start: Any,
        t_end: Any,
        threshold: Any,
        returned: dict[str, Any],
    ) -> int:
        """Append a call to `session_id`'s ledger and return its monotonic `call_id` (1, 2, 3...)."""
        sess = self._get_or_create_session(session_id or DEFAULT_SESSION_ID)
        call_id = int(sess["next_id"])
        sess["next_id"] = call_id + 1

        returned_values: dict[str, Any] = {}
        for k in ("result", "value", "timestamp", "count", "error"):
            if k in returned:
                returned_values[k] = returned[k]

        entry = {
            "call_id": call_id,
            "op": str(op or "").strip().lower(),
            "stream": returned.get("stream") or stream,
            "t_start": returned.get("t_start", t_start),
            "t_end": returned.get("t_end", t_end),
            "threshold": returned.get("threshold", threshold),
            "returned": returned_values,
            "numeric_value": extract_numeric_value_from_returned(returned),
        }
        calls: OrderedDict[int, dict[str, Any]] = sess["calls"]
        calls[call_id] = entry
        while len(calls) > self.max_calls_per_session:
            calls.popitem(last=False)
        return call_id

    def get_call(self, session_id: str | None, call_id: int) -> dict[str, Any] | None:
        sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID
        sess = self._sessions.get(sid)
        if sess is None:
            return None
        return sess["calls"].get(int(call_id))

    def list_calls(self, session_id: str | None) -> list[dict[str, Any]]:
        sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID
        sess = self._sessions.get(sid)
        if sess is None:
            return []
        return list(sess["calls"].values())

    def session_streams(self, session_id: str | None) -> list[str]:
        streams: list[str] = []
        seen: set[str] = set()
        for entry in self.list_calls(session_id):
            st = entry.get("stream")
            if st and str(st) not in seen:
                seen.add(str(st))
                streams.append(str(st))
        return streams

    def session_ids(self) -> list[str]:
        return list(self._sessions.keys())

    def clear(self, session_id: str | None = None) -> None:
        if session_id is None:
            self._sessions.clear()
        else:
            sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID
            self._sessions.pop(sid, None)


# Regexes for scrubbing non-metric numbers out of `answer_text` before checking `unclaimed_numbers`
_ISO_DATETIME_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?Z?)?\b"
)
_TIME_ONLY_RE = re.compile(r"\b\d{2}:\d{2}:\d{2}(?:\.\d+)?\b")
_CALL_REF_RE = re.compile(
    r"(?:\bcall(?:_id)?\s*[=:#]?\s*\d+\b|#\d+\b)",
    flags=re.IGNORECASE,
)
_STREAM_FILENAME_RE = re.compile(
    r"[A-Za-z0-9_./-]*[A-Za-z][A-Za-z0-9_./-]*\.(?:csv|txt|json|parquet)\b",
    flags=re.IGNORECASE,
)
_IDENT_WITH_DIGITS_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]*\d[A-Za-z0-9_-]*\b")
_NUMBER_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(?![A-Za-z0-9_])"
)


def extract_answer_numbers(
    answer_text: str,
    *,
    stream_names: list[str] | None = None,
) -> list[str]:
    """Extract numeric tokens from `answer_text`, excluding dates, timestamps, stream IDs, and call refs."""
    if not answer_text:
        return []
    scrubbed = str(answer_text)

    # 1. Remove exact stream names and their basenames / stems (longest first)
    if stream_names:
        tokens_to_strip: set[str] = set()
        for sn in stream_names:
            s = str(sn).strip()
            if not s:
                continue
            tokens_to_strip.add(s)
            base = s.split("/")[-1]
            tokens_to_strip.add(base)
            if "." in base:
                tokens_to_strip.add(base.rsplit(".", 1)[0])
        for tok in sorted(tokens_to_strip, key=len, reverse=True):
            if tok:
                scrubbed = scrubbed.replace(tok, " ")

    # 2. Remove ISO dates/timestamps, time-of-day, call_id refs (#3, call #3, call 3), filenames, & alphanumeric IDs
    scrubbed = _ISO_DATETIME_RE.sub(" ", scrubbed)
    scrubbed = _TIME_ONLY_RE.sub(" ", scrubbed)
    scrubbed = _CALL_REF_RE.sub(" ", scrubbed)
    scrubbed = _STREAM_FILENAME_RE.sub(" ", scrubbed)
    scrubbed = _IDENT_WITH_DIGITS_RE.sub(" ", scrubbed)

    found: list[str] = []
    for m in _NUMBER_TOKEN_RE.finditer(scrubbed):
        raw_num = m.group(1).replace(",", "")
        # Strip leading '+' for canonical numeric string
        if raw_num.startswith("+"):
            raw_num = raw_num[1:]
        found.append(raw_num)
    return found


def verify_answer_against_ledger(
    ledger: CallLedger,
    claims: list[dict[str, Any]],
    *,
    answer_text: str = "",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Verify structured numeric claims strictly by recomputing from their named ledger `source_calls`.

    Supported `how` operations:
      - `"returned"`   : `v[0]` (1 call)
      - `"diff"`       : `v[0] - v[1]` (2 calls: `[a, b]` -> `a - b`)
      - `"ratio"`      : `v[0] / v[1]` (2 calls: `[numerator, denominator]` -> `a / b`)
      - `"pct_change"` : `((v[1] - v[0]) / v[0]) * 100.0` (2 calls: `[old, new]` -> `(new - old) / old * 100`)
      - `"sum"`        : `sum(v)` (1+ calls)

    Tolerance rule:
      A claim passes if its `value` equals the recomputed value after rounding the
      recomputed value to the number of decimal places the claim was written with.
      The server NEVER searches the ledger for an unclaimed value that happens to match.
    """
    sid = (session_id or DEFAULT_SESSION_ID).strip() or DEFAULT_SESSION_ID
    claim_results: list[dict[str, Any]] = []
    claimed_raw_values: list[int | float | str] = []

    for idx, claim in enumerate(claims or []):
        if not isinstance(claim, dict):
            claim_results.append(
                {
                    "index": idx,
                    "status": "mismatch",
                    "error": "Each claim must be a dict with 'value', 'source_calls', and 'how'.",
                }
            )
            continue

        raw_val = claim.get("value")
        src_calls = claim.get("source_calls")
        how = str(claim.get("how") or "").strip().lower()

        if raw_val is None or isinstance(raw_val, bool):
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "mismatch",
                    "error": "Missing or non-numeric 'value'.",
                }
            )
            continue

        try:
            _ = claim_decimal_places(raw_val)
        except ValueError as exc:
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "mismatch",
                    "error": str(exc),
                }
            )
            continue

        claimed_raw_values.append(raw_val)

        if not isinstance(src_calls, list) or len(src_calls) == 0:
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "unknown_call",
                    "missing_calls": [],
                    "error": "'source_calls' must be a non-empty list of call_ids.",
                }
            )
            continue

        if how not in VALID_HOW_OPS:
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "mismatch",
                    "error": f"Unknown 'how' operation '{how}'. Valid: {list(VALID_HOW_OPS)}.",
                }
            )
            continue

        missing_calls: list[Any] = []
        entries: list[dict[str, Any]] = []
        for cid in src_calls:
            if isinstance(cid, bool) or not isinstance(cid, int):
                try:
                    cid_int = int(cid)
                except (TypeError, ValueError):
                    missing_calls.append(cid)
                    continue
            else:
                cid_int = cid
            ent = ledger.get_call(sid, cid_int)
            if ent is None:
                missing_calls.append(cid_int)
            else:
                entries.append(ent)

        if missing_calls:
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "unknown_call",
                    "missing_calls": missing_calls,
                }
            )
            continue

        vals: list[float] = []
        bad_numeric = False
        for ent in entries:
            nv = ent.get("numeric_value")
            if nv is None:
                bad_numeric = True
                break
            vals.append(float(nv))

        if bad_numeric:
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "mismatch",
                    "recomputed": None,
                    "error": "One or more referenced calls did not return a numeric value.",
                }
            )
            continue

        recomputed: float | None = None
        op_err: str | None = None
        if how == "returned":
            if len(vals) != 1:
                op_err = "'returned' requires exactly 1 source_call."
            else:
                recomputed = vals[0]
        elif how == "diff":
            if len(vals) != 2:
                op_err = "'diff' requires exactly 2 source_calls ([a, b] -> a - b)."
            else:
                recomputed = vals[0] - vals[1]
        elif how == "ratio":
            if len(vals) != 2:
                op_err = "'ratio' requires exactly 2 source_calls ([a, b] -> a / b)."
            elif vals[1] == 0.0:
                op_err = "'ratio' denominator is zero."
            else:
                recomputed = vals[0] / vals[1]
        elif how == "pct_change":
            if len(vals) != 2:
                op_err = "'pct_change' requires exactly 2 source_calls ([old, new] -> (new - old) / old * 100)."
            elif vals[0] == 0.0:
                op_err = "'pct_change' baseline (first source_call) is zero."
            else:
                recomputed = ((vals[1] - vals[0]) / vals[0]) * 100.0
        elif how == "sum":
            recomputed = float(sum(vals))

        if op_err is not None or recomputed is None:
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "mismatch",
                    "recomputed": None,
                    "error": op_err,
                }
            )
            continue

        recomp_clean: float | int = (
            int(recomputed) if (recomputed.is_integer() and how in ("returned", "sum", "diff") and all(float(v).is_integer() for v in vals))
            else round(recomputed, 10)
        )
        if matches_at_claim_precision(raw_val, recomputed):
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "verified",
                    "recomputed": recomp_clean,
                }
            )
        else:
            claim_results.append(
                {
                    "index": idx,
                    "value": raw_val,
                    "source_calls": src_calls,
                    "how": how,
                    "status": "mismatch",
                    "recomputed": recomp_clean,
                }
            )

    # Extract numbers from answer_text and warn about any not covered by an explicit claim
    unclaimed_numbers: list[float | int] = []
    if answer_text:
        extracted = extract_answer_numbers(answer_text, stream_names=ledger.session_streams(sid))
        for num_str in extracted:
            covered = any(
                matches_at_claim_precision(num_str, float(Decimal(str(cv).strip())))
                or matches_at_claim_precision(cv, float(Decimal(num_str)))
                for cv in claimed_raw_values
            )
            if not covered:
                try:
                    d_num = Decimal(num_str)
                    parsed_num: float | int = int(d_num) if ("." not in num_str and "e" not in num_str.lower()) else float(d_num)
                except InvalidOperation:
                    continue
                unclaimed_numbers.append(parsed_num)

    all_ok = bool(claim_results) and all(c["status"] == "verified" for c in claim_results)
    return {
        "session_id": sid,
        "all_claims_verified": all_ok,
        "claims": claim_results,
        "unclaimed_numbers": unclaimed_numbers,
        "note": VERIFICATION_NOTE,
    }
