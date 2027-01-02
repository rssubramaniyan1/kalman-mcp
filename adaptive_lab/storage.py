"""Safe local JSON CRUD store with read-only permission guard, corruption recovery, and actionable errors."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import tempfile
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_PROFILES_PATH = Path(__file__).resolve().parent / "profiles.json"
DEFAULT_STREAM_STATES_PATH = Path(__file__).resolve().parent / "stream_states.json"
MUTATING_ACTIONS = {"create", "update", "delete"}
VALID_ACTIONS = {"create", "read", "update", "delete", "list", "inspect_window"}

_PROCESS_LOCKS_GUARD = threading.Lock()
_PROCESS_LOCKS: dict[Path, threading.Lock] = {}


class StoreCorruptError(Exception):
    """Raised when a JSON store file on disk contains malformed JSON."""


def _get_thread_lock(store_path: Path) -> threading.Lock:
    key = store_path.resolve()
    with _PROCESS_LOCKS_GUARD:
        lock = _PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _PROCESS_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _exclusive_store_lock(store_path: Path) -> Iterator[None]:
    """Acquire an exclusive thread + OS file lock around read-modify-write for `store_path`."""
    store_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = store_path.parent / f".{store_path.name}.lock"
    thread_lock = _get_thread_lock(store_path)
    with thread_lock:
        with lock_path.open("a+b") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def _load_store(store_path: Path) -> dict[str, Any]:
    if not store_path.exists():
        return {}
    raw = store_path.read_text(encoding="utf-8").strip()
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise StoreCorruptError(
            f"CORRUPT_STORE: Could not parse JSON in '{store_path.name}' "
            f"(line {exc.lineno}, col {exc.colno}: {exc.msg}). "
            f"Next step: Repair or back up and remove '{store_path.name}' to reset an empty store, then retry."
        ) from exc
    if not isinstance(data, dict):
        raise StoreCorruptError(
            f"CORRUPT_STORE: Expected top-level JSON object in '{store_path.name}', "
            f"got {type(data).__name__}. "
            f"Next step: Replace '{store_path.name}' with '{{}}' or delete it to reset an empty store, then retry."
        )
    return data


def _save_store(store_path: Path, data: dict[str, Any]) -> None:
    store_path.parent.mkdir(parents=True, exist_ok=True)
    payload_text = json.dumps(data, indent=2)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=store_path.parent,
            prefix=f".{store_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_name = tmp_file.name
            tmp_file.write(payload_text)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, store_path)
    except BaseException:
        if tmp_name is not None:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except OSError:
                pass
        raise


def read_profile_or_none(profile_id: str, store_path: Path | None = None) -> dict[str, Any] | None:
    """Read a stored profile by ID without raising on missing ID (propagates StoreCorruptError if corrupt)."""
    path = store_path or DEFAULT_PROFILES_PATH
    store = _load_store(path)
    profile = store.get(profile_id)
    return profile if isinstance(profile, dict) else None


def list_profile_ids(store_path: Path | None = None) -> list[str]:
    """Return sorted profile IDs currently stored on disk."""
    path = store_path or DEFAULT_PROFILES_PATH
    return sorted(_load_store(path).keys())


def manage_profile(
    action: str,
    profile_id: str,
    payload: dict[str, Any] | None = None,
    *,
    caller_role: str = "readonly",
    approved: bool = False,
    t_start: float | None = None,
    t_end: float | None = None,
    store_path: Path | None = None,
) -> dict[str, Any] | str:
    """Perform safe local JSON CRUD on calibrated filter profiles.

    Enforces read-only permission guards before touching disk and returns actionable
    errors containing 'Next step:' recovery hints on permission, corruption, or lookup failures.
    """
    act = (action or "").strip().lower()
    role = (caller_role or "readonly").strip().lower()
    pid = (profile_id or "").strip()
    path = store_path or DEFAULT_PROFILES_PATH

    if act not in VALID_ACTIONS:
        return (
            f"INVALID_ACTION: Unsupported action '{action}'. "
            f"Next step: Use one of {sorted(VALID_ACTIONS)}."
        )

    # Permission guard runs strictly BEFORE any disk read/write
    if act in MUTATING_ACTIONS:
        if role == "readonly":
            return (
                f"PERMISSION_DENIED: Server is running in reader mode and cannot '{act}' profile '{pid}'. "
                f"Disk was not modified. Next step: Obtain explicit user approval and re-run with a writer "
                f"server session (--role writer or ADAPTIVE_LAB_ROLE=writer)."
            )
        if role != "editor" or not approved:
            return (
                f"PERMISSION_DENIED: Mutating action '{act}' on profile '{pid}' requires a writer-authorized "
                f"server session with explicit user approval. Disk was not modified. "
                f"Next step: Obtain explicit user approval and re-run with --role writer (ADAPTIVE_LAB_ROLE=writer)."
            )

    if act not in MUTATING_ACTIONS:
        try:
            store = _load_store(path)
        except StoreCorruptError as exc:
            return str(exc)

        if act == "list":
            return {
                "ok": True,
                "action": "list",
                "profile_ids": sorted(store.keys()),
                "count": len(store),
            }

        if not pid:
            return (
                "INVALID_PROFILE_ID: profile_id cannot be empty. "
                "Next step: Provide a non-empty profile_id (e.g. 'demo_shift_01') or call "
                "manage_filter_profiles(action='list', profile_id='*') to inspect existing IDs."
            )

        if act == "read":
            if pid not in store:
                existing = sorted(store.keys())
                return (
                    f"NOT_FOUND: Profile '{pid}' does not exist (existing IDs: {existing}). "
                    f"Next step: Create '{pid}' first after obtaining approval or call action='list' "
                    f"to inspect existing IDs."
                )
            return {
                "ok": True,
                "action": "read",
                "profile_id": pid,
                "profile": store[pid],
            }

        # act == "inspect_window"
        if pid not in store:
            existing = sorted(store.keys())
            return (
                f"NOT_FOUND: Profile '{pid}' does not exist (existing IDs: {existing}). "
                f"Next step: Create '{pid}' first or call action='list' to inspect existing IDs."
            )
        profile = store[pid]
        timeline = profile.get("timeline")
        if not isinstance(timeline, list):
            return (
                f"INVALID_PROFILE: Profile '{pid}' does not contain a raw timeline to inspect. "
                f"Next step: Re-run fetch_and_benchmark_stream and save/update '{pid}' so the cached timeline is stored."
            )
        lo = t_start if t_start is not None else (payload.get("t_start") if isinstance(payload, dict) else None)
        hi = t_end if t_end is not None else (payload.get("t_end") if isinstance(payload, dict) else None)
        try:
            lo_f = float(lo) if lo is not None else float("-inf")
            hi_f = float(hi) if hi is not None else float("inf")
        except (TypeError, ValueError):
            return (
                f"INVALID_BOUNDS: t_start and t_end must be numeric (got t_start={lo!r}, t_end={hi!r}). "
                f"Next step: Pass finite numeric t_start/t_end values matching the profile's timeline "
                f"(or omit them to inspect the full timeline)."
            )
        if (lo is not None and not math.isfinite(lo_f)) or (hi is not None and not math.isfinite(hi_f)):
            return (
                f"INVALID_BOUNDS: t_start and t_end must be finite numbers (got t_start={lo!r}, t_end={hi!r}). "
                f"Next step: Pass finite numeric bounds matching the profile's timeline and retry."
            )
        if lo_f > hi_f:
            lo_f, hi_f = hi_f, lo_f

        sliced = [pt for pt in timeline if lo_f <= float(pt.get("t", 0.0)) <= hi_f]
        return {
            "ok": True,
            "action": "inspect_window",
            "profile_id": pid,
            "t_start": lo_f if lo is not None else (sliced[0]["t"] if sliced else None),
            "t_end": hi_f if hi is not None else (sliced[-1]["t"] if sliced else None),
            "count": len(sliced),
            "points": sliced,
        }

    if not pid:
        return (
            "INVALID_PROFILE_ID: profile_id cannot be empty. "
            "Next step: Provide a non-empty profile_id (e.g. 'demo_shift_01') or call "
            "manage_filter_profiles(action='list', profile_id='*') to inspect existing IDs."
        )

    # Exclusive lock wraps the full read-modify-write cycle for mutating actions
    with _exclusive_store_lock(path):
        try:
            store = _load_store(path)
        except StoreCorruptError as exc:
            return str(exc)

        if act == "create":
            if pid in store:
                return (
                    f"ALREADY_EXISTS: Profile '{pid}' already exists. "
                    f"Next step: Use action='update' on '{pid}' to overwrite or update it."
                )
            if not isinstance(payload, dict) or not payload:
                return (
                    f"INVALID_PAYLOAD: Creating profile '{pid}' requires a non-empty JSON payload dict. "
                    f"Next step: Run fetch_and_benchmark_stream first and pass its result as payload."
                )
            now_iso = datetime.now(timezone.utc).isoformat()
            record = {
                **payload,
                "profile_id": pid,
                "created_at": now_iso,
                "updated_at": now_iso,
            }
            store[pid] = record
            _save_store(path, store)
            return {
                "ok": True,
                "action": "create",
                "profile_id": pid,
                "saved_path": str(path),
                "profile": record,
            }

        if act == "update":
            if pid not in store:
                existing = sorted(store.keys())
                return (
                    f"NOT_FOUND: Cannot update missing profile '{pid}' (existing IDs: {existing}). "
                    f"Next step: Create '{pid}' first using action='create' or list existing IDs."
                )
            if not isinstance(payload, dict) or not payload:
                return (
                    f"INVALID_PAYLOAD: Updating profile '{pid}' requires a non-empty payload dict. "
                    f"Next step: Provide the fields to update in payload and re-run."
                )
            updated = {
                **store[pid],
                **payload,
                "profile_id": pid,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
            store[pid] = updated
            _save_store(path, store)
            return {
                "ok": True,
                "action": "update",
                "profile_id": pid,
                "saved_path": str(path),
                "profile": updated,
            }

        # act == "delete"
        if pid not in store:
            existing = sorted(store.keys())
            return (
                f"NOT_FOUND: Cannot delete missing profile '{pid}' (existing IDs: {existing}). "
                f"Next step: Verify the profile_id or call action='list' to inspect existing IDs."
            )
        del store[pid]
        _save_store(path, store)
        return {
            "ok": True,
            "action": "delete",
            "profile_id": pid,
            "deleted": True,
        }


def save_stream_state(
    stream_id: str,
    state_dict: dict[str, Any],
    *,
    caller_role: str = "readonly",
    approved: bool = False,
    store_path: Path | None = None,
) -> dict[str, Any] | str:
    """Persist an O(1) StreamingAdaptiveKF state dict safely to stream_states.json."""
    sid = (stream_id or "").strip()
    role = (caller_role or "readonly").strip().lower()
    path = store_path or DEFAULT_STREAM_STATES_PATH

    if role == "readonly":
        return (
            f"PERMISSION_DENIED: Read-only callers are not authorized to save stream state '{sid}'. "
            f"Disk was not modified. Next step: Request explicit user approval and persist through an authorized editor session."
        )
    if role != "editor" or not approved:
        return (
            f"PERMISSION_DENIED: Saving stream state '{sid}' requires an authorized editor role with explicit user approval. "
            f"Disk was not modified. Next step: Obtain explicit user approval before retrying."
        )
    if not sid:
        return "INVALID_STREAM_ID: stream_id cannot be empty. Next step: Provide a non-empty stream_id."
    if not isinstance(state_dict, dict) or not state_dict:
        return "INVALID_STATE: state_dict must be a non-empty dict from StreamingAdaptiveKF.to_dict()."

    with _exclusive_store_lock(path):
        try:
            store = _load_store(path)
        except StoreCorruptError as exc:
            return str(exc)

        store[sid] = {
            "stream_id": sid,
            "state": state_dict,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }
        _save_store(path, store)
        return {
            "ok": True,
            "stream_id": sid,
            "saved_path": str(path),
            "state": state_dict,
        }


def load_stream_state(
    stream_id: str,
    *,
    store_path: Path | None = None,
) -> dict[str, Any] | str:
    """Load a persisted StreamingAdaptiveKF state dict from stream_states.json."""
    sid = (stream_id or "").strip()
    path = store_path or DEFAULT_STREAM_STATES_PATH
    try:
        store = _load_store(path)
    except StoreCorruptError as exc:
        return str(exc)

    entry = store.get(sid)
    if not isinstance(entry, dict) or not isinstance(entry.get("state"), dict):
        existing = sorted(store.keys())
        return (
            f"NOT_FOUND: Stream state '{sid}' does not exist (existing stream IDs: {existing}). "
            f"Next step: Initialize a StreamingAdaptiveKF and persist it with save_stream_state first."
        )
    return dict(entry["state"])
