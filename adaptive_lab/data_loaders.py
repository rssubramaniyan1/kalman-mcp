"""Stdlib-only live oceanographic, seismic, generic JSON/CSV, and preset time-series loaders."""

from __future__ import annotations

import csv
import io
import json
import math
import random
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any

import numpy as np

try:
    from .kalman_adaptive import generate_regime_shift_demo
except ImportError:
    from kalman_adaptive import generate_regime_shift_demo

PRESET_REGIME_SHIFT = "preset:regime_shift_demo"
PRESET_BOSS_FIGHT = "preset:boss_fight_demo"
PRESET_HETEROSCEDASTIC_STORM = "preset:heteroscedastic_storm"
PRESET_EVENT_STORM = "preset:event_storm"
PRESET_STORM_EMBEDDED_SHIFT = "preset:storm_embedded_shift"
HTTP_TIMEOUT_S = 10.0

_COORD_META_COLS = {
    "time",
    "timestamp",
    "datetime",
    "date",
    "t",
    "lat",
    "latitude",
    "lon",
    "longitude",
    "depth",
    "z",
    "station",
    "station_id",
    "platform",
    "id",
    "qc",
    "quality",
    "flag",
}

_NDBC_TIME_COLS = {"yy", "yyyy", "mm", "dd", "hh", "min"}
_NDBC_SENTINEL_STRS = {"", "mm", "nan", "na", "null", "none", "99", "99.0", "99.00", "999", "999.0", "9999", "9999.0"}


def _fetch_error(detail: str) -> ValueError:
    return ValueError(
        f"FETCH_ERROR: {detail} "
        f"Next step: Verify the URL/column schema or fall back to one of the built-in presets: "
        f"'{PRESET_BOSS_FIGHT}', '{PRESET_HETEROSCEDASTIC_STORM}', "
        f"'{PRESET_EVENT_STORM}', or '{PRESET_REGIME_SHIFT}'."
    )


def generate_boss_fight_demo(seed: int = 77) -> list[dict[str, float]]:
    """Deterministic 250-point stress test: calm -> outlier glitch -> slow drift -> step jump -> high plateau.

    Phases:
      - t =   0..60 : calm baseline at 20.0 (sigma = 0.55)
      - t =      61 : single-tick outlier glitch (+16.0)
      - t =  62..130: slow gradual drift from 20.0 up to ~27.0 (+0.10/step)
      - t = 131..249: sudden +15.0 step jump to 42.0 -> calm high plateau (sigma = 0.55)
    """
    rng = np.random.default_rng(seed)
    series: list[dict[str, float]] = []
    for t in range(250):
        if t <= 61:
            truth = 20.0
        elif t <= 130:
            truth = 20.0 + (t - 61) * 0.10
        else:
            truth = 42.0

        val = truth + float(rng.normal(0.0, 0.55))
        if t == 61:
            val += 16.0  # Single-tick outlier glitch

        series.append(
            {
                "t": float(t),
                "value": round(val, 4),
                "truth": round(truth, 4),
            }
        )
    return series


def generate_heteroscedastic_storm_demo(seed: int = 42) -> list[dict[str, float]]:
    """Deterministic 200-point heteroscedastic noise storm centered at 50.0.

    Phases:
      - t =   0..69 : calm baseline around 50.0 (±0.5 jitter)
      - t =  70..129: storm plateau around 50.0 (~10x higher noise variance, ±8.0 jitter)
      - t = 130..199: calm recovery back to ±0.5 jitter
    """
    rng = random.Random(seed)
    series: list[dict[str, float]] = []
    for t in range(200):
        truth = 50.0
        if 70 <= t <= 129:
            jitter = max(-8.0, min(8.0, rng.gauss(0.0, 4.0)))
        else:
            jitter = max(-0.5, min(0.5, rng.gauss(0.0, 0.22)))
        series.append(
            {
                "t": float(t),
                "value": round(truth + jitter, 4),
                "truth": truth,
            }
        )
    return series


def generate_event_storm_demo(seed: int = 42) -> list[dict[str, float]]:
    """Deterministic 300-point series with 14 distinct spaced bursts/shifts (>8 debounced windows)."""
    rng = random.Random(seed)
    # 14 well-separated regime shifts / bursts of varying magnitudes to stress-test top-K peak_nis ranking
    burst_specs: dict[int, float] = {
        20: 9.0,
        40: -14.0,
        60: 22.0,
        80: -11.0,
        100: 18.0,
        120: -26.0,
        140: 13.0,
        160: -19.0,
        180: 28.0,
        200: -12.0,
        220: 16.0,
        240: -24.0,
        260: 10.0,
        280: -21.0,
    }
    level = 50.0
    series: list[dict[str, float]] = []
    for t in range(300):
        if t in burst_specs:
            level += burst_specs[t]
        jitter = rng.gauss(0.0, 0.35)
        series.append(
            {
                "t": float(t),
                "value": round(level + jitter, 4),
                "truth": round(level, 4),
            }
        )
    return series


def generate_storm_with_embedded_shift_demo(seed: int = 42) -> list[dict[str, float]]:
    """Out-of-sample compound generator: variance storm containing an embedded level shift.

    Unseen during threshold hand-tuning:
      - t =   0..59 : calm baseline at 30.0 (sigma = 0.45)
      - t =  60..119: variance storm around 30.0 (sigma = 3.6)
      - t = 120..179: embedded +14.0 level shift to 44.0 while storm continues (sigma = 3.6)
      - t = 180..259: calm recovery at 44.0 (sigma = 0.45)
    """
    rng = np.random.default_rng(seed)
    series: list[dict[str, float]] = []
    for t in range(260):
        truth = 30.0 if t < 120 else 44.0
        sigma = 3.6 if 60 <= t < 180 else 0.45
        val = truth + float(rng.normal(0.0, sigma))
        series.append(
            {
                "t": float(t),
                "value": round(val, 4),
                "truth": round(truth, 4),
            }
        )
    return series


def _parse_iso_or_float_time(raw: str, fallback_idx: int) -> float:
    s = raw.strip()
    if not s:
        return float(fallback_idx)
    try:
        return float(s)
    except ValueError:
        pass
    iso = s[:-1] + "+00:00" if s.endswith("Z") else s
    dt = datetime.fromisoformat(iso)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return float(dt.timestamp())


def _try_parse_finite_float(raw: Any) -> float | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s.lower() in ("nan", "na", "null", "none", "mm", "--"):
        return None
    try:
        v = float(s)
    except ValueError:
        return None
    return v if math.isfinite(v) else None


def _parse_json_stream(
    raw_text: str,
    *,
    value_col: str | None,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    try:
        obj = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise _fetch_error(f"Invalid JSON response: {exc}.") from exc

    # Format C: USGS Earthquake GeoJSON ({"type": "FeatureCollection", "features": [...]})
    if isinstance(obj, dict) and isinstance(obj.get("features"), list):
        col = (value_col or "mag").strip()
        points: list[dict[str, float]] = []
        rows_dropped = 0
        for feat in obj["features"]:
            props = feat.get("properties") if isinstance(feat, dict) else None
            if not isinstance(props, dict):
                rows_dropped += 1
                continue
            t_ms = _try_parse_finite_float(props.get("time"))
            val = _try_parse_finite_float(props.get(col))
            if t_ms is None or val is None:
                rows_dropped += 1
                continue
            points.append({"t": round(t_ms / 1000.0, 3), "value": val})

        points.sort(key=lambda p: p["t"])
        if len(points) < 5:
            raise _fetch_error(
                f"USGS GeoJSON yielded fewer than 5 valid '{col}' points (dropped {rows_dropped})."
            )
        return points, {"format": "usgs_geojson", "value_col": col, "rows_dropped": rows_dropped}

    # Format D (JSON): Generic JSON list or dict wrapping a list
    rows_raw: Any = obj
    if isinstance(obj, dict):
        for key in ("data", "series", "points", "observations", "values", "items"):
            if isinstance(obj.get(key), list):
                rows_raw = obj[key]
                break
    if not isinstance(rows_raw, list):
        raise _fetch_error("JSON response does not contain a list of telemetry rows or GeoJSON 'features'.")

    chosen_col = value_col or "value"
    points = []
    rows_dropped = 0
    for idx, item in enumerate(rows_raw):
        if isinstance(item, (int, float)):
            val = _try_parse_finite_float(item)
            if val is None:
                rows_dropped += 1
                continue
            points.append({"t": float(idx), "value": val})
        elif isinstance(item, dict):
            if value_col:
                raw_v = item.get(value_col)
            else:
                raw_v = item.get("value", item.get("y", item.get("v")))
            val = _try_parse_finite_float(raw_v)
            if val is None:
                rows_dropped += 1
                continue
            raw_t = item.get("t", item.get("time", item.get("x", idx)))
            try:
                t_val = _parse_iso_or_float_time(str(raw_t), idx)
            except ValueError:
                rows_dropped += 1
                continue
            pt: dict[str, float] = {"t": t_val, "value": val}
            truth_v = _try_parse_finite_float(item.get("truth"))
            if truth_v is not None:
                pt["truth"] = truth_v
            points.append(pt)
        else:
            rows_dropped += 1

    points.sort(key=lambda p: p["t"])
    if len(points) < 5:
        raise _fetch_error(
            f"Generic JSON yielded fewer than 5 valid numeric points for '{chosen_col}' (dropped {rows_dropped})."
        )
    return points, {"format": "generic_json", "value_col": chosen_col, "rows_dropped": rows_dropped}


def _parse_ndbc_txt(
    raw_text: str,
    *,
    value_col: str | None,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Parse NOAA NDBC Realtime2 space-delimited .txt files (newest-first -> sorted ascending)."""
    lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
    header_cols: list[str] = []
    data_lines: list[str] = []

    for ln in lines:
        if ln.startswith("#"):
            if not header_cols:
                cleaned = ln.lstrip("#").strip()
                header_cols = cleaned.split()
        else:
            data_lines.append(ln)

    if not header_cols or len(header_cols) < 6:
        raise _fetch_error("NDBC file is missing expected '#YY MM DD hh mm ...' header columns.")

    lower_map = {col.lower(): idx for idx, col in enumerate(header_cols)}

    # Resolve candidate columns in priority order
    if value_col:
        target = value_col.strip().lower()
        if target not in lower_map:
            raise _fetch_error(
                f"Requested column '{value_col}' not found in NDBC columns {header_cols}."
            )
        candidate_cols = [header_cols[lower_map[target]]]
    else:
        preferred = ["WVHT", "WSPD", "PRES"]
        candidate_cols = [header_cols[lower_map[c.lower()]] for c in preferred if c.lower() in lower_map]
        for col in header_cols[5:]:
            if col not in candidate_cols and col.lower() not in _NDBC_TIME_COLS:
                candidate_cols.append(col)

    best_points: list[dict[str, float]] = []
    best_col = candidate_cols[0] if candidate_cols else "WVHT"
    best_dropped = 0

    for col_name in candidate_cols:
        col_idx = lower_map[col_name.lower()]
        pts: list[dict[str, float]] = []
        dropped = 0
        for row_str in data_lines:
            parts = row_str.split()
            if len(parts) <= max(4, col_idx):
                dropped += 1
                continue
            raw_val = parts[col_idx].strip()
            if raw_val.lower() in _NDBC_SENTINEL_STRS:
                dropped += 1
                continue
            val = _try_parse_finite_float(raw_val)
            if val is None or val in (99.0, 999.0, 9999.0):
                dropped += 1
                continue
            try:
                yr = int(parts[0])
                if yr < 100:
                    yr += 2000
                mo, dy, hr, mn = int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])
                ts = datetime(yr, mo, dy, hr, mn, tzinfo=timezone.utc).timestamp()
            except ValueError:
                dropped += 1
                continue
            pts.append({"t": float(ts), "value": val})

        if len(pts) >= 5 or value_col:
            best_points, best_col, best_dropped = pts, col_name, dropped
            break
        if len(pts) > len(best_points):
            best_points, best_col, best_dropped = pts, col_name, dropped

    best_points.sort(key=lambda p: p["t"])
    if len(best_points) < 5:
        raise _fetch_error(
            f"NDBC stream yielded fewer than 5 valid '{best_col}' readings after filtering sentinels (dropped {best_dropped})."
        )
    return best_points, {"format": "ndbc_realtime2_txt", "value_col": best_col, "rows_dropped": best_dropped}


def _looks_like_erddap_units_row(row: list[str]) -> bool:
    """Detect ERDDAP's 2nd row of units (e.g. 'UTC,degrees_north,degree_C' or empty unit cells)."""
    if not row:
        return False
    non_empty = [c.strip() for c in row if c.strip()]
    if not non_empty:
        return True
    # If any cell parses as a finite float or ISO-8601 timestamp, this is a data row, not a units row
    for cell in non_empty:
        if _try_parse_finite_float(cell) is not None:
            return False
        if "T" in cell and len(cell) >= 16:
            try:
                _parse_iso_or_float_time(cell, 0)
                return False
            except ValueError:
                pass
    return True


def _parse_csv_stream(
    raw_text: str,
    *,
    is_erddap_url: bool,
    value_col: str | None,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Parse NOAA ERDDAP CSV (2-row header with units) or generic CSV."""
    reader = csv.reader(io.StringIO(raw_text))
    rows = [r for r in reader if r and any(cell.strip() for cell in r)]
    if len(rows) < 5:
        raise _fetch_error("CSV response contains fewer than 5 rows.")

    first_row = [c.strip() for c in rows[0]]
    has_header = any(_try_parse_finite_float(c) is None for c in first_row if c)

    if not has_header:
        # Pure headerless numeric CSV (1 or 2 columns)
        points: list[dict[str, float]] = []
        rows_dropped = 0
        for idx, row in enumerate(rows):
            if len(row) >= 2:
                t_v = _try_parse_finite_float(row[0])
                v = _try_parse_finite_float(row[1])
                if t_v is None or v is None:
                    rows_dropped += 1
                    continue
                points.append({"t": t_v, "value": v})
            else:
                v = _try_parse_finite_float(row[0])
                if v is None:
                    rows_dropped += 1
                    continue
                points.append({"t": float(idx), "value": v})
        points.sort(key=lambda p: p["t"])
        if len(points) < 5:
            raise _fetch_error(f"Headerless CSV yielded fewer than 5 valid numeric rows (dropped {rows_dropped}).")
        return points, {"format": "generic_csv", "value_col": "value", "rows_dropped": rows_dropped}

    headers = first_row
    lower_headers = [h.lower() for h in headers]

    # Detect and skip ERDDAP 2nd units row
    has_units_row = len(rows) > 2 and (is_erddap_url or _looks_like_erddap_units_row(rows[1]))
    if is_erddap_url and len(rows) > 2 and not _looks_like_erddap_units_row(rows[1]):
        has_units_row = False
    data_rows = rows[2:] if has_units_row else rows[1:]
    fmt = "erddap_csv" if (is_erddap_url or has_units_row) else "generic_csv"

    # Identify time column if present
    time_idx: int | None = None
    for candidate in ("time", "timestamp", "datetime", "date", "t"):
        if candidate in lower_headers:
            time_idx = lower_headers.index(candidate)
            break

    # Identify value column
    if value_col:
        target = value_col.strip().lower()
        if target not in lower_headers:
            raise _fetch_error(
                f"Requested column '{value_col}' not found in CSV headers {headers}."
            )
        val_idx = lower_headers.index(target)
        chosen_col = headers[val_idx]
    else:
        val_idx = -1
        chosen_col = ""
        # First prefer explicit 'value' column if present
        if "value" in lower_headers:
            val_idx = lower_headers.index("value")
            chosen_col = headers[val_idx]
        else:
            # Pick first column with numeric values that isn't time/lat/lon/metadata
            for ci, h_low in enumerate(lower_headers):
                if ci == time_idx or h_low in _COORD_META_COLS:
                    continue
                if any(
                    len(r) > ci and _try_parse_finite_float(r[ci]) is not None
                    for r in data_rows[:25]
                ):
                    val_idx = ci
                    chosen_col = headers[ci]
                    break
        if val_idx < 0:
            raise _fetch_error(f"Could not find a numeric telemetry column in CSV headers {headers}.")

    points = []
    rows_dropped = 0
    for idx, row in enumerate(data_rows):
        if len(row) <= val_idx:
            rows_dropped += 1
            continue
        val = _try_parse_finite_float(row[val_idx])
        if val is None:
            rows_dropped += 1
            continue
        if time_idx is not None and len(row) > time_idx:
            try:
                t_val = _parse_iso_or_float_time(row[time_idx], idx)
            except ValueError:
                rows_dropped += 1
                continue
        else:
            t_val = float(idx)
        points.append({"t": t_val, "value": val})

    points.sort(key=lambda p: p["t"])
    if len(points) < 5:
        raise _fetch_error(
            f"CSV yielded fewer than 5 valid '{chosen_col}' rows after dropping NaNs (dropped {rows_dropped})."
        )
    return points, {"format": fmt, "value_col": chosen_col, "rows_dropped": rows_dropped}


def load_time_series(
    source_url: str,
    value_col: str | None = None,
    max_points: int = 300,
) -> tuple[list[dict[str, float]], dict[str, Any]]:
    """Load and normalize a 1D time-series from built-in presets or live HTTP endpoints.

    Supports:
      - Presets: `preset:regime_shift_demo`, `preset:boss_fight_demo`
      - Live NOAA ERDDAP CSV (2-row header with units)
      - Live NOAA NDBC Realtime2 `.txt` (newest-first, `MM`/`99.0` sentinels)
      - Live USGS Earthquake GeoJSON (`features[].properties.{time, mag}`)
      - Generic JSON/CSV time-series
    """
    src = (source_url or "").strip()
    if not src:
        raise _fetch_error("source_url cannot be empty.")
    if max_points < 5:
        raise _fetch_error("max_points must be >= 5.")

    def _finalize_preset(pts: list[dict[str, float]]) -> tuple[list[dict[str, float]], dict[str, Any]]:
        total_rows = len(pts)
        meta: dict[str, Any] = {"format": "preset", "value_col": "value", "rows_dropped": 0}
        if total_rows > max_points:
            pts = pts[-max_points:]
            meta["total_rows"] = total_rows
            meta["truncated"] = True
        return pts, meta

    if src == PRESET_REGIME_SHIFT:
        return _finalize_preset(generate_regime_shift_demo())

    if src == PRESET_BOSS_FIGHT:
        return _finalize_preset(generate_boss_fight_demo())

    if src == PRESET_HETEROSCEDASTIC_STORM:
        return _finalize_preset(generate_heteroscedastic_storm_demo())

    if src == PRESET_EVENT_STORM:
        return _finalize_preset(generate_event_storm_demo())

    if src == PRESET_STORM_EMBEDDED_SHIFT:
        return _finalize_preset(generate_storm_with_embedded_shift_demo())

    parsed = urllib.parse.urlparse(src)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise _fetch_error(
            f"Invalid URL '{src}'. Only http://, https://, or built-in presets "
            f"('{PRESET_BOSS_FIGHT}', '{PRESET_HETEROSCEDASTIC_STORM}', '{PRESET_EVENT_STORM}', '{PRESET_REGIME_SHIFT}') are supported."
        )

    req = urllib.request.Request(
        src,
        headers={
            "User-Agent": "kalman-adaptive-lab-mcp/1.0",
            "Accept": "application/json, text/csv, text/plain, */*",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_S) as resp:
            content_type = resp.headers.get("Content-Type", "") if resp.headers else ""
            raw_text = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raise _fetch_error(f"HTTP {exc.code} fetching '{src}' ({exc.reason}).") from exc
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise _fetch_error(f"Network/timeout error fetching '{src}': {exc}.") from exc

    stripped = raw_text.lstrip()
    if not stripped:
        raise _fetch_error(f"Empty response body from '{src}'.")

    src_lower = src.lower()
    if "json" in content_type.lower() or stripped[0] in ("{", "["):
        points, meta = _parse_json_stream(stripped, value_col=value_col)
    elif "ndbc.noaa.gov/data/realtime2/" in src_lower or stripped.startswith("#YY") or stripped.startswith("#YYYY"):
        points, meta = _parse_ndbc_txt(stripped, value_col=value_col)
    else:
        is_erddap = "erddap" in src_lower
        points, meta = _parse_csv_stream(stripped, is_erddap_url=is_erddap, value_col=value_col)

    # Down-slice to the most recent max_points after ascending sort, recording truncation honestly
    total_rows = len(points)
    if total_rows > max_points:
        points = points[-max_points:]
        meta = {**meta, "total_rows": total_rows, "truncated": True}

    return points, meta
