"""Export the 6 Step-2 review stills (1920x1080 PNG) for Scenes 5 and 6.

Does NOT render full animated scenes or synthesize voice.
Outputs to gitignored `adaptive_lab/video/work/stills/`.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

VIDEO_DIR = Path(__file__).resolve().parent
MEDIA_DIR = VIDEO_DIR / "work" / "manim_media"
STILLS_DIR = VIDEO_DIR / "work" / "stills"
STILLS_DIR.mkdir(parents=True, exist_ok=True)
MEDIA_DIR.mkdir(parents=True, exist_ok=True)

MANIM_BIN = VIDEO_DIR / ".venv" / "bin" / "manim"

STILLS = [
    ("scene5_filter.py", "Still01Scene5Gate", "still_01_s5_gate.png"),
    ("scene5_filter.py", "Still02Scene5Packet", "still_02_s5_packet.png"),
    ("scene6_experiment.py", "Still03Scene6NAB", "still_03_s6_nab.png"),
    ("scene6_experiment.py", "Still04Scene6LookupAcc", "still_04_s6_lookup_acc.png"),
    ("scene6_experiment.py", "Still05Scene6TokensCI", "still_05_s6_tokens_ci.png"),
    ("scene6_experiment.py", "Still06Scene6Discovery", "still_06_s6_discovery.png"),
]


def main() -> int:
    filt = set(sys.argv[1:])
    for script, cls_name, out_name in STILLS:
        if filt and out_name not in filt and cls_name not in filt:
            continue
        cmd = [
            str(MANIM_BIN),
            "-s",               # save last frame only (PNG)
            "-r", "1920,1080",  # 1080p exact
            "--format", "png",
            "--media_dir", str(MEDIA_DIR),
            "--disable_caching",
            str(VIDEO_DIR / script),
            cls_name,
        ]
        print(f"Rendering {out_name} ({cls_name})...")
        res = subprocess.run(cmd, cwd=str(VIDEO_DIR), capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr, file=sys.stderr)
            return res.returncode

        # Locate the generated PNG inside MEDIA_DIR/images/<stem>/
        stem = Path(script).stem
        candidates = sorted(
            (MEDIA_DIR / "images" / stem).glob(f"{cls_name}*.png"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not candidates:
            print(f"ERROR: no PNG produced for {cls_name}", file=sys.stderr)
            return 1
        dst = STILLS_DIR / out_name
        shutil.copy2(candidates[0], dst)
        print(f"  -> {dst} ({dst.stat().st_size:,} bytes)")

    print("\nAll 6 review stills exported cleanly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
