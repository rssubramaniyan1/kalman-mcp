"""Step 3 video assembly for Kalman Adaptive Lab MCP explainer.

Produces:
  - `adaptive_lab/video/renders/kalman_adaptive_lab.mp4` (1920x1080, 30 fps, H.264, yuv420p + AAC audio)
  - `adaptive_lab/video/captions.srt` (external SRT captions, NOT burned in)
  - 12 evenly spread review frames under `adaptive_lab/video/work/final_review_frames/`

Design constraints:
  - Renders Manim card scenes 1, 9, and 10 (`cards_scenes.py`) at 1920x1080 @ 30 fps.
  - Encodes every scene (1..10) to identical H.264 parameters (1920x1080, 30 fps,
    high profile, level 4.1, yuv420p, timescale 30000, silent), fitted cleanly to
    its exact per-scene audio duration (no speeding up while text must be read;
    all 6 live clips stay at 1.0x!).
  - Joins all 10 scenes WITHOUT re-encoding video (`-c:v copy`).
  - Concatenates all 10 WAVs sample-accurately, encodes audio once to AAC, and
    muxes with joined video WITHOUT re-encoding video (`-c:v copy -c:a copy`).
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import srt
from PIL import Image, ImageDraw, ImageFont

VIDEO_DIR = Path(__file__).resolve().parent
WORK_DIR = VIDEO_DIR / "work"
AUDIO_DIR = WORK_DIR / "audio"
SCENES_DIR = WORK_DIR / "scenes"
CLIPS_DIR = VIDEO_DIR / "clips"
ASSEMBLED_DIR = WORK_DIR / "assembled"
RENDERS_DIR = VIDEO_DIR / "renders"
REVIEW_DIR = WORK_DIR / "final_review_frames"
MEDIA_DIR = WORK_DIR / "manim_media"
MANIM_BIN = VIDEO_DIR / ".venv" / "bin" / "manim"

for d in (SCENES_DIR, ASSEMBLED_DIR, RENDERS_DIR, REVIEW_DIR):
    d.mkdir(parents=True, exist_ok=True)

COMMON_X264 = [
    "-r", "30",
    "-c:v", "libx264",
    "-profile:v", "high",
    "-level:v", "4.1",
    "-pix_fmt", "yuv420p",
    "-crf", "18",
    "-preset", "medium",
    "-video_track_timescale", "30000",
    "-g", "60",
    "-an",
]

SCENE8_CAPTION_TEXT = (
    "Replay, one question type: 132 of 186 answers traced, 1 of those wrong; "
    "46 of 47 wrong answers did not trace (39 unfinished)"
)


def _run(cmd: list[str]) -> None:
    res = subprocess.run(cmd, cwd=str(VIDEO_DIR), capture_output=True, text=True)
    if res.returncode != 0:
        print("CMD FAILED:", " ".join(cmd), file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        raise RuntimeError(f"Command failed with exit code {res.returncode}")


def _probe_duration(path: Path, stream: str = "v:0") -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", stream,
            "-show_entries", "stream=duration", "-of", "csv=p=0", str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def _snap30(sec: float) -> float:
    """Snap duration to nearest 1/30s frame boundary."""
    return round(sec * 30.0) / 30.0


def render_card_scenes() -> None:
    """Render Manim Scenes 1, 9, and 10 at 1920x1080 @ 30 fps."""
    targets = [
        ("Scene1ColdOpen", "scene_01_video.mp4"),
        ("Scene9RetiredLimits", "scene_09_video.mp4"),
        ("Scene10Close", "scene_10_video.mp4"),
    ]
    for cls_name, out_name in targets:
        print(f"[cards] Rendering {out_name} ({cls_name})...")
        cmd = [
            str(MANIM_BIN),
            "-r", "1920,1080",
            "--fps", "30",
            "--media_dir", str(MEDIA_DIR),
            str(VIDEO_DIR / "cards_scenes.py"),
            cls_name,
        ]
        res = subprocess.run(cmd, cwd=str(VIDEO_DIR))
        if res.returncode != 0:
            raise RuntimeError(f"Manim failed on {cls_name}")
        cands = sorted(
            (MEDIA_DIR / "videos" / "cards_scenes").rglob(f"{cls_name}.mp4"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not cands:
            raise FileNotFoundError(f"No MP4 found for {cls_name}")
        shutil.copy2(cands[0], SCENES_DIR / out_name)


def make_scene8_caption_overlay() -> Path:
    """Render a crisp 1920x1080 transparent PNG bottom caption card for Scene 8."""
    out_png = WORK_DIR / "scene8_replay_caption.png"
    img = Image.new("RGBA", (1920, 1080), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
    if not Path(font_path).exists():
        font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    font = ImageFont.truetype(font_path, 22)

    bbox = draw.textbbox((0, 0), SCENE8_CAPTION_TEXT, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad_x, pad_y = 32, 18
    box_w = tw + pad_x * 2
    box_h = th + pad_y * 2
    x0 = (1920 - box_w) // 2
    y0 = 1080 - box_h - 24
    x1, y1 = x0 + box_w, y0 + box_h

    draw.rounded_rectangle(
        [x0, y0, x1, y1],
        radius=12,
        fill=(10, 15, 28, 235),
        outline=(56, 189, 248, 255),
        width=2,
    )
    draw.text((x0 + pad_x, y0 + pad_y - bbox[1]), SCENE8_CAPTION_TEXT, font=font, fill=(248, 250, 252, 255))
    img.save(out_png)
    return out_png


def encode_animated_scene(src_mp4: Path, out_mp4: Path, target_dur: float) -> None:
    """Normalize Manim animated scene to exact COMMON_X264 + exact target_dur (cloning last frame if short by <=0.3s)."""
    src_dur = _probe_duration(src_mp4)
    target = _snap30(target_dur)
    pad = max(0.0, target - src_dur + 0.25)
    vf = f"scale=1920:1080,fps=30,tpad=stop_mode=clone:stop_duration={pad:.3f},trim=duration={target:.4f},setpts=PTS-STARTPTS"
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(src_mp4), "-vf", vf, *COMMON_X264, str(out_mp4)])


def encode_scene2_l1(out_mp4: Path, sc_meta: dict[str, Any]) -> None:
    """Scene 2 (L1_main.mp4): terminal during P0+P1, live 125%-zoom dashboard during P2+P3+P4 (all 1.0x!)."""
    src = CLIPS_DIR / "L1_main.mp4"
    paras = [float(x) for x in sc_meta["paragraph_durations_sec"]]
    target = _snap30(float(sc_meta["duration_sec"]))
    term_dur = _snap30(paras[0] + paras[1])  # ~18.47s
    dash_dur = _snap30(target - term_dur)    # ~69.50s

    # Part A: Terminal segment (t=11.0s..29.47s of L1_main.mp4 -> shows prompt, all 3 live tool calls, final answer)
    # Part B: Dashboard segment starting cleanly after white flash (t=45.0s..92.07s):
    #   Hold 11.0s on top KPI / Error card during P2 ("Look at the error card..."),
    #   then play live top-to-bottom scroll (45.0s..92.0s = 47.0s at 1.0x),
    #   then clone-hold final bottom Compressed Packet view for remaining ~11.5s.
    l1_dur = _probe_duration(src)
    dash_start = 45.0
    dash_avail = max(10.0, l1_dur - dash_start - 0.1)
    top_hold = 11.0
    tail_hold = max(0.0, dash_dur - top_hold - dash_avail + 0.5)

    fc = (
        f"[0:v]trim=start=11.0:duration={term_dur:.4f},setpts=PTS-STARTPTS,fps=30[v_term];"
        f"[0:v]trim=start={dash_start:.2f}:duration=0.10,setpts=PTS-STARTPTS,fps=30,"
        f"tpad=stop_mode=clone:stop_duration={top_hold:.4f},trim=duration={top_hold:.4f},setpts=PTS-STARTPTS[v_dtop];"
        f"[0:v]trim=start={dash_start:.2f}:end={l1_dur - 0.1:.3f},setpts=PTS-STARTPTS,fps=30,"
        f"tpad=stop_mode=clone:stop_duration={tail_hold:.4f}[v_dscroll];"
        f"[v_dtop][v_dscroll]concat=n=2:v=1:a=0,trim=duration={dash_dur:.4f},setpts=PTS-STARTPTS[v_dash];"
        f"[v_term][v_dash]concat=n=2:v=1:a=0,scale=1920:1080,fps=30,trim=duration={target:.4f},setpts=PTS-STARTPTS[vout]"
    )
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-filter_complex", fc, "-map", "[vout]", *COMMON_X264, str(out_mp4)])


def encode_scene3_l2_l3(out_mp4: Path, sc_meta: dict[str, Any]) -> None:
    """Scene 3: L2_refused.mp4 during P0+P1, then L3_error.mp4 during P2 (all 1.0x!)."""
    l2 = CLIPS_DIR / "L2_refused.mp4"
    l3 = CLIPS_DIR / "L3_error.mp4"
    paras = [float(x) for x in sc_meta["paragraph_durations_sec"]]
    target = _snap30(float(sc_meta["duration_sec"]))
    l2_dur_target = _snap30(paras[0] + paras[1])  # ~38.87s
    l3_dur_target = _snap30(target - l2_dur_target)  # ~21.57s

    l2_src_dur = _probe_duration(l2)
    l2_pad = max(0.0, l2_dur_target - l2_src_dur + 0.5)
    # L3 finishes printing at ~20s; skip first 2.5s blank wait so all recovery lines + answer are shown cleanly
    l3_start = 2.5
    l3_src_dur = _probe_duration(l3)
    l3_pad = max(0.0, l3_dur_target - (l3_src_dur - l3_start) + 0.5)

    fc = (
        f"[0:v]fps=30,tpad=stop_mode=clone:stop_duration={l2_pad:.4f},trim=duration={l2_dur_target:.4f},setpts=PTS-STARTPTS[v0];"
        f"[1:v]trim=start={l3_start:.2f},setpts=PTS-STARTPTS,fps=30,"
        f"tpad=stop_mode=clone:stop_duration={l3_pad:.4f},trim=duration={l3_dur_target:.4f},setpts=PTS-STARTPTS[v1];"
        f"[v0][v1]concat=n=2:v=1:a=0,scale=1920:1080,fps=30,trim=duration={target:.4f},setpts=PTS-STARTPTS[vout]"
    )
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(l2), "-i", str(l3),
        "-filter_complex", fc, "-map", "[vout]", *COMMON_X264, str(out_mp4),
    ])


def encode_simple_trim(src_mp4: Path, out_mp4: Path, target_dur: float, *, start_sec: float = 0.0) -> None:
    """Trim/hold a live clip cleanly at 1.0x speed to exact target_dur."""
    src_dur = _probe_duration(src_mp4)
    target = _snap30(target_dur)
    avail = max(0.1, src_dur - start_sec)
    pad = max(0.0, target - avail + 0.5)
    vf = (
        f"trim=start={start_sec:.3f},setpts=PTS-STARTPTS,scale=1920:1080,fps=30,"
        f"tpad=stop_mode=clone:stop_duration={pad:.4f},trim=duration={target:.4f},setpts=PTS-STARTPTS"
    )
    _run(["ffmpeg", "-y", "-v", "error", "-i", str(src_mp4), "-vf", vf, *COMMON_X264, str(out_mp4)])


def encode_scene8_l6_with_caption(out_mp4: Path, sc_meta: dict[str, Any], caption_png: Path) -> None:
    """Scene 8 (L6_ledger.mp4): Case A (P0+P1), then Case D (P2+P3) + approved replay caption overlay (1.0x!)."""
    src = CLIPS_DIR / "L6_ledger.mp4"
    paras = [float(x) for x in sc_meta["paragraph_durations_sec"]]
    target = _snap30(float(sc_meta["duration_sec"]))
    case_a_target = _snap30(paras[0] + paras[1])  # ~20.97s
    case_d_target = _snap30(target - case_a_target)  # ~44.53s

    # Case A scrolls cleanly from t=4.0s to t=24.97s (shows header -> certificate)
    # Case D starts cleanly after launcher flash at t=40.5s through end (77.57s = 37.07s) + hold on 12.9% line
    src_dur = _probe_duration(src)
    d_start = 40.5
    d_avail = max(10.0, src_dur - d_start - 0.1)
    d_pad = max(0.0, case_d_target - d_avail + 0.5)

    # Show approved replay caption cleanly during the final 16s of Scene 8 (while on Case D certificate)
    cap_start = max(case_a_target + 22.0, target - 16.5)

    fc = (
        f"[0:v]trim=start=4.0:duration={case_a_target:.4f},setpts=PTS-STARTPTS,fps=30[va];"
        f"[0:v]trim=start={d_start:.2f}:end={src_dur - 0.1:.3f},setpts=PTS-STARTPTS,fps=30,"
        f"tpad=stop_mode=clone:stop_duration={d_pad:.4f},trim=duration={case_d_target:.4f},setpts=PTS-STARTPTS[vd];"
        f"[va][vd]concat=n=2:v=1:a=0,scale=1920:1080,fps=30,trim=duration={target:.4f},setpts=PTS-STARTPTS[vbase];"
        f"[vbase][1:v]overlay=0:0:enable='gte(t,{cap_start:.2f})'[vout]"
    )
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(src), "-i", str(caption_png),
        "-filter_complex", fc, "-map", "[vout]", *COMMON_X264, str(out_mp4),
    ])


def build_captions_srt(meta: dict[str, Any], scene_video_durs: list[float], out_srt: Path) -> int:
    """Build clean external captions.srt from exact cumulative scene video offsets + per-sentence timings."""
    subs: list[srt.Subtitle] = []
    idx = 1
    offset = 0.0
    for sc_num in range(1, 11):
        sc = meta["scenes"][str(sc_num)]
        for srec in sc["sentences"]:
            t0 = offset + float(srec["start_sec"])
            t1 = offset + float(srec["speech_end_sec"])
            if t1 <= t0 + 0.1:
                t1 = offset + float(srec["end_sec"])
            wrapped = "\n".join(textwrap.wrap(srec["text"].strip(), width=68))
            subs.append(
                srt.Subtitle(
                    index=idx,
                    start=dt.timedelta(seconds=t0),
                    end=dt.timedelta(seconds=t1),
                    content=wrapped,
                )
            )
            idx += 1
        offset += scene_video_durs[sc_num - 1]

    out_srt.write_text(srt.compose(subs), encoding="utf-8")
    return len(subs)


def main() -> int:
    meta = json.loads((AUDIO_DIR / "durations.json").read_text(encoding="utf-8"))
    total_audio = float(meta["total_duration_sec"])
    if total_audio > 585.0:
        raise RuntimeError(f"Total audio {total_audio:.2f}s exceeds 585s cap!")

    # 1. Render Manim card scenes 1, 9, 10
    render_card_scenes()

    # 2. Generate Scene 8 transparent PNG caption overlay
    cap_png = make_scene8_caption_overlay()

    # 3. Encode all 10 scenes with identical H.264 parameters
    scene_mp4s: list[Path] = []
    scene_video_durs: list[float] = []
    scene_audio_durs: list[float] = []

    for sc_num in range(1, 11):
        sc = meta["scenes"][str(sc_num)]
        dur = float(sc["duration_sec"])
        out_mp4 = ASSEMBLED_DIR / f"scene_{sc_num:02d}.mp4"
        print(f"[encode] Scene {sc_num:02d} (target {dur:.3f}s) -> {out_mp4.name}")

        if sc_num in (1, 5, 6, 9, 10):
            encode_animated_scene(SCENES_DIR / f"scene_{sc_num:02d}_video.mp4", out_mp4, dur)
        elif sc_num == 2:
            encode_scene2_l1(out_mp4, sc)
        elif sc_num == 3:
            encode_scene3_l2_l3(out_mp4, sc)
        elif sc_num == 4:
            encode_simple_trim(CLIPS_DIR / "L4_tests.mp4", out_mp4, dur, start_sec=0.0)
        elif sc_num == 7:
            encode_simple_trim(CLIPS_DIR / "L5_board.mp4", out_mp4, dur, start_sec=1.5)
        elif sc_num == 8:
            encode_scene8_l6_with_caption(out_mp4, sc, cap_png)

        vdur = _probe_duration(out_mp4)
        scene_mp4s.append(out_mp4)
        scene_video_durs.append(vdur)
        scene_audio_durs.append(dur)
        print(f"         video={vdur:.3f}s | audio={dur:.3f}s | diff={vdur - dur:+.3f}s")

    # 4. Join all 10 scene videos WITHOUT re-encoding (`-c:v copy`)
    concat_txt = ASSEMBLED_DIR / "concat_video.txt"
    concat_txt.write_text(
        "\n".join(f"file '{p.resolve()}'" for p in scene_mp4s) + "\n",
        encoding="utf-8",
    )
    joined_video = ASSEMBLED_DIR / "joined_video.mp4"
    print("\n[concat] Joining 10 scene MP4s with -c:v copy (no video re-encode)...")
    _run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(concat_txt), "-c:v", "copy", str(joined_video)])

    # 5. Pad/align each scene WAV to its exact snapped video frame duration so cumulative sync drift stays < 0.02s!
    audio_chunks: list[np.ndarray] = []
    sr = 24000
    for sc_num, vdur in enumerate(scene_video_durs, 1):
        wav_p = AUDIO_DIR / f"scene_{sc_num:02d}.wav"
        data, sr = sf.read(str(wav_p), dtype="float32")
        target_samples = int(round(vdur * sr))
        if len(data) < target_samples:
            data = np.concatenate([data, np.zeros(target_samples - len(data), dtype=np.float32)])
        elif len(data) > target_samples:
            data = data[:target_samples]
        audio_chunks.append(data)

    full_wav = ASSEMBLED_DIR / "full_audio.wav"
    sf.write(str(full_wav), np.concatenate(audio_chunks), sr)
    full_m4a = ASSEMBLED_DIR / "full_audio.m4a"
    _run([
        "ffmpeg", "-y", "-v", "error", "-i", str(full_wav),
        "-ar", "48000", "-ac", "2", "-c:a", "aac", "-b:a", "192k", str(full_m4a),
    ])

    # 6. Mux joined video + AAC audio WITHOUT re-encoding video
    final_mp4 = RENDERS_DIR / "kalman_adaptive_lab.mp4"
    print(f"[mux] Muxing audio + joined video with -c:v copy -> {final_mp4}")
    _run([
        "ffmpeg", "-y", "-v", "error",
        "-i", str(joined_video),
        "-i", str(full_m4a),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "copy",
        "-movflags", "+faststart",
        str(final_mp4),
    ])

    # 7. Write captions.srt (external, not burned in)
    out_srt = VIDEO_DIR / "captions.srt"
    n_subs = build_captions_srt(meta, scene_video_durs, out_srt)
    print(f"[srt] Wrote {n_subs} subtitle entries -> {out_srt}")

    # 8. Extract 12 review frames spread across the final video + print sync & probe report
    for old in REVIEW_DIR.glob("*.png"):
        old.unlink()
    final_v = _probe_duration(final_mp4, "v:0")
    final_a = _probe_duration(final_mp4, "a:0")
    print(f"\n=== FINAL VIDEO SUMMARY ===")
    print(f"  File:  {final_mp4} ({final_mp4.stat().st_size:,} bytes)")
    print(f"  Video: {final_v:.3f}s | Audio: {final_a:.3f}s | Diff: {final_v - final_a:+.3f}s")

    # Compute exact scene start offsets in final video
    offsets: dict[int, float] = {}
    cur = 0.0
    for idx_sc, vd in enumerate(scene_video_durs, 1):
        offsets[idx_sc] = round(cur, 3)
        cur += vd
    print("  Scene start offsets:", offsets)

    # 12 spread review timestamps spanning all 10 scenes
    review_pts = [
        (1, offsets[1] + 10.0, "s01_cold_open"),
        (2, offsets[2] + 15.5, "s02_l1_terminal"),
        (2, offsets[2] + 55.0, "s02_l1_dashboard"),
        (3, offsets[3] + 22.0, "s03_l2_refused"),
        (3, offsets[3] + 55.0, "s03_l3_recovery"),
        (4, offsets[4] + 14.0, "s04_l4_tests"),
        (5, offsets[5] + 33.5, "s05_filter_gate"),
        (6, offsets[6] + 115.0, "s06_lookup_acc"),
        (6, offsets[6] + 160.0, "s06_discovery"),
        (7, offsets[7] + 45.0, "s07_l5_board"),
        (8, offsets[8] + 58.0, "s08_l6_caption"),
        (10, offsets[10] + 12.0, "s10_close_card"),
    ]
    print("\n=== 12 REVIEW FRAMES ===")
    for i, (sc_id, ts, tag) in enumerate(review_pts, 1):
        ts_c = max(0.5, min(final_v - 0.5, ts))
        png = REVIEW_DIR / f"final_{i:02d}_{tag}_{ts_c:.1f}s.png"
        _run(["ffmpeg", "-y", "-v", "error", "-ss", f"{ts_c:.2f}", "-i", str(final_mp4), "-frames:v", "1", str(png)])
        print(f"  {i:02d}. t={ts_c:6.1f}s (Scene {sc_id:02d}) -> {png.name}")

    # Save assembly manifest for exact sync verification
    manifest = {
        "final_mp4": str(final_mp4),
        "captions_srt": str(out_srt),
        "subtitle_count": n_subs,
        "final_video_sec": round(final_v, 3),
        "final_audio_sec": round(final_a, 3),
        "scene_offsets_sec": offsets,
        "scene_video_durs_sec": [round(x, 3) for x in scene_video_durs],
        "scene_audio_durs_sec": [round(x, 3) for x in scene_audio_durs],
    }
    (WORK_DIR / "assembly_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
