"""Per-sentence Kokoro TTS narration synthesizer for Kalman Adaptive Lab video.

Reads `adaptive_lab/video/narration.md`, splits each scene's `**SPOKEN:**` block
into paragraphs and sentences, synthesizes every sentence cleanly with Kokoro ONNX,
inserts natural inter-sentence (0.22s) and inter-paragraph (0.45s) pauses, writes
`work/audio/scene_01.wav`..`scene_10.wav`, and records exact per-sentence start/end
timestamps in `work/audio/durations.json` so animations can cue every reveal to
the exact sentence that introduces it.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from kokoro_onnx import Kokoro

VIDEO_DIR = Path(__file__).resolve().parent
NARRATION_MD = VIDEO_DIR / "narration.md"
MODELS_DIR = VIDEO_DIR / "models"
AUDIO_DIR = VIDEO_DIR / "work" / "audio"

VOICE_LANG = {
    "bm_george": "en-gb",
    "am_michael": "en-us",
}

PAUSE_BETWEEN_SENTENCES_SEC = 0.22
PAUSE_BETWEEN_PARAGRAPHS_SEC = 0.45
TAIL_PAD_SEC = 0.35


def split_sentences(paragraph: str) -> list[str]:
    """Split a spoken paragraph into sentences while preserving decimals like 70.10 or 97.5."""
    # Split on [.?!] followed by whitespace (not inside numbers like 70.10)
    parts = [s.strip() for s in re.split(r"(?<=[.?!])\s+", paragraph.strip()) if s.strip()]
    return parts


def parse_spoken_scenes(md_path: Path = NARRATION_MD) -> list[dict[str, Any]]:
    text = md_path.read_text(encoding="utf-8")
    blocks = re.split(r"(?m)^## Scene (\d+)\s+—\s+(.*)$", text)
    scenes: list[dict[str, Any]] = []
    for i in range(1, len(blocks), 3):
        num = int(blocks[i])
        title = blocks[i + 1].strip()
        body = blocks[i + 2]
        spoken = body.split("**SPOKEN:**", 1)[1].split("---", 1)[0].strip()
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", spoken) if p.strip()]
        sent_list: list[dict[str, Any]] = []
        s_idx = 0
        for p_idx, para in enumerate(paragraphs):
            sents = split_sentences(para)
            for k, stxt in enumerate(sents):
                sent_list.append(
                    {
                        "index": s_idx,
                        "para_index": p_idx,
                        "is_para_end": (k == len(sents) - 1),
                        "text": stxt,
                    }
                )
                s_idx += 1
        scenes.append(
            {
                "scene": num,
                "title": title,
                "spoken": spoken,
                "paragraphs": paragraphs,
                "sentences": sent_list,
                "word_count": len(spoken.split()),
            }
        )
    return scenes


def synthesize_all(voice: str, speed: float = 1.0) -> dict[str, Any]:
    if voice not in VOICE_LANG:
        raise ValueError(f"Unsupported voice '{voice}'. Choose one of: {sorted(VOICE_LANG)}")
    lang = VOICE_LANG[voice]
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    kokoro = Kokoro(
        str(MODELS_DIR / "kokoro-v1.0.onnx"),
        str(MODELS_DIR / "voices-v1.0.bin"),
    )
    scenes = parse_spoken_scenes()
    meta: dict[str, Any] = {
        "voice": voice,
        "lang": lang,
        "speed": speed,
        "pause_between_sentences_sec": PAUSE_BETWEEN_SENTENCES_SEC,
        "pause_between_paragraphs_sec": PAUSE_BETWEEN_PARAGRAPHS_SEC,
        "tail_pad_sec": TAIL_PAD_SEC,
        "scenes": {},
        "total_duration_sec": 0.0,
    }

    total_sec = 0.0
    for sc in scenes:
        num = sc["scene"]
        chunks: list[np.ndarray] = []
        sent_records: list[dict[str, Any]] = []
        para_durs = [0.0 for _ in sc["paragraphs"]]
        cursor_samples = 0
        sr = 24000

        n_sents = len(sc["sentences"])
        for idx, srec in enumerate(sc["sentences"]):
            samples, sr = kokoro.create(srec["text"], voice=voice, speed=speed, lang=lang)
            samples = np.asarray(samples, dtype=np.float32)
            start_sec = cursor_samples / float(sr)
            speech_sec = len(samples) / float(sr)
            chunks.append(samples)
            cursor_samples += len(samples)

            if idx == n_sents - 1:
                pad_sec = TAIL_PAD_SEC
            elif srec["is_para_end"]:
                pad_sec = PAUSE_BETWEEN_PARAGRAPHS_SEC
            else:
                pad_sec = PAUSE_BETWEEN_SENTENCES_SEC

            pad_n = int(round(pad_sec * sr))
            if pad_n > 0:
                chunks.append(np.zeros(pad_n, dtype=np.float32))
                cursor_samples += pad_n

            end_sec = cursor_samples / float(sr)
            para_durs[srec["para_index"]] += (end_sec - start_sec)
            sent_records.append(
                {
                    "index": srec["index"],
                    "para_index": srec["para_index"],
                    "text": srec["text"],
                    "start_sec": round(start_sec, 3),
                    "speech_end_sec": round(start_sec + speech_sec, 3),
                    "end_sec": round(end_sec, 3),
                    "duration_sec": round(end_sec - start_sec, 3),
                }
            )

        full_audio = np.concatenate(chunks)
        wav_path = AUDIO_DIR / f"scene_{num:02d}.wav"
        sf.write(str(wav_path), full_audio, sr)
        sc_dur = round(len(full_audio) / float(sr), 3)
        total_sec += sc_dur

        meta["scenes"][str(num)] = {
            "scene": num,
            "title": sc["title"],
            "wav": str(wav_path),
            "sample_rate": sr,
            "word_count": sc["word_count"],
            "duration_sec": sc_dur,
            "paragraph_durations_sec": [round(x, 3) for x in para_durs],
            "sentences": sent_records,
        }
        print(
            f"Scene {num:02d}: {sc_dur:6.2f}s  ({sc['word_count']:3d} words, "
            f"{len(sent_records):2d} sents) -> {wav_path.name}"
        )

    meta["total_duration_sec"] = round(total_sec, 3)
    out_json = AUDIO_DIR / "durations.json"
    out_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nTotal narrated runtime ({voice}): {total_sec:.2f}s ({total_sec/60.0:.2f} min)")
    print(f"Saved per-sentence timings -> {out_json}")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Synthesize per-sentence Kokoro narration WAVs.")
    parser.add_argument("--voice", choices=sorted(VOICE_LANG), required=True)
    parser.add_argument("--speed", type=float, default=1.0)
    args = parser.parse_args()
    synthesize_all(args.voice, speed=args.speed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
