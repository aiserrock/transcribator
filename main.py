#!/usr/bin/env python3
"""Transcribator — offline video → SRT, optimized for Apple Silicon M3 Pro."""

import argparse
import time
from pathlib import Path

from tqdm import tqdm
from faster_whisper import WhisperModel, BatchedInferencePipeline

_tqdm_active = False


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    if _tqdm_active:
        tqdm.write(line)
    else:
        print(line, flush=True)

PRESETS = {
    # --- fast ---
    "flash":    ("tiny",           1, "Instant check, low quality"),
    "rapid":    ("base",           1, "Fast scan, basic quality"),
    "turbo":    ("large-v3-turbo", 1, "Fast draft, good quality"),
    "chapters": ("small",          1, "Chunked blocks for ChatGPT chapters"),
    # --- medium ---
    "standard": ("small",          3, "Standard subtitles (default)"),
    "balanced": ("medium",         1, "Medium model, single beam"),
    "detailed": ("medium",         3, "Medium model, solid quality"),
    # --- heavy ---
    "quality":  ("large-v3-turbo", 3, "Turbo large, triple beam"),
    "heavy":    ("large-v3-turbo", 5, "Turbo large, max beams"),
    "precise":  ("large-v3",       5, "Full large-v3, maximum accuracy"),
}


def hms(s: float) -> str:
    """Seconds → H:MM:SS for progress display."""
    s = max(int(s), 0)
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def srt_ts(s: float) -> str:
    """Seconds → SRT timestamp HH:MM:SS,mmm."""
    s = max(s, 0.0)
    h = int(s // 3600)
    m = int(s % 3600 // 60)
    sec = s % 60
    ws = int(sec)
    ms = int(round((sec - ws) * 1000))
    if ms == 1000:
        ws += 1
        ms = 0
    return f"{h:02d}:{m:02d}:{ws:02d},{ms:03d}"


def merge_segments(segments: list, gap: float = 3.0) -> list:
    """Merge segments into large blocks split by pauses > gap seconds (for chapters preset)."""
    if not segments:
        return []
    blocks = []
    cur_start = segments[0]["start"]
    cur_end = segments[0]["end"]
    cur_texts = [segments[0]["text"]]
    for seg in segments[1:]:
        if seg["start"] - cur_end > gap:
            blocks.append({"start": cur_start, "end": cur_end, "text": " ".join(cur_texts)})
            cur_start = seg["start"]
            cur_end = seg["end"]
            cur_texts = [seg["text"]]
        else:
            cur_end = seg["end"]
            cur_texts.append(seg["text"])
    blocks.append({"start": cur_start, "end": cur_end, "text": " ".join(cur_texts)})
    return blocks


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribator — offline video/audio → SRT")
    parser.add_argument("input", help="Path to audio/video file")
    parser.add_argument("-p", "--preset", choices=PRESETS, default="standard", help="Preset (default: standard)")
    parser.add_argument("--model", help="Override model from preset")
    parser.add_argument("--beam", type=int, help="Override beam size from preset")
    parser.add_argument("--lang", default="ru", help="Language code (default: ru)")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"File not found: {input_path}")

    preset_model, preset_beam, desc = PRESETS[args.preset]
    model_name = args.model or preset_model
    beam_size = args.beam if args.beam is not None else preset_beam

    log(f"Preset: {args.preset} ({desc})")
    log(f"Model: {model_name}  beam: {beam_size}  lang: {args.lang}")
    log(f"Input: {input_path}")

    log(f"Loading model '{model_name}' ...")
    t_load = time.monotonic()
    model = WhisperModel(model_name, compute_type="int8", cpu_threads=6)
    pipeline = BatchedInferencePipeline(model=model)
    log(f"Model loaded in {time.monotonic() - t_load:.1f}s")

    log("Starting transcription ...")
    segments_gen, info = pipeline.transcribe(
        str(input_path),
        language=args.lang,
        beam_size=beam_size,
        vad_filter=True,
        log_progress=True,
        batch_size=16,
        condition_on_previous_text=False,
    )

    duration = info.duration
    log(f"Duration: {hms(duration)}  lang: {info.language} (prob {info.language_probability:.2f})")

    global _tqdm_active
    _tqdm_active = True

    segments = []
    t0 = time.monotonic()
    last_summary = t0

    for s in segments_gen:
        seg = {"start": s.start, "end": s.end, "text": s.text.strip()}
        segments.append(seg)

        elapsed = time.monotonic() - t0
        progress = s.end / duration if duration > 0 else 0
        eta = (elapsed / progress * (1 - progress)) if progress > 0 else 0

        log(f"#{len(segments):<5d} [{hms(s.start)}-{hms(s.end)}] / {hms(duration)}  {progress * 100:3.0f}%  ETA {hms(eta)}  | {seg['text'][:80]}")

        now = time.monotonic()
        if now - last_summary >= 60:
            log(f"=== SUMMARY: {hms(elapsed)} elapsed | video {hms(s.end)}/{hms(duration)} ({progress * 100:.0f}%) | ETA {hms(eta)} | {len(segments)} segments ===")
            last_summary = now

    _tqdm_active = False
    elapsed_total = time.monotonic() - t0
    log(f"Transcription done in {hms(elapsed_total)} ({len(segments)} segments)")

    if args.preset == "chapters":
        segments = merge_segments(segments)

    out_srt = input_path.with_suffix(f".{args.preset}.srt")
    with out_srt.open("w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n{srt_ts(seg['start'])} --> {srt_ts(seg['end'])}\n{seg['text']}\n\n")

    log(f"Saved: {out_srt}  ({len(segments)} blocks)")


if __name__ == "__main__":
    main()
