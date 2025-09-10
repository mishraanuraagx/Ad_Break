"""
Ad-Break & Metadata Tool (MVP)

Pipeline:
  1) Scene detection (scenedetect) to get cut points.
  2) Silence/low-energy detection (pydub) on full audio.
  3) Propose ad slots = low-energy centers near scene cuts, spaced by --min-gap.
  4) STT (Whisper tiny/base) on ± --context-window around each slot.
  5) Keyword extraction (KeyBERT) from local transcript.
  6) Export: outputs/{result.json, captions.srt, timeline.png}

Usage:
  python main.py --video clip.mp4
"""

import argparse
import json
import math
import os
from pathlib import Path
import subprocess
from typing import List, Tuple
from detectors.scenes import detect_scenes
from detectors.silence import detect_silence
from nlp.stt import transcribe
from nlp.keywords import extract_keywords
from visualize.timeline import plot_timeline


# ---------- ffmpeg helpers ----------
def run(cmd: List[str]) -> None:
    """Run a subprocess and raise on failure."""
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{proc.stderr}")

# make sure directly exist
def ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)

def extract_full_audio(video: Path, out_wav: Path, sr: int = 16000) -> None:
    # mono wav for pydub + whisper
    # Extract audio from the entire video:
    # "ffmpeg"   -> call the ffmpeg program
    # "-y"       -> overwrite output file if it already exists
    # "-i"       -> input file (the video path)
    # "-ac 1"    -> set audio channels to 1 (mono)
    # "-ar sr"   -> set audio sample rate to 'sr' (e.g. 16000 Hz)
    # "-vn"      -> disable video, keep only audio
    # out_wav    -> output .wav file path
    run([
        "ffmpeg", "-y", "-i", str(video),
        "-ac", "1", "-ar", str(sr), "-vn",
        str(out_wav)
    ])

def extract_audio_segment(video: Path, start_sec: float, dur_sec: float, out_wav: Path, sr: int = 16000) -> None:
    # Extract a specific audio segment from the video:
    # "ffmpeg"   -> call the ffmpeg program
    # "-y"       -> overwrite output file if it already exists
    # "-ss"      -> start time of the clip in seconds (seek position)
    # "-i"       -> input file (the video path)
    # "-t"       -> duration of the segment to keep (in seconds)
    # "-ac 1"    -> set audio channels to 1 (mono)
    # "-ar sr"   -> set audio sample rate to 'sr' (e.g. 16000 Hz)
    # "-vn"      -> disable video, keep only audio
    # out_wav    -> output .wav file path
    run([
        "ffmpeg", "-y", "-ss", str(max(0.0, start_sec)), "-i", str(video),
        "-t", str(max(0.1, dur_sec)),
        "-ac", "1", "-ar", str(sr), "-vn",
        str(out_wav)
    ])


# ---------- time helpers ----------
# check x is between lo and hi else max(lo, hi)
def clamp(x, lo, hi):
    return max(lo, min(hi, x))

def fmt_srt_time(sec: float) -> str:
    """seconds -> 'HH:MM:SS,mmm'"""
    sec = max(0.0, sec)
    h = int(sec // 3600)
    m = int((sec % 3600) // 60)
    s = int(sec % 60)
    ms = int(round((sec - math.floor(sec)) * 1000))
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


# ---------- core logic ----------
def pick_ad_slots(
    scene_cuts: List[float],
    silence_windows: List[Tuple[float, float]],
    max_dist_to_cut: float = 2.0,
    min_gap: float = 120.0
) -> List[float]:
    """
    Select ad slot timestamps by snapping low-energy window centers to nearby scene cuts.
    scene_cuts: list of cut times (sec)
    silence_windows: list of (start_sec, end_sec)
    Returns: sorted unique timestamps (sec)
    """
    # centers of silence windows
    centers = [(s + e) / 2.0 for s, e in silence_windows]
    candidates = []

    # for each cut, find a silence center within ±max_dist_to_cut sec (closest one)
    for cut in scene_cuts:
        close = [(abs(cut - c), c) for c in centers if abs(cut - c) <= max_dist_to_cut]
        if not close:
            continue
        _, best_center = min(close, key=lambda x: x[0])
        candidates.append(best_center)

    # dedupe + enforce min_gap between slots
    candidates = sorted(candidates)
    filtered = []
    for c in candidates:
        if not filtered or (c - filtered[-1]) >= min_gap:
            # find all candidates which are at least separated by a certain gap.
            filtered.append(c)
    return filtered


def write_srt(captions: List[Tuple[float, float, str]], out_path: Path) -> None:
    """
    captions: list of (start_sec, end_sec, text)
    """
    lines = []
    for i, (s, e, txt) in enumerate(captions, start=1):
        lines.append(str(i))
        lines.append(f"{fmt_srt_time(s)} --> {fmt_srt_time(e)}")
        # Soft-wrap long lines ~80 chars:
        wrapped = []
        cur = []
        count = 0
        for w in txt.split():
            if count + len(w) + 1 > 80:
                wrapped.append(" ".join(cur))
                cur = [w]
                count = len(w)
            else:
                cur.append(w)
                count += len(w) + 1
        if cur:
            wrapped.append(" ".join(cur))
        lines.extend(wrapped if wrapped else [txt])
        lines.append("")  # blank between cues
    out_path.write_text("\n".join(lines), encoding="utf-8")


def scene_list_to_seconds(scene_list) -> List[Tuple[float, float]]:
    """
    scenedetect returns list of (start_timecode, end_timecode) with .get_seconds()
    """
    secs = []
    for start_tc, end_tc in scene_list:
        secs.append((start_tc.get_seconds(), end_tc.get_seconds()))
    return secs


def main():
    ap = argparse.ArgumentParser(description="Local Ad-Break & Metadata Tool")
    ap.add_argument("--video", default="data/clip.mp4", help="Input video path (mp4/mkv)")
    ap.add_argument("--outdir", default="outputs", help="Output directory")
    ap.add_argument("--scene-threshold", type=float, default=30.0, help="SceneDetect content threshold")
    ap.add_argument("--silence-db", type=int, default=-40, help="Silence threshold in dBFS for pydub")
    ap.add_argument("--min-silence-ms", type=int, default=1000, help="Minimum silence length in ms")
    ap.add_argument("--max-dist-to-cut", type=float, default=2.0, help="Max distance (sec) to snap ad slot to scene cut")
    ap.add_argument("--min-gap", type=float, default=120.0, help="Min gap (sec) between ad slots")
    ap.add_argument("--context-window", type=float, default=10.0, help="+/- seconds around ad slot for STT")
    ap.add_argument("--keywords", type=int, default=5, help="Top-N keywords per slot")
    ap.add_argument("--model-size", default="tiny", choices=["tiny","base","small","medium","large"], help="Whisper model size (as defined in your nlp/stt.py)")
    args = ap.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    outdir = Path(args.outdir)
    ensure_dir(outdir)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    print(f"[1/7] Detecting scenes…")
    scene_list = detect_scenes(str(video_path), threshold=args.scene_threshold)
    scene_secs = scene_list_to_seconds(scene_list)
    scene_cuts = [end for (_, end) in scene_secs]
    print(f"  Scenes: {len(scene_secs)} | Cuts: {len(scene_cuts)}")

    print(f"[2/7] Extracting full audio…")
    full_wav = outdir / "full.wav"
    extract_full_audio(video_path, full_wav)

    print(f"[3/7] Detecting low-energy windows (silence)…")
    silences_ms = detect_silence(str(full_wav), min_silence_len=args.min_silence_ms, silence_thresh=args.silence_db)
    silences_sec = [(s/1000.0, e/1000.0) for s, e in silences_ms]
    print(f"  Silence windows: {len(silences_sec)}")

    print(f"[4/7] Proposing ad slots near scene cuts…")
    ad_slots = pick_ad_slots(scene_cuts, silences_sec, max_dist_to_cut=args.max_dist_to_cut, min_gap=args.min_gap)
    print(f"  Proposed ad slots: {len(ad_slots)} -> {ad_slots}")

    print(f"[5/7] Transcribing context around each ad slot (Whisper) and extracting keywords…")
    results = []
    captions_for_srt = []

    video_duration_sec = None
    # Get duration to clamp context windows
    try:
        # Use ffprobe to get duration
        proc = subprocess.run(
            ["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1", str(video_path)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        if proc.returncode == 0:
            video_duration_sec = float(proc.stdout.strip())
    except Exception:
        pass

    for i, ts in enumerate(ad_slots, start=1):
        ctx = args.context_window
        ctx_start = clamp(ts - ctx, 0.0, video_duration_sec if video_duration_sec else ts)
        ctx_end = clamp(ts + ctx, 0.0, video_duration_sec if video_duration_sec else ts + ctx)
        ctx_dur = max(0.1, ctx_end - ctx_start)

        seg_wav = outdir / f"context_slot_{i:02d}.wav"
        extract_audio_segment(video_path, ctx_start, ctx_dur, seg_wav)

        # NOTE: nlp/stt.py `transcribe` returns plain text. That's enough for MVP SRT (single cue per slot).
        text = transcribe(str(seg_wav))
        kws = extract_keywords(text, top_n=args.keywords)

        # Confidence heuristic (0..1): longer silence near exact cut -> higher
        # distance to nearest cut:
        nearest_cut_dist = min([abs(ts - c) for c in scene_cuts]) if scene_cuts else 5.0
        # silence length covering ts (if any)
        sil_len = 0.0
        for s, e in silences_sec:
            if s <= ts <= e:
                sil_len = e - s
                break
        # confidence = 60% * closeness_to_scene_cut + 40% * closeness_to_silent_window
        conf = clamp(1.0 - (nearest_cut_dist / args.max_dist_to_cut), 0.0, 1.0) * 0.6 + clamp(sil_len / 3.0, 0.0, 1.0) * 0.4

        results.append({
            "slot_index": i,
            "timestamp_sec": round(ts, 3),
            "context_window_sec": [round(ctx_start,3), round(ctx_end,3)],
            "confidence": round(conf, 3),
            "transcript": text,
            "keywords": kws
        })

        # For MVP SRT: one cue per slot covering the context window
        captions_for_srt.append((ctx_start, ctx_end, text))

    print(f"[6/7] Exporting JSON + SRT…")
    json_path = outdir / "results.json"
    srt_path = outdir / "captions.srt"
    json_payload = {
        "video": str(video_path),
        "scene_count": len(scene_secs),
        "ad_slots_count": len(ad_slots),
        "params": {
            "scene_threshold": args.scene_threshold,
            "silence_db": args.silence_db,
            "min_silence_ms": args.min_silence_ms,
            "max_dist_to_cut": args.max_dist_to_cut,
            "min_gap": args.min_gap,
            "context_window": args.context_window,
            "keywords_top_n": args.keywords
        },
        "ad_slots": results
    }
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    write_srt(captions_for_srt, srt_path)

    print(f"[7/7] Plotting timeline…")
    # plot_timeline expects: scene list (list of (start,end) in sec) and ad slot times
    ctx = args.context_window
    context_windows = [(max(0.0, ts - ctx), ts + ctx) for ts in ad_slots]
    plot_timeline(scene_secs, ad_slots, str(outdir / "timeline.png"), context_windows=context_windows)

    print("\n✅ Done.")
    print(f"  JSON   -> {json_path}")
    print(f"  SRT    -> {srt_path}")
    print(f"  Plot   -> {outdir / 'timeline.png'}")


if __name__ == "__main__":
    main()
