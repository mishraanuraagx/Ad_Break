# Ad-Break & Metadata Tool

## Abstract

This project finds **ad-break candidates** in a video by combining **scene cuts** (visual change points) with **quiet audio windows**, then uses **speech-to-text** (Whisper) on a short **context window** around each candidate to extract **keywords/metadata** for ad targeting and safety checks. It runs fully **offline** on your laptop—no cloud required.

![Timeline](outputs/timeline.png)

> The timeline plot shows scene spans (horizontal bars), proposed ad slots (vertical dashed lines), and (optionally) shaded context windows transcribed by STT.

---

## Why this is useful

* **Visual smoothness:** Ad breaks feel natural at scene boundaries.
* **Audio awareness:** Quiet moments prevent cutting mid-sentence.
* **Semantic context:** STT → text → keywords provides meaning, enabling targeting/safety logic.

---

## Requirements & Environment Setup

### Python

Use **Python 3.9 or 3.10** (recommended).

### Create a Conda environment

```bash
conda create -n adbreak python=3.10 -y
conda activate adbreak
```

### Install system ffmpeg (binary)

```bash
conda install -c conda-forge ffmpeg -y
```

### Install Python dependencies

```bash
python -m pip install scenedetect[opencv] pydub openai-whisper torch torchvision torchaudio \
                       transformers keybert matplotlib ffmpeg-python
```

### `requirements.txt`

If you prefer a curated file:

```txt
scenedetect
pydub
openai-whisper
torch
torchvision
torchaudio
transformers
keybert
matplotlib
ffmpeg-python
```

Install with:

```bash
pip install -r requirements.txt
```

---

## Project Structure

```
Ad_Break/
  main.py
  detectors/
    scenes.py        # SceneDetect wrapper
    silence.py       # Audio energy/silence detection
  nlp/
    stt.py           # Whisper-based STT
    keywords.py      # KeyBERT/TF-IDF keywords
  viz/
    timeline.py      # Timeline plot
  data/
    clip.mp4         # (your test clip)
  outputs/
    ...              # results.json, captions.srt, timeline.png, context_slot_*.wav
```

---

## Using Your Own Video

Any MP4/MKV will work. Put a test clip at `data/clip.mp4` (default path).

For development, it’s best to trim a **short** segment (1–5 minutes) for fast iterations.

### Example (we used *Night of the Living Dead* for testing)

```bash
# 5-minute clip starting at 10:00
ffmpeg -i Night_of_the_Living_Dead_(1968).mp4 -ss 00:10:00 -t 00:05:00 -c copy data/clip.mp4
```

> **Note:** Black-and-white films with frequent fade-to-black can change scene-cut behavior:
>
> * **Easier:** strong fades often create clear boundaries; the content detector sees a big frame diff.
> * **Harder:** long stretches of near-black can look similar frame-to-frame; you may need to tune `--scene-threshold` (raise it to avoid over-segmenting).

---

## Run

Defaults: input `data/clip.mp4`, outputs in `outputs/`.

```bash
mkdir -p data outputs
# put your clip at data/clip.mp4
python main.py
```

Prints a summary and writes:

* `outputs/results.json` – timestamps, confidence, transcript (per slot context), keywords
* `outputs/captions.srt` – one coarse subtitle cue per slot context
* `outputs/timeline.png` – scenes + ad slots (+ optional context shading)
* `outputs/context_slot_XX.wav` – the audio snippet used for STT around each slot

---

## Pipeline (What Happens)

1. **Ingest & (optional) trim**
   Work on a small clip for speed.

2. **Scene Detection (visual cuts)**
   Uses SceneDetect’s content detector to find **scene boundaries**.

3. **Silence / Low-Energy Windows**
   Scans the audio track to find **quiet windows** (low dBFS).

4. **Ad Slot Proposal (timestamps)**
   “Snap” quiet centers to the nearest scene cut (within `--max-dist-to-cut`) and enforce spacing (`--min-gap`) → a set of **timestamps** that are visually and audibly clean.

5. **Context Windows around each slot**
   For each timestamp, define a small interval ±`--context-window` seconds to inspect what’s being said.

6. **Speech-to-Text (STT) with Whisper**
   Transcribe each context audio; keep the text for metadata.

7. **Keyword Extraction**
   Pull top-N keywords from the transcript — a proxy for **topic** near the ad slot.

8. **Export Artifacts**
   JSON (machine-readable), SRT (human-readable), timeline plot (visual).

---

## Terminology

* **Cut / Scene cut:** A sharp visual transition between shots. Detected by frame content change.
* **Silence cut (quiet window):** A short time span where audio energy is low. We prefer ad breaks here.
* **Ad slot:** A **point in time** where an ad could begin (we still analyze a short context around it).
* **Context window:** The ±N seconds around a slot used for STT/metadata.
* **Keywords:** Top terms extracted from the transcript to describe the nearby content (useful for ad conditioning, safety filters, and search).

---

## Key Arguments (Tuning Guide)

* `--context-window` (default: `10.0`)
  How many seconds before/after each slot are transcribed.
  **Larger** → richer metadata but slower. **Smaller** → faster but less context.

* `--max-dist-to-cut` (default: `2.0`)
  Max seconds to “snap” a quiet center to a scene cut.
  **Smaller** → slots must be very close to the cut; **larger** → more tolerant.

* `--min-gap` (default: `120.0`)
  Minimum spacing (seconds) between slots. Prevents placing ads too close together.

* `--scene-threshold` (default: `30.0`)
  Sensitivity of scene detection (content detector).
  **Higher** → fewer, bigger scenes (stricter). **Lower** → more cuts (may over-segment).

* `--silence-db` (default: `-40`) and `--min-silence-ms` (default: `1000`)
  How quiet and how long a region must be to count as “silence.”

---

## Confidence Score (Heuristic)

For each slot we compute a `confidence ∈ [0,1]` from:

* **Closeness to a cut** (60% weight): nearer to cut → smoother visual transition.
* **Silence duration** (40% weight): longer quiet → less jarring audio transition.

This is a simple, explainable MVP; you can later learn weights from labeled data or add features like VAD, LUFS, and STT metrics.

---

## Example Console Summary (what you’ll see)

```
[1/7] Detecting scenes…  Scenes: 42 | Cuts: 41
[2/7] Extracting full audio…
[3/7] Detecting low-energy windows…  Silence windows: 57
[4/7] Proposing ad slots…  Proposed ad slots: 3 -> [67.9, 192.3, 327.4]
[5/7] Transcribing context & extracting keywords…
[6/7] Exporting JSON + SRT…
[7/7] Plotting timeline…
Done. See outputs/results.json, captions.srt, timeline.png
```

---

## Tips & Notes

* If Whisper feels slow, use the `tiny` model (default) or shorten `--context-window`.
* For GPU acceleration (optional), install a CUDA build of PyTorch matching your system.
* If your film uses many fades to/from black, increase `--scene-threshold` to avoid over-segmentation.
* You can swap KeyBERT for TF-IDF to reduce dependencies.

---

## Future Extensions (nice-to-have)

* **Brand safety flags:** detect sensitive terms/entities in transcript.
* **VAD (voice activity detection):** penalize slots that cut through speech.
* **Learned scoring:** replace the heuristic with a small classifier/regressor.
* **Granular SRT:** use Whisper segment timestamps to write per-phrase subtitles in context windows.
* **Tiny API:** expose `POST /analyze` with FastAPI for a local service.

---

## License

This repo analyzes videos you provide. Ensure you have the right to download/use any media.

---
