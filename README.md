# speedcv — Speed Climbing Video Intelligence

<img src="assets/solo_run.gif" alt="Demo" width="500">

Turns IFSC speed-climbing video into a structured, time-aligned event log:
who grabbed which hold when, split times, dynamic moves, and finish timing —
derived from broadcast footage against the standardized IFSC speed wall.

Think of it as a race-analysis engine for speed climbing: the wall is fixed
and known to the millimeter, so once the camera is calibrated to it, every
hand and foot can be located in real wall coordinates and every contact
reasoned about deterministically.

> **Status: work in progress — single-lane only.** This project currently
> handles **single-lane, single-athlete** clips filmed roughly face-on to the
> wall. It is under active development and not production-ready. See
> [Current status](#current-status) for exactly what works and what doesn't.

## How it works

A cached, content-addressed pipeline runs seven stages:

```
ingest -> calibrate -> pose -> contact -> events -> timeline -> render
```

- **calibrate** locates the fixed IFSC wall in each frame by detecting the
  holds, tracking them across frames, and assigning each a global identity
  against the known route geometry (a frontal similarity model, with a
  homography path for angled cameras).
- **pose** (MediaPipe) tracks the climber; hand points are extrapolated along
  the forearm to the actual grip, not the wrist.
- **contact** is a rule-based per-limb state machine
  (free -> candidate -> contact -> releasing) over real wall coordinates:
  proximity, motion cessation, and temporal persistence with hysteresis. No
  learned contact classifier; the reasoning layer is deterministic.
- **events / timeline** turn contacts into grabs, releases, slips, dynamic
  moves, start, and finish, then summarize (total time, 5 m / 10 m splits).
- **render** burns the analysis back onto the video for verification.

Everything downstream of calibration is measured against each hold's *own*
observed position per frame, so per-frame calibration error cancels rather
than propagating into the event log.

## Quick start

```bash
pip install -e ".[dev]"
pip install opencv-python-headless "mediapipe==0.10.18"
pytest -q                                  # 15 tests

python -m speedcv.cli analyze CLIP.mp4 --t1 6.8 --race-id run1 --render
```

See [TESTING.md](TESTING.md) for the full stage-by-stage walkthrough and the
evaluation harness.

## Run it on your own video

**Best results** come from a clip that matches what the system currently
supports: a **single lane, one athlete, camera roughly face-on to the wall**,
720p or better. (See [Current status](#current-status) for why angle and
resolution matter.)

**1. Install (once).**

```bash
git clone <your-repo-url> speedcv && cd speedcv
python -m venv .venv && source .venv/bin/activate     # optional but recommended
pip install -e ".[dev]"
pip install opencv-python-headless "mediapipe==0.10.18"
```

Requirements: Python 3.10–3.12 and `ffmpeg` on your PATH; no GPU needed.
The `mediapipe==0.10.18` pin matters — newer wheels dropped the bundled pose
model. It will downgrade numpy to 1.x; that's expected.

**2. Find the climb window.** Note the seconds where the climb starts and
ends in your file (a second of lead-in/out is fine). Say it starts at 2 s and
the athlete tops out around 9 s.

**3. Analyze.**

```bash
python -m speedcv.cli analyze myclip.mp4 --t0 2 --t1 9 --race-id myrun --render
```

- `--t0 / --t1` — climb window in seconds (omit to use the whole file).
- `--race-id` — any label; names this run's outputs.
- `--render` — also writes the overlay video (drop it for just the text log).

**4. Read the output.** The command prints a **Level 1** summary (total time,
5 m / 10 m splits, move count) and a **Level 2** event log (each grab,
release, slip, dynamic move, start, finish with timestamps). With `--render`,
the last line of the output is the path to the overlay video, e.g.:

```
overlay video: /home/you/.speedcv_cache/render/<hash>/overlay.mp4
```

**5. Watch the overlay to verify.** Open that printed path in any video
player:

```bash
# macOS
open "/home/you/.speedcv_cache/render/<hash>/overlay.mp4"
# Linux
xdg-open "/home/you/.speedcv_cache/render/<hash>/overlay.mp4"
# Windows
start "" "C:\Users\you\.speedcv_cache\render\<hash>\overlay.mp4"
```

Tip: to save it somewhere memorable instead of hunting the cache, copy the
printed path to a local file — e.g. `cp "<printed path>" ./myrun_overlay.mp4`.
The overlay draws the skeleton, hold labels, and live events back onto your
video; labels should sit *on* the holds and the event ticker should match what
the climber is doing. **This is the fastest way to confirm the result is
right.**

**6. Re-run cheaply.** Results are cached under `~/.speedcv_cache`
(`--cache-dir` to change). Running the same command again is near-instant; the
report header shows what was recomputed vs. cached. Tuning a contact threshold
(e.g. `--v-still 1.3`) re-runs only the affected stages, never calibration or
pose.

**If it doesn't work:** the system is designed to **refuse rather than guess**.
If calibration can't lock onto the wall (wrong lane count, too steep an angle,
holds too dark or too low-resolution), it stops with a diagnostic instead of
emitting a wrong event log. That's expected on out-of-scope footage — see the
status table below.

## Current status

Validated on a small corpus of real Olympic/World-Cup clips. The system is
**fit for single-lane, roughly face-on footage** and is a work in progress;
multi-lane and difficult camera angles are not yet supported.

| Clip | Camera | Result |
|---|---|---|
| **c01** — Mawem, Tokyo 2020 | single lane, face-on, 1080p | **Works well.** Full event log; finish 5.24 s (official 5.45; the ~0.2 s gap is reaction time — the official clock starts at the beep, vision at first motion). |
| **c03** — Miroslaw, Tokyo 2020 | single lane, face-on, 720p | **Works well.** Correct hold sequence and timing; finish within ~0.1 s of the official 6.84 s. Two top holds (H19/H20) and dark-colored holds are not yet captured — a detection-coverage limitation, not a geometry one. |
| **c02** | **two lanes** (athlete alone on the right lane), angled, 360p | **Partial.** Body tracking is good and the angled-camera (homography) path calibrates to the correct lane, but this is really a two-lane clip handled by a single-lane system: the second lane and finish region aren't modeled, so the run doesn't complete cleanly. Two-lane support is future work. |
| **c04** | single lane, face-on, 360p | **Not yet.** Per-frame hold detection is too sparse at this resolution/lighting to lock the wall's left/right orientation reliably, so calibration **refuses rather than emit a wrong result**. Needs stronger detection and an independent orientation tie-break (the finish pad). |

Design principle throughout: when the system can't calibrate reliably, it
**fails loudly instead of producing confident-but-wrong output**. A refusal
(c04) is a feature, not a crash.

### Known limitations / roadmap

- Single lane only; two-lane (split-screen and wide-shot) support is planned.
- Hold detection is color/brightness-based; very dark holds and low-resolution
  or unevenly lit footage degrade it.
- Top-of-wall holds can be missed when few holds are visible per frame.
- Pose is MediaPipe (CPU); a stronger pose model would lift the hardest cases.
- An evaluation harness (`speedcv eval`) scores changes against annotated
  ground truth and flags regressions — the guardrail for all of the above.

## License

This project is licensed under the Creative Commons
Attribution-NonCommercial 4.0 International (CC BY-NC 4.0) License.

You are free to use, copy, and modify this project for non-commercial
purposes. Commercial use requires my written permission.

See [LICENSE](LICENSE) for details.
