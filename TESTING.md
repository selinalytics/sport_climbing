# Testing & verifying speedcv

This covers how to run the pipeline, verify a result, tune it, and guard
against regressions. For a first run on your own clip, start with the
"Run it on your own video" section of the [README](README.md); this document
goes deeper.

## Setup (once, ~2 min)

Requirements: Python 3.10–3.12, `ffmpeg` on PATH, no GPU needed.

```bash
pip install -e ".[dev]"
pip install opencv-python-headless "mediapipe==0.10.18"
pytest -q          # expect: 15 passed — the reasoning chain is healthy
```

The MediaPipe pin matters: 0.10.18 bundles the legacy pose model; newer wheels
dropped it. Installing mediapipe downgrades numpy to 1.x — expected and fine.

## Running the pipeline

Everything runs through one command; the seven stages
(ingest → calibrate → pose → contact → events → timeline → render) execute in
dependency order and cache their outputs.

```bash
export VIDEO="/path/to/your_single_lane_clip.mp4"

# Text output only (Level 1 summary + Level 2 event log):
python -m speedcv.cli analyze "$VIDEO" --t0 0 --t1 6.8 --race-id run1

# Same run again — 100% cache hit, ~0 s (the report header shows this):
python -m speedcv.cli analyze "$VIDEO" --t0 0 --t1 6.8 --race-id run1

# Add the overlay verification video:
python -m speedcv.cli analyze "$VIDEO" --t0 0 --t1 6.8 --race-id run1 --render

# Tune a contact threshold — only contact→events→timeline re-run,
# never calibration or pose:
python -m speedcv.cli analyze "$VIDEO" --t0 0 --t1 6.8 --race-id run1 --v-still 1.3
```

Key options: `--t0/--t1` (climb window in seconds), `--race-id` (labels the
run), `--render` (overlay mp4), `--preset` (`real` default, or `synthetic`),
`--cache-dir` (default `~/.speedcv_cache`), and threshold overrides such as
`--v-still` and `--d-near-hand`.

## Verifying a result

Three checks, strongest first:

1. **Total time vs. the official clock.** The vision total is typically
   *shorter* than the broadcast time by ~0.2 s, because the official clock
   starts at the beep and vision starts at first motion (that gap is reaction
   time). Being 0.2 s under is correct; being 0.4+ s off, or > wall time,
   means something upstream is wrong.
2. **The overlay video (`--render`).** The run prints its path on the last
   line (`overlay video: .../overlay.mp4`); open it in any player
   (`open ...` on macOS, `xdg-open ...` on Linux, `start "" ...` on Windows),
   or `cp` it somewhere memorable first. Watch the hold labels and skeleton.
   Labels should sit *on* the holds and track them as the camera moves; the
   limb markers should follow hands and feet; the event ticker should match
   what the climber is doing. This is the fastest way to localize a fault
   (labels off holds → calibration; skeleton wrong → pose; good tracking but
   wrong events → thresholds).
3. **The event log's internal consistency.** Grabs precede releases per limb,
   splits are monotonic, nothing fires after the finish.

The overlay and the Level 2 log come from the *same* analysis, so if an event
looks wrong in the log, scrub to its timestamp in the video to see the
evidence the rules acted on.

## Health signals in the run log

- **calibration**: reports how many holds were identified and what fraction of
  frames were fitted. A healthy run identifies most holds and fits most frames;
  a weak one **refuses with a diagnostic** rather than emit a wrong result.
- **pose**: prints the torso trajectory (should rise smoothly from ~1 m to
  ~13–14 m). Flat or wildly jumpy means pose or calibration failed.

## Eval harness (regression gate)

```bash
python -m speedcv.cli eval --annotations annotations --video-dir /path/to/clips
python -m speedcv.cli eval ... --update-baseline    # snapshot current status
```

Scores the pipeline against annotated ground truth (`annotations/*.json`):
timed events, per-limb hold subsequences, and sanity bounds — every fact
sourced from frame-by-frame review, broadcast-clock reconciliation, or
official results, with provenance notes per item. Known misses are marked
`expected_fail`: they don't gate, but the harness flags when they start
passing. Any pass→fail vs. the stored baseline prints ⚠️ REGRESSION and exits
non-zero — run it after every change; cached stages make it seconds.

Annotations ship for the two validated clips; add your own by copying an
existing `annotations/<clip>.json` and filling in the facts you can verify
(official time, the hold sequence you see, start/finish moments).
