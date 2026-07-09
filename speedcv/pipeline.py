"""The real-video analysis pipeline as a cached DAG.

    ingest -> calibrate -> pose -> contact -> events -> timeline (-> render)

Every module declares exactly the config keys it reads, so:
  - tuning a contact threshold re-runs contact/events/timeline (seconds)
  - changing the segment window re-runs everything (the video content changed)
  - re-running with nothing changed is a 100% cache hit

Config keys:
  segment.t0, segment.t1      analysis window in seconds
  wall.model                  canonical wall model name
  pose.model_complexity       mediapipe complexity (0/1; 2 needs a download)
  contact.preset              "real" | "synthetic"
  contact.overrides           dict of ContactConfig field overrides
  events.finish_margin_m      finish-pad proximity margin
  race.id                     race identifier
  render.speed                slow-motion factor for the overlay video
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from speedcv.cache.store import Artifact, CacheStore, Module, Pipeline, hash_file
from speedcv.contact_detection.presets import REAL_FOOTAGE_CFG, SYNTHETIC_CFG
from speedcv.contact_detection.state_machine import (
    ContactResult, DynamicWindow, MissedHold, detect_contacts,
)
from speedcv.event_generation.events import apply_finish_rule, generate_events
from speedcv.schemas.models import ContactGraph, Event, EventTimeline, Limb
from speedcv.timeline.summary import build_timeline, render_l1, render_l2
from speedcv.wall_calibration.wall_model import load_wall_model

PIPELINE_VERSION = "0.2.5"


def resolve_contact_cfg(preset: str, overrides: dict | None):
    """Resolve preset + overrides into explicit values. The RESOLVED dict is
    what enters the fingerprint — fingerprinting the preset *name* let a
    preset edit slip past the cache unnoticed (corpus round 2 pitfall)."""
    base = REAL_FOOTAGE_CFG if preset == "real" else SYNTHETIC_CFG
    return base.model_copy(update=overrides or {})


def _contact_cfg(config: dict):
    resolved = config.get("contact.resolved")
    if resolved:
        from speedcv.contact_detection.state_machine import ContactConfig
        return ContactConfig(**resolved)
    return resolve_contact_cfg(config.get("contact.preset", "real"),
                               config.get("contact.overrides"))


# ---------------------------------------------------------------------------
# Module run functions
# ---------------------------------------------------------------------------


def _run_ingest(inputs, config, workdir: Path):
    from speedcv.ingestion.video import probe_video

    video = str(inputs["seed:video"].path)
    meta = probe_video(video)
    t0 = float(config.get("segment.t0", 0.0))
    t1 = config.get("segment.t1")
    meta["t0"] = t0
    meta["t1"] = float(t1) if t1 is not None else meta["duration_s"]
    out = workdir / "meta.json"
    out.write_text(json.dumps(meta, indent=1))
    return {"meta": out}


def _run_calibrate(inputs, config, workdir: Path):
    from speedcv.ingestion.video import dump_frames
    from speedcv.wall_calibration.global_frontal import calibrate_global

    meta = inputs["ingest:meta"].read_json()
    wall = load_wall_model(config.get("wall.model", "ifsc_official_v1"))
    # random-access frames for the two-pass algorithm (workdir scratch,
    # not a cached output)
    frame_paths = dump_frames(str(inputs["seed:video"].path),
                              meta["t0"], meta["t1"], meta["fps"],
                              workdir / "frames")
    calib = calibrate_global(frame_paths, wall)
    for line in calib["log"]:
        print(f"  [calibrate] {line}")
    out = workdir / "calib.json"
    out.write_text(json.dumps(calib))
    return {"calib": out}


def _run_pose(inputs, config, workdir: Path):
    from speedcv.pose.mediapipe_pose import extract_pose_track

    meta = inputs["ingest:meta"].read_json()
    calib = inputs["calibrate:calib"].read_json()
    race_id = config.get("race.id", "race")
    track = extract_pose_track(
        str(inputs["seed:video"].path), meta["t0"], meta["t1"], meta["fps"],
        calib["frames"], segment_id=f"{race_id}_seg0",
        athlete_id=f"{race_id}:A",
        model_complexity=int(config.get("pose.model_complexity", 1)),
    )
    out = workdir / "pose_track.parquet"
    track.to_parquet(out)
    torso = track[track.kp_name.isin(["l_hip", "r_hip"])].groupby("frame")["y_wall"].mean()
    print(f"  [pose] {len(track)} rows over {track.frame.nunique()} frames; "
          f"torso {torso.iloc[0]:.2f} m -> {torso.max():.2f} m")
    return {"pose_track": out}


def _run_contact(inputs, config, workdir: Path):
    from speedcv.contact_detection.hold_positions import HoldPositionProvider

    track = pd.read_parquet(inputs["pose:pose_track"].path)
    wall = load_wall_model(config.get("wall.model", "ifsc_official_v1"))
    cfg = _contact_cfg(config)
    athlete_id = str(track["athlete_id"].iloc[0])
    pos_of = HoldPositionProvider(inputs["calibrate:calib"].read_json())
    res = detect_contacts(track, wall, cfg, athlete_id, pos_of=pos_of)
    (workdir / "contacts.json").write_text(res.graph.model_dump_json(indent=1))
    (workdir / "aux.json").write_text(json.dumps({
        "missed": [{"limb": m.limb.value, "hold_id": m.hold_id, "t": m.t}
                    for m in res.missed_holds],
        "dynamic": [{"t_start": w.t_start, "t_end": w.t_end}
                     for w in res.dynamic_windows],
    }))
    return {"contacts": workdir / "contacts.json", "aux": workdir / "aux.json"}


def _run_events(inputs, config, workdir: Path):
    track = pd.read_parquet(inputs["pose:pose_track"].path)
    wall = load_wall_model(config.get("wall.model", "ifsc_official_v1"))
    graph = ContactGraph.model_validate_json(
        Path(inputs["contact:contacts"].path).read_text())
    aux = inputs["contact:aux"].read_json()
    res = ContactResult(
        graph=graph,
        missed_holds=[MissedHold(limb=Limb(m["limb"]), hold_id=m["hold_id"],
                                 t=m["t"]) for m in aux["missed"]],
        dynamic_windows=[DynamicWindow(**w) for w in aux["dynamic"]],
    )
    from speedcv.contact_detection.hold_positions import HoldPositionProvider

    pos_of = HoldPositionProvider(inputs["calibrate:calib"].read_json())
    events = generate_events(res, wall, track)
    events = apply_finish_rule(events, track, wall,
                               float(config.get("events.finish_margin_m", 0.15)),
                               pos_of=pos_of)
    out = workdir / "events.json"
    out.write_text(json.dumps([e.model_dump(mode="json") for e in events],
                              indent=1))
    return {"events": out}


def _run_timeline(inputs, config, workdir: Path):
    track = pd.read_parquet(inputs["pose:pose_track"].path)
    events = [Event.model_validate(e) for e in inputs["events:events"].read_json()]
    athlete_id = str(track["athlete_id"].iloc[0])
    tl = build_timeline(config.get("race.id", "race"),
                        {athlete_id: events}, {athlete_id: track})
    (workdir / "timeline.json").write_text(tl.model_dump_json(indent=1))
    (workdir / "l1.txt").write_text(render_l1(tl))
    (workdir / "l2.txt").write_text(render_l2(tl))
    return {"timeline": workdir / "timeline.json",
            "l1": workdir / "l1.txt", "l2": workdir / "l2.txt"}


def _run_render(inputs, config, workdir: Path):
    from speedcv.schemas.models import Contact
    from speedcv.visualization.overlay import render_overlay

    meta = inputs["ingest:meta"].read_json()
    calib = inputs["calibrate:calib"].read_json()
    track = pd.read_parquet(inputs["pose:pose_track"].path)
    graph = ContactGraph.model_validate_json(
        Path(inputs["contact:contacts"].path).read_text())
    events = [Event.model_validate(e) for e in inputs["events:events"].read_json()]
    tl = EventTimeline.model_validate_json(
        Path(inputs["timeline:timeline"].path).read_text())
    total = next(iter(tl.athletes.values())).summary.total_time_s
    out = render_overlay(
        str(inputs["seed:video"].path), meta["t0"], meta["t1"], meta["fps"],
        calib, track, graph.contacts, events, total,
        workdir / "overlay.mp4", speed=float(config.get("render.speed", 2.0)),
    )
    return {"overlay": out}


# ---------------------------------------------------------------------------
# Pipeline assembly
# ---------------------------------------------------------------------------


def build_analyze_pipeline(cache_dir: Path) -> Pipeline:
    pipe = Pipeline(CacheStore(cache_dir), Path(cache_dir) / "work")
    V = PIPELINE_VERSION
    pipe.add(Module("ingest", V, ["segment.t0", "segment.t1"], [], _run_ingest))
    pipe.add(Module("calibrate", V + "-glob20", ["wall.model"], ["ingest"], _run_calibrate))
    pipe.add(Module("pose", V + "-p3", ["pose.model_complexity", "race.id"],
                    ["ingest", "calibrate"], _run_pose))
    pipe.add(Module("contact", V + "-c2", ["contact.resolved", "wall.model"],
                    ["pose", "calibrate"], _run_contact))
    pipe.add(Module("events", V + "-e3", ["wall.model", "events.finish_margin_m"],
                    ["pose", "contact", "calibrate"], _run_events))
    pipe.add(Module("timeline", V, ["race.id"], ["pose", "events"], _run_timeline))
    pipe.add(Module("render", V + "-r4", ["render.speed"],
                    ["ingest", "calibrate", "pose", "contact", "events",
                     "timeline"], _run_render))
    return pipe


def make_seed(video_path: str | Path) -> dict[str, Artifact]:
    p = Path(video_path)
    return {"video": Artifact(path=p, content_hash=hash_file(p), name="video")}
