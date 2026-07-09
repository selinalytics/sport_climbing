"""Overlay renderer: burn the analysis into an mp4 (no re-inference).

Consumes cached artifacts only: calibration, pose track, contacts, events.
The video and the event log come from the same analysis, so they can never
disagree — this is the debugging view.
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import pandas as pd

from speedcv.ingestion.video import iter_frames
from speedcv.schemas.models import Contact, Event, EventType, Limb, WallModel

LIMB_COLOR = {  # BGR
    Limb.LEFT_HAND: (0, 255, 255),    # yellow
    Limb.RIGHT_HAND: (0, 165, 255),   # orange
    Limb.LEFT_FOOT: (255, 255, 0),    # cyan
    Limb.RIGHT_FOOT: (255, 0, 255),   # magenta
}
LIMB_SHORT = {Limb.LEFT_HAND: "LH", Limb.RIGHT_HAND: "RH",
              Limb.LEFT_FOOT: "LF", Limb.RIGHT_FOOT: "RF"}
LIMB_KP = {Limb.LEFT_HAND: "l_hand", Limb.RIGHT_HAND: "r_hand",
           Limb.LEFT_FOOT: "l_foot", Limb.RIGHT_FOOT: "r_foot"}
SKELETON = [("l_shoulder", "r_shoulder"), ("l_hip", "r_hip"),
            ("l_shoulder", "l_hip"), ("r_shoulder", "r_hip"),
            ("l_shoulder", "l_wrist"), ("r_shoulder", "r_wrist"),
            ("l_hip", "l_foot"), ("r_hip", "r_foot"),
            ("nose", "l_shoulder"), ("nose", "r_shoulder")]


def _short_event(e: Event) -> str:
    name = e.event.value
    for limb, s in LIMB_SHORT.items():
        name = name.replace(limb.value + "_", s + " ")
    name = name.replace("_", " ")
    return f"{e.t:5.2f}s  {name}" + (f" {e.hold}" if e.hold else "")


def render_overlay(
    video_path: str,
    t0: float,
    t1: float,
    fps: float,
    calib: dict,
    track: pd.DataFrame,
    contacts: list[Contact],
    events: list[Event],
    total_time_s: float | None,
    out_path: Path,
    speed: float = 2.0,
) -> Path:
    from speedcv.wall_calibration.wall_model import load_wall_model

    wall: WallModel = load_wall_model()
    mirror = calib["orientation"] == "mirror"
    t_start = next((e.t for e in events if e.event == EventType.START), None)
    t_finish = next((e.t for e in events if e.event == EventType.FINISH_TOUCH), None)

    from speedcv.contact_detection.hold_positions import HoldPositionProvider

    hp = HoldPositionProvider(calib)
    kp_pos = {(int(r.frame), r.kp_name): (r.x_img, r.y_img, r.conf)
              for r in track.itertuples()}
    used_holds_by_t = sorted((c.t_start, c.hold_id) for c in contacts)
    hold_map = wall.hold_map()

    vw = None
    repeat = max(1, int(round(speed)))
    tmp_out = out_path.with_suffix(".raw.mp4")

    for k, t, img in iter_frames(video_path, t0, t1, fps):
        if vw is None:
            h0, w0 = img.shape[:2]
            vw = cv2.VideoWriter(str(tmp_out), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps, (w0, h0))
        entry = calib["frames"].get(str(k))
        if entry is not None:
            s, tu, tv = entry["p"]
            active = {c.hold_id for c in contacts if c.t_start <= t <= c.t_end}
            used = {hid for (tc, hid) in used_holds_by_t if tc <= t}

            for hold in wall.holds:
                if hold.kind == "start_pad":
                    continue
                obs = hp._img_pos(hold.hold_id, k)
                if obs is not None:      # draw at the OBSERVED position
                    u, v = int(obs[0]), int(obs[1])
                else:
                    from speedcv.wall_calibration.transforms import wall_to_img
                    x = 3.0 - hold.x if mirror else hold.x
                    uu, vv = wall_to_img(entry, [[x, hold.y]])[0]
                    u, v = int(uu), int(vv)
                if not (-50 <= u < w0 + 50 and -50 <= v < h0 + 50):
                    continue
                if hold.kind == "finish_pad":
                    color, th = (0, 255, 255), 2
                elif hold.hold_id in active:
                    color, th = (0, 255, 0), 4
                elif hold.hold_id in used:
                    color, th = (0, 140, 0), 2
                else:
                    color, th = (150, 150, 150), 1
                r = max(5, int(s * hold.radius_m))
                cv2.circle(img, (u, v), r, color, th)
                cv2.putText(img, hold.hold_id, (u + r + 2, v + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            for c in contacts:
                if not (c.t_start <= t <= c.t_end):
                    continue
                kp = kp_pos.get((k, LIMB_KP[c.limb]))
                hold = hold_map.get(c.hold_id)
                if kp is None or hold is None:
                    continue
                obs = hp._img_pos(c.hold_id, k)
                if obs is not None:
                    hu, hv = int(obs[0]), int(obs[1])
                else:
                    from speedcv.wall_calibration.transforms import wall_to_img
                    x = 3.0 - hold.x if mirror else hold.x
                    huu, hvv = wall_to_img(entry, [[x, hold.y]])[0]
                    hu, hv = int(huu), int(hvv)
                cv2.line(img, (int(kp[0]), int(kp[1])), (hu, hv),
                         LIMB_COLOR[c.limb], 3)

        for a, b in SKELETON:
            pa, pb = kp_pos.get((k, a)), kp_pos.get((k, b))
            if pa and pb and pa[2] > 0.25 and pb[2] > 0.25:
                cv2.line(img, (int(pa[0]), int(pa[1])),
                         (int(pb[0]), int(pb[1])), (255, 255, 255), 2)
        for limb, kp_name in LIMB_KP.items():
            p = kp_pos.get((k, kp_name))
            if p and p[2] > 0.25:
                cv2.circle(img, (int(p[0]), int(p[1])), 9, LIMB_COLOR[limb], -1)
                cv2.circle(img, (int(p[0]), int(p[1])), 9, (0, 0, 0), 1)

        if t_start is not None and t >= t_start:
            if t_finish is not None and t >= t_finish and total_time_s:
                clock, cc = f"FINISH {total_time_s:.2f}s", (0, 255, 0)
            else:
                clock, cc = f"{t - t_start:5.2f}s", (255, 255, 255)
        else:
            clock, cc = "0.00s", (160, 160, 160)
        cv2.rectangle(img, (10, 60), (330, 130), (0, 0, 0), -1)
        cv2.putText(img, clock, (24, 112), cv2.FONT_HERSHEY_SIMPLEX, 1.6, cc, 3)

        for i, (limb, col) in enumerate(LIMB_COLOR.items()):
            y = 90 + i * 34
            cv2.circle(img, (w0 - 130, y), 9, col, -1)
            cv2.putText(img, LIMB_SHORT[limb], (w0 - 112, y + 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        past = [e for e in events if e.t <= t][-5:]
        y0 = img.shape[0] - 40
        for i, e in enumerate(reversed(past)):
            fresh = (t - e.t) < 0.35
            col = (0, 255, 0) if fresh else (230, 230, 230)
            scale = 0.9 if fresh else 0.7
            # single time base on screen: race time, matching the clock
            # (corpus feedback: clip-time ticker next to a race-time clock
            # read as a contradiction)
            t_disp = e.t - t_start if t_start is not None else e.t
            txt = _short_event(e).replace(f"{e.t:5.2f}s", f"{t_disp:5.2f}s", 1)
            cv2.putText(img, txt, (20, y0 - i * 34),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5)
            cv2.putText(img, txt, (20, y0 - i * 34),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2)

        for _ in range(repeat):
            vw.write(img)

    if vw is None:
        raise RuntimeError("no frames rendered")
    vw.release()

    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i",
                        str(tmp_out), "-c:v", "libx264", "-pix_fmt",
                        "yuv420p", "-crf", "23", str(out_path)], check=True)
        tmp_out.unlink()
    else:
        tmp_out.rename(out_path)
    return out_path
