"""Video ingestion: probing and frame access (cv2-based, no ffmpeg dep)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


def probe_video(path: str | Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    meta = {
        "fps": cap.get(cv2.CAP_PROP_FPS) or 25.0,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    meta["duration_s"] = meta["n_frames"] / meta["fps"] if meta["fps"] else 0.0
    cap.release()
    return meta


def iter_frames(
    path: str | Path, t0: float, t1: float, fps: float
) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (local_index, t_s, frame_bgr) for t0 <= t < t1.

    Sequential decode (no seeking) so local indices are deterministic and
    identical across all modules that consume the same segment.
    """
    cap = cv2.VideoCapture(str(path))
    g = 0  # global frame index
    k = 0  # local (segment) index
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = g / fps
        if t >= t1:
            break
        if t >= t0:
            yield k, t, frame
            k += 1
        g += 1
    cap.release()


def dump_frames(path: str | Path, t0: float, t1: float, fps: float,
                out_dir: Path) -> list[str]:
    """Write segment frames as JPEGs (for algorithms needing random access)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, _, frame in iter_frames(path, t0, t1, fps):
        p = out_dir / f"f{k:05d}.jpg"
        cv2.imwrite(str(p), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        paths.append(str(p))
    return paths
