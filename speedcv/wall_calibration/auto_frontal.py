"""Automatic frontal wall calibration (frontal similarity camera model).

Model: broadcast tower cameras filming an IFSC lane stay square to the wall,
so a per-frame similarity without rotation suffices:
    u = s*x + tu ,  v = -s*y + tv        (params p = [s, tu, tv])

Pipeline:
  1. Red-blob hold detection per frame (HSV; athlete kit rejected by area
     caps + aspect ratio; broadcast overlay band ignored).
  2. Bootstrap by constellation search on seed frames: enumerate
     (blob pair -> hold pair) correspondences under scale bounds, score by
     inlier count, refine on inliers. Both mirror orientations are tried by
     the caller; the correct one wins by an order of magnitude.
  3. Propagate outward from the anchor frame with a constant-velocity
     prediction on p (absorbs camera pans up to ~60 px/frame), wide-tolerance
     match, refit, tight-tolerance quality stats.

Angled cameras violate the frontal assumption — the v0.3 upgrade path is a
full RANSAC homography behind the same interface.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

OVERLAY_V_FRAC = 0.78             # ignore blobs below this image fraction
REF_WIDTH = 1080.0                # constants below were tuned at this width


@dataclass
class CalibParams:
    """All pixel-space constants, scaled from the 1080p-tuned reference so
    the algorithm is resolution-invariant (corpus finding: absolute pixel
    gates silently rejected everything at 360p/720p)."""

    r: float                      # width / REF_WIDTH
    min_area: float
    max_area: float
    s_min: float
    s_max: float
    tol_px: float
    vsep_px: float                # min vertical blob separation for scale
    sat_floor: int = 90           # HSV gates; loosened per-clip by the
    val_floor: int = 70           # color autotune when detection starves
    hue_span: int = 10
    dark_channel: bool = False    # dark-blob holds; adaptive (starved clips
                                  # only — always-on regressed c01: athlete
                                  # kit + shadows spawn confuser tracks)

    @classmethod
    def for_frame_width(cls, width: int) -> "CalibParams":
        r = width / REF_WIDTH
        return cls(
            r=r,
            min_area=300 * r * r,
            max_area=12000 * r * r,
            s_min=200 * r,
            s_max=800 * r,
            tol_px=max(8.0, 30 * r),
            vsep_px=max(14.0, 40 * r),
        )


def detect_red_holds(img_bgr: np.ndarray, prm: CalibParams) -> np.ndarray:
    h_img = img_bgr.shape[0]
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sf, vf, hs = prm.sat_floor, prm.val_floor, prm.hue_span
    m = cv2.inRange(hsv, (0, sf, vf), (hs, 255, 255)) | \
        cv2.inRange(hsv, (180 - hs, sf, vf), (180, 255, 255))
    # resolution-aware morphology: a 5x5 opening ERASES 8-15 px holds
    # (corpus c02: whole wall in a 360p frame -> median 2 blobs at any
    # color tier). 720p+ keeps the original kernels exactly.
    ko, kc = (5, 9) if prm.r > 0.5 else (3, 5)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))

    # DARK-HOLD channel (corpus c03/c04): routes mix dark/black holds, and
    # chalk kills red saturation — but every hold is also a DARK compact
    # blob on a light wall. Threshold relative to the frame's own wall
    # brightness (lighting varies within clips). Athlete-kit dark blobs
    # are rejected downstream by track stationarity + area gates.
    masks = [m]
    if prm.dark_channel:
        v_wall = float(np.median(hsv[..., 2]))
        dk = ((hsv[..., 2] < 0.55 * v_wall).astype(np.uint8)) * 255
        dk = cv2.morphologyEx(dk, cv2.MORPH_OPEN, np.ones((ko, ko), np.uint8))
        dk = cv2.morphologyEx(dk, cv2.MORPH_CLOSE, np.ones((kc, kc), np.uint8))
        masks.append(dk)

    out = []
    for mask in masks:
        n, _, stats, cents = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            a = stats[i, cv2.CC_STAT_AREA]
            w, h = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]
            if prm.min_area <= a <= prm.max_area and cents[i][1] < OVERLAY_V_FRAC * h_img \
               and max(w, h) / max(1, min(w, h)) < 3.0:
                out.append([cents[i][0], cents[i][1]])
    if not out:
        return np.zeros((0, 2))
    # merge near-duplicates (a dark-red hold fires both channels)
    pts = np.array(out)
    keep = []
    for p in pts:
        if not keep or min(np.hypot(p[0]-q[0], p[1]-q[1]) for q in keep) > 6 * prm.r + 3:
            keep.append(p)
    return np.array(keep)


def project(p: np.ndarray, wall_pts: np.ndarray) -> np.ndarray:
    s, tu, tv = p
    out = np.empty_like(wall_pts)
    out[:, 0] = s * wall_pts[:, 0] + tu
    out[:, 1] = -s * wall_pts[:, 1] + tv
    return out


def fit(wall_pts: np.ndarray, img_pts: np.ndarray) -> np.ndarray:
    n = len(wall_pts)
    A = np.zeros((2 * n, 3))
    b = np.empty(2 * n)
    A[0::2, 0] = wall_pts[:, 0]; A[0::2, 1] = 1.0
    A[1::2, 0] = -wall_pts[:, 1]; A[1::2, 2] = 1.0
    b[0::2] = img_pts[:, 0]; b[1::2] = img_pts[:, 1]
    p, *_ = np.linalg.lstsq(A, b, rcond=None)
    return p


def match_inliers(p, holds_xy, blobs, tol_px):
    proj = project(p, holds_xy)
    pairs = []
    if len(blobs) == 0:
        return pairs
    d = np.linalg.norm(proj[:, None, :] - blobs[None, :, :], axis=2)
    used_b: set[int] = set()
    for hi in np.argsort(d.min(axis=1)):
        bi = int(np.argmin(d[hi]))
        if d[hi, bi] < tol_px and bi not in used_b:
            pairs.append((int(hi), bi, float(d[hi, bi])))
            used_b.add(bi)
    return pairs


def bootstrap(blobs: np.ndarray, holds_xy: np.ndarray,
              prm: CalibParams) -> tuple[np.ndarray | None, int]:
    tol_px = prm.tol_px
    best_p, best_n = None, 0
    nb = len(blobs)
    for i in range(nb):
        for j in range(nb):
            if i == j:
                continue
            db = blobs[j] - blobs[i]
            if abs(db[1]) < prm.vsep_px:  # need vertical separation for scale
                continue
            for a in range(len(holds_xy)):
                for b in range(len(holds_xy)):
                    if a == b:
                        continue
                    dw = holds_xy[b] - holds_xy[a]
                    if abs(dw[1]) < 0.2:
                        continue
                    s = -db[1] / dw[1]
                    if not (prm.s_min <= s <= prm.s_max):
                        continue
                    if abs(s * dw[0] - db[0]) > tol_px * 1.5:
                        continue
                    p = np.array([s,
                                  blobs[i][0] - s * holds_xy[a][0],
                                  blobs[i][1] + s * holds_xy[a][1]])
                    n = len(match_inliers(p, holds_xy, blobs, tol_px))
                    if n > best_n:
                        best_n, best_p = n, p
    if best_p is not None and best_n >= 4:
        pairs = match_inliers(best_p, holds_xy, blobs, tol_px)
        hi = np.array([q[0] for q in pairs]); bi = np.array([q[1] for q in pairs])
        best_p = fit(holds_xy[hi], blobs[bi])
    return best_p, best_n


@dataclass
class FrameCalib:
    frame: int
    p: np.ndarray
    n_inliers: int
    mean_err_px: float
    propagated: bool


MIN_ANCHOR_INLIERS = 5   # below this, an anchor is noise, not a solution


def calibrate_sequence(frame_paths, holds_xy, prm: CalibParams, min_matches=3):
    """Calibrate every frame; returns (calibs dict, anchor idx, anchor inliers)."""
    blobs_per_frame: dict[int, np.ndarray] = {}
    tol_px = prm.tol_px

    def blobs_of(k):
        if k not in blobs_per_frame:
            blobs_per_frame[k] = detect_red_holds(cv2.imread(frame_paths[k]), prm)
        return blobs_per_frame[k]

    n = len(frame_paths)
    seeds = sorted({int(n * f) for f in (0.45, 0.30, 0.60, 0.0, 0.15, 0.75)} - {n})
    p0, k0, n0 = None, None, 0
    for k in seeds:
        p, ni = bootstrap(blobs_of(k), holds_xy, prm)
        if ni >= 6:
            p0, k0, n0 = p, k, ni
            break
        if ni > n0:
            p0, k0, n0 = p, k, ni
    if p0 is None or n0 < MIN_ANCHOR_INLIERS:
        raise RuntimeError(
            f"bootstrap failed: best anchor has {n0} inliers "
            f"(< {MIN_ANCHOR_INLIERS}); refusing to propagate noise")

    calibs: dict[int, FrameCalib] = {}
    tol_track = max(tol_px * 2.5, 75.0 * prm.r)

    def step(k, p_prev, p_prev2):
        blobs = blobs_of(k)
        if p_prev2 is None:
            p_pred = p_prev
        else:
            # constant-velocity prediction (cal2 semantics — best corpus
            # performance), with one protective clamp: predicted scale can
            # never leave bounds, so a single bad fit cannot spiral the
            # predictor to negative scale (c03 k~196 failure). Damping or
            # holding s broke zoom tracking on the same clip; don't.
            p_pred = p_prev + (p_prev - p_prev2)
            p_pred[0] = float(np.clip(p_pred[0], prm.s_min, prm.s_max))
        pairs = match_inliers(p_pred, holds_xy, blobs, tol_track)
        if len(pairs) >= min_matches:
            hi = np.array([q[0] for q in pairs]); bi = np.array([q[1] for q in pairs])
            p = fit(holds_xy[hi], blobs[bi])
            # degenerate/jump guard: scale must stay in bounds AND the fit
            # must not leap away from the motion prediction — near-collinear
            # matches produce in-bounds-but-wrong solutions (corpus c03 blew
            # up at k~196 exactly this way, poisoning the predictor)
            if (not (prm.s_min <= p[0] <= prm.s_max)
                    or abs(p[0] - p_pred[0]) > 0.35 * abs(p_pred[0])
                    or float(np.max(np.abs(p[1:] - p_pred[1:]))) > 12 * tol_track):
                p, prop = p_pred, True
            else:
                prop = False
            pairs2 = match_inliers(p, holds_xy, blobs, tol_px)
            err = float(np.mean([q[2] for q in pairs2])) if pairs2 else -1.0
            calibs[k] = FrameCalib(k, p, len(pairs2), err, prop)
        elif len(pairs) >= 2:
            # sparse view (top of wall, occlusion): scale is temporally
            # stable, so hold s fixed and refit translation only — 2 real
            # matches beat blind propagation (corpus finding c03: the last
            # ~25 frames before the finish pad have only 2-3 holds in view)
            hi = np.array([q[0] for q in pairs]); bi = np.array([q[1] for q in pairs])
            s_prev = p_pred[0]
            tu = float(np.mean(blobs[bi][:, 0] - s_prev * holds_xy[hi][:, 0]))
            tv = float(np.mean(blobs[bi][:, 1] + s_prev * holds_xy[hi][:, 1]))
            p = np.array([s_prev, tu, tv])
            pairs2 = match_inliers(p, holds_xy, blobs, tol_px)
            if len(pairs2) >= 2:   # must re-verify at tight tolerance
                err = float(np.mean([q[2] for q in pairs2]))
                calibs[k] = FrameCalib(k, p, len(pairs2), err, False)
            else:                  # unverified 2-match: treat as propagation
                calibs[k] = FrameCalib(k, p_pred, len(pairs), -1.0, True)
        else:
            calibs[k] = FrameCalib(k, p_pred, len(pairs), -1.0, True)
        return calibs[k].p

    REBOOT_AFTER = 10   # consecutive propagated frames before re-anchoring
    MAX_COAST = 12      # beyond this without a fit/reboot, transforms are dead
    reboots: list[int] = []
    dead: set[int] = set()

    def propagate(indices, p_start):
        p, p2, consec = p_start, None, 0
        for k in indices:
            # prolonged propagation => tracking is lost; the bootstrap needs
            # no prior, so periodically attempt a fresh global re-anchor
            # (corpus finding c03: camera pans broke tracking at frame 115
            # and the old code coasted blind for the remaining 256 frames)
            if consec >= REBOOT_AFTER and consec % REBOOT_AFTER == 0:
                pb, nb = bootstrap(blobs_of(k), holds_xy, prm)
                if pb is not None and nb >= MIN_ANCHOR_INLIERS:
                    pairs2 = match_inliers(pb, holds_xy, blobs_of(k), tol_px)
                    err = float(np.mean([q[2] for q in pairs2])) if pairs2 else -1.0
                    calibs[k] = FrameCalib(k, pb, len(pairs2), err, False)
                    reboots.append(k)
                    p, p2, consec = pb, None, 0
                    continue
            p_new = step(k, p, p2)
            consec = consec + 1 if calibs[k].propagated else 0
            if consec > MAX_COAST:
                dead.add(k)   # blind coasting: do not emit this transform
            p, p2 = p_new, p

    propagate(range(k0, n), p0)
    propagate(range(k0 - 1, -1, -1), calibs[k0].p)
    for k in dead:
        del calibs[k]
    return calibs, k0, n0, reboots


MIN_FITTED_FRAC = 0.15   # below this, the sequence solution is garbage


def calibrate_both_orientations(frame_paths, wall) -> dict:
    """Try normal + mirrored lane; return the winning calibration as a dict
    (JSON-serializable, same format the scripts produced)."""
    first = cv2.imread(frame_paths[0])
    prm = CalibParams.for_frame_width(first.shape[1])
    holds = [h for h in wall.holds if h.kind in ("hand", "foot")]
    ids = [h.hold_id for h in holds]
    xy = np.array([[h.x, h.y] for h in holds])
    xy_mirror = xy.copy(); xy_mirror[:, 0] = 3.0 - xy_mirror[:, 0]

    results, log = {}, []
    for name, pts in [("normal", xy), ("mirror", xy_mirror)]:
        try:
            calibs, k0, n0, reboots = calibrate_sequence(frame_paths, pts, prm)
            good = [c for c in calibs.values() if not c.propagated]
            score = (n0, len(good), float(np.mean([c.n_inliers for c in good])))
            results[name] = (calibs, k0, score)
            log.append(f"{name}: anchor {k0} inliers={n0}, "
                       f"fitted {len(good)}/{len(calibs)}, "
                       f"mean inliers {score[2]:.1f}, "
                       f"reboots={len(reboots)} at {reboots[:6]}")
        except RuntimeError as e:
            log.append(f"{name}: {e}")
    if not results:
        raise RuntimeError("calibration failed in both orientations")

    best = max(results, key=lambda nm: results[nm][2])
    calibs, k0, score = results[best]
    fitted_frac = score[1] / max(1, len(calibs))
    if fitted_frac < MIN_FITTED_FRAC:
        raise RuntimeError(
            f"calibration unhealthy: only {score[1]}/{len(calibs)} frames "
            f"directly fitted ({fitted_frac:.0%} < {MIN_FITTED_FRAC:.0%}); "
            f"refusing to emit garbage. log: {log}")
    return {
        "health": {"fitted_frac": round(fitted_frac, 3),
                    "anchor_inliers": results[best][2][0]},
        "orientation": best,
        "anchor": k0,
        "hold_ids": ids,
        "log": log,
        "frames": {str(k): {"p": c.p.tolist(), "n": c.n_inliers,
                             "err": c.mean_err_px, "prop": c.propagated}
                   for k, c in sorted(calibs.items())},
    }
