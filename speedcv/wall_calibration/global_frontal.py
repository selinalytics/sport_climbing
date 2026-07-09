"""Global wall calibration (v0.3): identity assigned once, not per frame.

The v0.2 per-frame tracker failed structurally on the self-similar route
(corpus c03: hold identities slipped one 125 mm grid pitch and every
downstream label was wrong). This module inverts the architecture:

  Stage 1 — BLOB TRACKING (image space, no wall knowledge):
      detect red blobs per frame; estimate frame-to-frame camera motion
      (similarity without rotation) from median blob displacement — holds
      are stationary on the wall, so they move coherently in the image
      while athlete-worn red moves differently and is rejected by the
      median. Integrate motion into per-frame mosaic poses and link blobs
      into TRACKS: one track = one physical hold across its visibility.

  Stage 2 — GLOBAL REGISTRATION (once per clip):
      the track constellation in mosaic space contains most of the route.
      Match it against the canonical wall model ONCE (both orientations).
      A 15-30 point constellation cannot lock off-by-one — the full
      zig-zag is unique. Each track receives a hold identity, permanently.

  Stage 3 — PER-FRAME TRANSFORMS:
      every frame gets a transform by composing mosaic->wall with its
      mosaic pose; frames with >=2 identified blob observations are
      refined by direct fit (identity is known, so 2 points are safe).
      Light temporal median smoothing kills jitter.

Output format is identical to auto_frontal.calibrate_both_orientations,
so the pipeline swaps implementations with a version bump.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from speedcv.wall_calibration.auto_frontal import (
    CalibParams, bootstrap, detect_red_holds, fit, match_inliers,
)

# ---------------------------------------------------------------------------
# Stage 1: blob tracking + mosaic
# ---------------------------------------------------------------------------


@dataclass
class Track:
    track_id: int
    mosaic_sum: np.ndarray          # running sum of mosaic positions
    n_obs: int = 0
    obs: dict = field(default_factory=dict)   # frame -> image xy
    last_img: np.ndarray | None = None
    last_frame: int = -1
    hold_id: str | None = None      # assigned in stage 2

    @property
    def mosaic_xy(self) -> np.ndarray:
        return self.mosaic_sum / max(1, self.n_obs)


def _frame_motion(prev: np.ndarray, cur: np.ndarray, prior_t: np.ndarray,
                  radius: float) -> tuple[float, np.ndarray, int]:
    """Robust similarity (scale, translation) prev->cur from blob matches.
    Median-based: athlete blobs move differently from the wall and lose."""
    if len(prev) == 0 or len(cur) == 0:
        return 1.0, prior_t, 0
    # match by nearest after prior translation
    pred = prev + prior_t
    d = np.linalg.norm(pred[:, None, :] - cur[None, :, :], axis=2)
    pairs = []
    used = set()
    for i in np.argsort(d.min(axis=1)):
        j = int(np.argmin(d[i]))
        if d[i, j] < radius and j not in used:
            pairs.append((i, j)); used.add(j)
    if len(pairs) < 2:
        return 1.0, prior_t if pairs else prior_t, len(pairs)
    P = np.array([prev[i] for i, _ in pairs])
    C = np.array([cur[j] for _, j in pairs])
    # scale from inter-blob distance ratios (translation-invariant)
    ratios = []
    for a in range(len(pairs)):
        for b in range(a + 1, len(pairs)):
            d1 = np.linalg.norm(P[a] - P[b]); d2 = np.linalg.norm(C[a] - C[b])
            if d1 > 8:
                ratios.append(d2 / d1)
    s_rel = float(np.clip(np.median(ratios), 0.97, 1.03)) if ratios else 1.0
    t_rel = np.median(C - s_rel * P, axis=0)
    return s_rel, t_rel, len(pairs)


def build_tracks(frame_paths: list[str], prm: CalibParams
                 ) -> tuple[list[Track], list[tuple[float, np.ndarray]]]:
    """Returns (tracks, mosaic poses per frame as (S_k, T_k)):
    mosaic_xy = S_k * image_xy + T_k."""
    poses: list[tuple[float, np.ndarray]] = []
    tracks: list[Track] = []
    active: list[Track] = []
    next_id = 0
    S, T = 1.0, np.zeros(2)
    prev_blobs = None
    t_prior = np.zeros(2)
    radius = max(35.0, 55.0 * prm.r)
    merge_tol = max(10.0, 18.0 * prm.r)

    for k, path in enumerate(frame_paths):
        blobs = detect_red_holds(cv2.imread(path), prm)
        if k > 0:
            s_rel, t_rel, _ = _frame_motion(prev_blobs, blobs, t_prior, radius)
            # camera pose update: x_{k-1} = (x_k - t_rel)/s_rel
            S, T = S / s_rel, T - (S / s_rel) * t_rel
            t_prior = t_rel
        poses.append((S, T.copy()))

        # associate blobs to active tracks via mosaic proximity
        unmatched = list(range(len(blobs)))
        for tr in active:
            if not unmatched:
                break
            m = np.array([S * blobs[j] + T for j in unmatched])
            dd = np.linalg.norm(m - tr.mosaic_xy, axis=1)
            j_rel = int(np.argmin(dd))
            if dd[j_rel] < merge_tol * max(1.0, S):
                j = unmatched.pop(j_rel)
                mx = S * blobs[j] + T
                tr.mosaic_sum += mx; tr.n_obs += 1
                tr.obs[k] = blobs[j].copy()
                tr.last_img, tr.last_frame = blobs[j].copy(), k
        for j in unmatched:
            mx = S * blobs[j] + T
            tr = Track(next_id, mosaic_sum=mx.copy(), n_obs=1)
            tr.obs[k] = blobs[j].copy()
            tr.last_img, tr.last_frame = blobs[j].copy(), k
            next_id += 1
            active.append(tr); tracks.append(tr)
        # retire tracks unseen for a while (keeps association cheap and
        # prevents a re-appearing hold from gluing to a stale track after
        # large drift; re-appearance simply starts a new track and stage 2
        # gives both the same identity)
        active = [t for t in active if k - t.last_frame <= 20]
        prev_blobs = blobs

    return tracks, poses


# ---------------------------------------------------------------------------
# Stage 2: global registration of the track constellation
# ---------------------------------------------------------------------------


def register_constellation(tracks: list[Track], holds_xy: np.ndarray,
                           prm: CalibParams, min_inliers: int = 8
                           ) -> tuple[np.ndarray, list[tuple[int, int, float]]]:
    """Fit mosaic->wall (wall->mosaic as p=[a,b,c]) and return (p, pairs)
    where pairs = (hold_idx, track_idx, dist)."""
    good = [t for t in tracks if t.n_obs >= 4]
    good.sort(key=lambda t: -t.n_obs)
    good = good[:40]
    if len(good) < min_inliers:
        raise RuntimeError(f"only {len(good)} usable tracks (<{min_inliers})")
    pts = np.array([t.mosaic_xy for t in good])

    # Mosaic positions carry COMPOSITION DRIFT (chained frame motions over
    # hundreds of frames) on top of blob noise — at low resolution this
    # exceeds the per-frame tolerance (corpus c04: 95 good tracks, 5/8
    # inliers at per-frame tol). Bootstrap at a registration tolerance;
    # the extend/tighten refit rounds below restore precision.
    from dataclasses import replace as _dc_replace
    reg_prm = _dc_replace(prm, tol_px=max(prm.tol_px * 2.0, 20.0))
    p, n = bootstrap(pts, holds_xy, reg_prm)
    if p is None or n < min_inliers:
        raise RuntimeError(f"global registration failed: {n} inliers "
                           f"(need {min_inliers})")
    # extend + refit at generous tolerance, then tighten (2 rounds)
    for tol in (prm.tol_px * 2.0, prm.tol_px * 1.2):
        pairs = match_inliers(p, holds_xy, pts, tol)
        hi = np.array([q[0] for q in pairs]); bi = np.array([q[1] for q in pairs])
        p = fit(holds_xy[hi], pts[bi])
    pairs = match_inliers(p, holds_xy, pts, prm.tol_px * 1.2)
    if len(pairs) < min_inliers:
        # refit-tightening shrank the consensus below the floor: this is
        # NOT a registration success (corpus c02: 7- and 5-pair "global"
        # results outranked and blocked the homography fallback)
        raise RuntimeError(f"global registration collapsed on refit: "
                           f"{len(pairs)} pairs (need {min_inliers})")
    # map back to full track list indices
    out = [(hid, tracks.index(good[bi]), d) for hid, bi, d in pairs]
    return p, out


# ---------------------------------------------------------------------------
# Stage 3: per-frame transforms
# ---------------------------------------------------------------------------



def _windowed_pairs(tracks, poses, holds_xy, prm, n_frames,
                    win=110, min_win_inliers=6):
    """Drift-tolerant identity assignment: register overlapping TIME WINDOWS
    independently (mosaic drift within ~win frames is negligible even when
    the full-clip mosaic is stretched — corpus c04: composition bias
    stretched a 15 m wall to ~17.5 m, defeating any single similarity).
    Tracks accumulate identity votes across windows; majority wins;
    one-track-per-hold enforced by vote*length score."""
    from collections import Counter
    from dataclasses import replace as _dc_replace

    stride = max(40, win // 2)
    reg_prm = _dc_replace(prm, tol_px=max(prm.tol_px * 1.5, 15.0))
    votes: dict[int, Counter] = {}
    n_windows = 0
    for f_lo in range(0, max(1, n_frames - win // 2), stride):
        f_hi = min(n_frames, f_lo + win)
        idxs, pts = [], []
        for ti, t in enumerate(tracks):
            fs = [f for f in t.obs if f_lo <= f < f_hi]
            if len(fs) >= 3:
                m = np.median([poses[f][0] * t.obs[f] + poses[f][1] for f in fs],
                              axis=0)
                idxs.append(ti); pts.append(m)
        if len(pts) < min_win_inliers:
            continue
        pts_a = np.asarray(pts)
        # cap only the bootstrap SEED pool (O(n^2 m^2); corpus c04: 115 s
        # per orientation with 40-80 tracks/window) — matching and identity
        # votes still run over ALL window tracks.
        if len(pts) > 30:
            order = np.argsort([-len([f for f in tracks[ti].obs
                                      if f_lo <= f < f_hi]) for ti in idxs])[:30]
            seed_pts = pts_a[order]
        else:
            seed_pts = pts_a
        p, n = bootstrap(seed_pts, holds_xy, reg_prm)
        if p is None or n < min_win_inliers:
            continue
        for tol in (reg_prm.tol_px, prm.tol_px * 1.2):
            pairs = match_inliers(p, holds_xy, pts_a, tol)
            if len(pairs) < 3:
                break
            hi = np.array([q[0] for q in pairs]); bi = np.array([q[1] for q in pairs])
            p = fit(holds_xy[hi], pts_a[bi])
        pairs = match_inliers(p, holds_xy, pts_a, prm.tol_px * 1.5)
        if len(pairs) < min_win_inliers:
            continue
        n_windows += 1
        for hid, bi, _d in pairs:
            votes.setdefault(idxs[bi], Counter())[hid] += 1

    claim: dict[int, tuple[int, float]] = {}
    for ti, ctr in votes.items():
        hid, v = ctr.most_common(1)[0]
        if v * 3 < sum(ctr.values()) * 2:      # need a 2/3 majority
            continue
        score = v * tracks[ti].n_obs
        if hid not in claim or score > claim[hid][1]:
            claim[hid] = (ti, score)
    return [(hid, ti, 0.0) for hid, (ti, _s) in claim.items()], n_windows


COLOR_TIERS = [(90, 70, 10), (60, 50, 10), (45, 38, 14)]


def _autotune_color(frame_paths, prm):
    """Pick the strictest HSV tier that finds enough hold blobs (median >= 6
    over sampled frames). Venue lighting varies (corpus c02: only ~4 blobs
    at default floors); tier 0 keeps well-lit clips byte-identical."""
    from dataclasses import replace as _r
    import numpy as _np
    sample = [frame_paths[int(i)] for i in
              _np.linspace(0, len(frame_paths) - 1, 10)]
    imgs = [cv2.imread(p) for p in sample]
    # PRIMARY rule (historical, byte-stable for healthy clips): the first
    # — i.e. strictest — tier with adequate detection wins.
    best = None
    for sf, vf, hs in COLOR_TIERS:
        cand = _r(prm, sat_floor=sf, val_floor=vf, hue_span=hs)
        counts = [len(detect_red_holds(im, cand)) for im in imgs]
        med = float(_np.median(counts))
        if best is None or med > best[2]:
            best = (cand, (sf, vf, hs), med)     # richest, as escalation fallback
        if med >= 6:
            # historical path: first adequate tier wins (byte-stable).
            # NOTE (corpus c03): escalating thin-but-adequate clips to a
            # richer tier made H19/H20 latch for the first time — but cost
            # finish/H6 to added noise. The right future fix is SPATIALLY
            # selective enrichment (top-of-wall only), not a global switch.
            return cand, (sf, vf, hs), med
    if best is not None and best[2] >= 8:
        return best
    # red channel starved even at the best tier: enable the dark-hold
    # channel and re-pick (chalked/dark holds; corpus c04)
    base = best
    for sf, vf, hs in COLOR_TIERS:
        cand = _r(prm, sat_floor=sf, val_floor=vf, hue_span=hs,
                  dark_channel=True)
        counts = [len(detect_red_holds(im, cand)) for im in imgs]
        med = float(_np.median(counts))
        if med <= 45 and (base is None or med > base[2]):
            base = (cand, (sf, vf, hs, "dark"), med)
    if base is not None:
        return base
    return cand, (sf, vf, hs, "dark"), med



def _match_h(H, holds_xy, pts, tol):
    """One-to-one greedy hold<->point matching under a homography."""
    from speedcv.wall_calibration.wall_model import project as h_project
    proj = h_project(H, holds_xy)
    d = np.linalg.norm(pts[:, None] - proj[None], axis=2)
    pairs, used = [], set()
    for pi in np.argsort(d.min(axis=1)):
        hi = int(d[pi].argmin())
        if d[pi, hi] < tol and hi not in used:
            pairs.append((hi, int(pi), float(d[pi, hi]))); used.add(hi)
    return pairs


def _homography_registration(tracks, holds_xy, prm):
    """Perspective-tolerant registration (corpus c02: ground-level angled
    shot; converging verticals defeat any similarity). The similarity
    bootstrap still locks a correct LOCAL patch — use it as a seed, fit a
    wall->mosaic homography on the seed pairs, then GROW: project all
    holds, re-match, refit (3 rounds, tightening). Geometric sanity gates
    reject degenerate growth."""
    from dataclasses import replace as _dc_replace
    from speedcv.wall_calibration.wall_model import homography_from_points, project as h_project

    good = sorted([t for t in tracks if t.n_obs >= 4], key=lambda t: -t.n_obs)[:45]
    if len(good) < 8:
        raise RuntimeError(f"homog: only {len(good)} usable tracks")
    pts = np.array([t.mosaic_xy for t in good])

    reg_prm = _dc_replace(prm, tol_px=max(prm.tol_px * 2.0, 20.0))
    p, n = bootstrap(pts, holds_xy, reg_prm)
    if p is None or n < 5:
        raise RuntimeError(f"homog: no similarity seed ({n} inliers)")
    seed = match_inliers(p, holds_xy, pts, reg_prm.tol_px)
    if len(seed) < 4:
        raise RuntimeError(f"homog: seed too small ({len(seed)})")
    hi = np.array([q[0] for q in seed]); bi = np.array([q[1] for q in seed])
    H = homography_from_points(holds_xy[hi], pts[bi])

    for tol in (reg_prm.tol_px * 1.6, reg_prm.tol_px, prm.tol_px * 1.3):
        pairs = _match_h(H, holds_xy, pts, tol)
        if len(pairs) < 4:
            raise RuntimeError("homog: growth collapsed")
        hi = np.array([q[0] for q in pairs]); bi = np.array([q[1] for q in pairs])
        H = homography_from_points(holds_xy[hi], pts[bi])
    # Final identities at TIGHT tolerance: a correct orientation lock
    # survives tightening; a mirror wrong-lock evaporates (corpus c02:
    # 14 vs 12 at x1.5 became 13 vs 9 at x1.1 — decisive).
    pairs = _match_h(H, holds_xy, pts, prm.tol_px * 1.1)

    # geometric sanity: wall corners must map to a convex quad with sane
    # top/bottom width ratio (perspective, not a fold or explosion)
    corners = h_project(H, np.array([[0, 0], [3, 0], [3, 15], [0, 15]]))
    wb = np.linalg.norm(corners[1] - corners[0])
    wt = np.linalg.norm(corners[2] - corners[3])
    if not (wb > 1 and wt > 1 and 0.2 < wt / wb < 5.0):
        raise RuntimeError(f"homog: degenerate geometry (w ratio {wt/wb:.2f})")
    idx_map = [tracks.index(good[q[1]]) for q in pairs]
    return H, [(q[0], idx_map[i], q[2]) for i, q in enumerate(pairs)]



def _frames_from_homography(tracks, poses, H_wm, id_xy, n_frames):
    """Per-frame wall->image homography = (mosaic->frame) ∘ (wall->mosaic),
    translation-corrected by identified observations in that frame. Gaps
    inherit the composed transform (marked propagated)."""
    from speedcv.wall_calibration.transforms import frontal_approx_from_H

    obs_by_frame: dict[int, list] = {}
    for tr in tracks:
        if tr.hold_id is None:
            continue
        w = id_xy[tr.hold_id]
        for f, uv in tr.obs.items():
            obs_by_frame.setdefault(f, []).append((w, uv))

    frames_out, n_refined = {}, 0
    for k in range(n_frames):
        S, T = poses[k]
        A = np.array([[1 / S, 0, -T[0] / S],
                      [0, 1 / S, -T[1] / S],
                      [0, 0, 1.0]])
        Hk = A @ H_wm
        obs = obs_by_frame.get(k, [])
        if obs:
            W = np.array([w for w, _ in obs]); U = np.array([u for _, u in obs])
            ph = (Hk @ np.hstack([W, np.ones((len(W), 1))]).T).T
            proj = ph[:, :2] / ph[:, 2:3]
            delta = np.median(U - proj, axis=0)
            Hk = np.array([[1, 0, delta[0]], [0, 1, delta[1]], [0, 0, 1.0]]) @ Hk
            err = float(np.mean(np.linalg.norm(U - (proj + delta), axis=1)))
            prop = False; n_refined += 1
        else:
            err, prop = -1.0, True
        y0 = float(np.median([w[1] for w, _ in obs])) if obs else 7.5
        p = frontal_approx_from_H(Hk, 1.5, y0)
        frames_out[str(k)] = {"p": p, "H": Hk.tolist(), "n": len(obs),
                              "err": err, "prop": prop}
    return frames_out, n_refined


def calibrate_global(frame_paths: list[str], wall) -> dict:
    first = cv2.imread(frame_paths[0])
    prm = CalibParams.for_frame_width(first.shape[1])
    prm, tier, med_blobs = _autotune_color(frame_paths, prm)
    holds = [h for h in wall.holds if h.kind in ("hand", "foot")]
    ids = [h.hold_id for h in holds]
    xy = np.array([[h.x, h.y] for h in holds])
    xy_m = xy.copy(); xy_m[:, 0] = 3.0 - xy_m[:, 0]

    tracks, poses = build_tracks(frame_paths, prm)
    log = [f"color tier {tier}, median {med_blobs:.0f} blobs/frame",
           f"tracks: {len(tracks)} total, "
           f"{sum(1 for t in tracks if t.n_obs >= 4)} usable (>=4 obs)"]

    results = {}
    for name, pts in [("normal", xy), ("mirror", xy_m)]:
        pairs_g, err_g = None, ""
        try:
            p_mos_g, pairs_g = register_constellation(tracks, pts, prm)
        except RuntimeError as e:
            err_g = str(e)
        if pairs_g is not None and len(pairs_g) >= 12:
            # decisive global lock: strongest evidence class, done
            results[name] = (p_mos_g, pairs_g, pts, "global", None)
            log.append(f"{name}: {len(pairs_g)} identities (global)")
            continue
        # A scrape-through global (8-11 pairs) is a marginal lock on a
        # self-similar grid — it must COMPETE with homography growth,
        # not preempt it (corpus c02: dual 8-pair "globals" deadlocked
        # the orientation gate while blocking the perspective path).
        if pairs_g is not None:
            results[name] = (p_mos_g, pairs_g, pts, "global-weak", None)
            log.append(f"{name}: {len(pairs_g)} identities (global-weak)")
        # FALLBACK 1: perspective (similarity seed -> homography growth)
        try:
            H_wm, pairs_h = _homography_registration(tracks, pts, prm)
            prev = results.get(name)
            if len(pairs_h) >= 12 and (prev is None or len(pairs_h) > len(prev[1])):
                results[name] = (None, pairs_h, pts, "homog", H_wm)
                log.append(f"{name}: {len(pairs_h)} identities (homography)")
                continue
            log.append(f"{name}: homography {len(pairs_h)} "
                       f"(kept {prev[3] if prev else 'nothing'})")
        except RuntimeError as e:
            log.append(f"{name}: homog failed: {e}")
        if name in results:
            continue   # keep the weak-global candidate
        # FALLBACK 2: windowed (mosaic drift with frontal camera)
        pairs_w, n_win = _windowed_pairs(tracks, poses, pts, prm, len(frame_paths))
        if len(pairs_w) >= 8:
            hi = np.array([q[0] for q in pairs_w])
            mp = np.array([tracks[q[1]].mosaic_xy for q in pairs_w])
            p_mos_w = fit(pts[hi], mp)   # average mosaic transform (fallback use)
            results[name] = (p_mos_w, pairs_w, pts, "windowed", None)
            log.append(f"{name}: {len(pairs_w)} identities "
                       f"(windowed, {n_win} windows)")
        else:
            log.append(f"{name}: global [{err_g or len(pairs_g or [])}]; "
                       f"windowed {len(pairs_w)} (<8)")
    if not results:
        raise RuntimeError(f"global calibration failed. {log}")
    # Evidence classes are not comparable: a GLOBAL registration success
    # is categorically stronger than windowed-fallback votes (small windows
    # are locally mirror-ambiguous by construction). Global beats windowed
    # outright; the ambiguity gate applies only within the same method.
    RANK = {"global": 3, "homog": 2, "global-weak": 1, "windowed": 0}
    methods = {nm: v[3] for nm, v in results.items()}
    top_rank = max(RANK[m] for m in methods.values())
    top = [nm for nm in results if RANK[methods[nm]] == top_rank]
    if len(top) == 1:
        best = top[0]
        log.append(f"orientation: {best} ({methods[best]}; stronger evidence "
                   f"class than the alternative)")
    else:
        best = max(top, key=lambda nm: len(results[nm][1]))
        n_b = len(results[best][1])
        n_o = min(len(results[nm][1]) for nm in top)
        log.append(f"orientation margin: {n_b} vs {n_o} ({methods[best]})")
        if len(top) == 2 and n_o * 1.25 > n_b:
            raise RuntimeError(
                f"orientation ambiguous ({n_b} vs {n_o}); refusing. {log}")
    n_best = len(results[best][1])
    if n_best < 8:
        raise RuntimeError(f"calibration too weak: {n_best} identities. {log}")
    p_mos, pairs, pts_wall = results[best][:3]
    H_wm = results[best][4]   # wall->mosaic homography (homog method only)

    # permanent identity assignment
    for hid_idx, tr_idx, d in pairs:
        tracks[tr_idx].hold_id = ids[hid_idx]
    id_xy = {ids[hid_idx]: pts_wall[hid_idx] for hid_idx, _, _ in pairs}

    # second pass: short tracks (late-appearing top holds, occlusion
    # fragments) get identities under the now-known mosaic transform
    if H_wm is not None:
        _Hi = np.linalg.inv(H_wm)

        def _mos_to_wall(m):
            w = _Hi @ np.array([m[0], m[1], 1.0])
            return w[0] / w[2], w[1] / w[2]

        def _mos_scale(y):
            # local px-per-meter of the mosaic at wall height y
            p0 = H_wm @ np.array([1.5, y, 1.0]); p0 = p0[:2] / p0[2]
            p1 = H_wm @ np.array([1.5, y + 1.0, 1.0]); p1 = p1[:2] / p1[2]
            return float(np.linalg.norm(p0 - p1))
    else:
        a0, b0, c0 = p_mos

        def _mos_to_wall(m):
            return (m[0] - b0) / a0, (c0 - m[1]) / a0

        def _mos_scale(y):
            return abs(a0)
    n2 = 0
    for tr in tracks:
        if tr.hold_id is None and tr.n_obs >= 2:
            m = tr.mosaic_xy
            x, y = _mos_to_wall(m)
            d = np.hypot(pts_wall[:, 0] - x, pts_wall[:, 1] - y)
            j = int(np.argmin(d))
            if d[j] * _mos_scale(y) < prm.tol_px * 1.5:
                tr.hold_id = ids[j]
                id_xy[ids[j]] = pts_wall[j]
                n2 += 1
    log.append(f"second identity pass: +{n2} short tracks identified")

    # FINISH-pad anchor: the timing pad is itself a red blob above the top
    # hold. An unidentified track whose implied wall position sits in the
    # pad zone IS the pad — anchoring it corrects top-region compression
    # (there are no holds above H20 to otherwise constrain the fit) and
    # makes finish timing self-anchoring.
    pad = next((h for h in wall.holds if h.kind == "finish_pad"), None)
    if pad is not None:
        pad_x = 3.0 - pad.x if best == "mirror" else pad.x
        cands = []
        for tr in tracks:
            if tr.hold_id is not None or tr.n_obs < 3:
                continue
            m = tr.mosaic_xy
            x, y = _mos_to_wall(m)
            if 14.0 <= y <= 16.2 and abs(x - pad_x) < 0.9:
                cands.append((tr, y))
        if cands:
            tr = max(cands, key=lambda cy: cy[0].n_obs)[0]
            tr.hold_id = "FINISH"
            id_xy["FINISH"] = np.array([pad_x, pad.y])
            log.append(f"finish-pad anchor: track with {tr.n_obs} obs "
                       f"identified as the timing pad")

    frames_out = {}
    n_refined = 0
    raw_params = {}
    if H_wm is not None:
        frames_out, n_refined = _frames_from_homography(
            tracks, poses, H_wm, id_xy, len(frame_paths))
        frame_iter = []
    else:
        a, b, c = p_mos  # wall -> mosaic: um = a*x + b, vm = -a*y + c
        frame_iter = range(len(frame_paths))
    for k in frame_iter:
        S, T = poses[k]
        # composed transform (always available): wall -> image
        s_c = a / S
        tu_c = (b - T[0]) / S
        tv_c = (c - T[1]) / S
        obs_w, obs_i = [], []
        for tr in tracks:
            if tr.hold_id is not None and k in tr.obs:
                obs_w.append(id_xy[tr.hold_id]); obs_i.append(tr.obs[k])
        if len(obs_w) >= 2:
            p_k = fit(np.array(obs_w), np.array(obs_i))
            if abs(p_k[0] - s_c) > 0.15 * abs(s_c):   # sanity vs composed
                p_k = np.array([s_c, tu_c, tv_c]); prop = True
            else:
                prop = False; n_refined += 1
            errs = [float(np.linalg.norm(
                np.array([p_k[0] * w[0] + p_k[1], -p_k[0] * w[1] + p_k[2]]) - i))
                for w, i in zip(obs_w, obs_i)]
            raw_params[k] = (p_k, len(obs_w), float(np.mean(errs)), prop)
        elif len(obs_w) == 1:
            # single identified anchor (top-of-wall: often only the finish
            # pad in view). Identity is KNOWN, so one point pins the
            # translation exactly; scale comes from the mosaic composition.
            w, i = obs_w[0], obs_i[0]
            p_k = np.array([s_c, i[0] - s_c * w[0], i[1] + s_c * w[1]])
            n_refined += 1
            raw_params[k] = (p_k, 1, 0.0, False)
        else:
            raw_params[k] = (np.array([s_c, tu_c, tv_c]), len(obs_w), -1.0, True)

    # unrefined frames: re-derive from the NEAREST refined anchor via
    # relative camera motion (odometry between the two frames' mosaic
    # poses) — absolute composition inherits integrated drift; anchored
    # relative composition does not. Between two anchors, blend linearly.
    def rel_compose(base_k: int, k: int) -> np.ndarray:
        p_ref = raw_params[base_k][0]
        Sb, Tb = poses[base_k]; Sk, Tk = poses[k]
        s_k = Sb * p_ref[0] / Sk
        tu_k = (Sb * p_ref[1] + Tb[0] - Tk[0]) / Sk
        tv_k = (Sb * p_ref[2] + Tb[1] - Tk[1]) / Sk
        return np.array([s_k, tu_k, tv_k])

    anchors = [k for k in sorted(raw_params) if not raw_params[k][3]]
    if anchors:
        anc = np.array(anchors)
        for k in sorted(raw_params):
            if not raw_params[k][3]:
                continue
            i = int(np.searchsorted(anc, k))
            left = anc[i - 1] if i > 0 else None
            right = anc[i] if i < len(anc) else None
            if left is not None and right is not None:
                w = (k - left) / (right - left)
                p_k = (1 - w) * rel_compose(left, k) + w * rel_compose(right, k)
            else:
                p_k = rel_compose(left if left is not None else right, k)
            _, n, err, _ = raw_params[k]
            raw_params[k] = (p_k, n, err, True)

    # temporal median smoothing (window 5) on refined params
    ks = sorted(raw_params)
    P = np.array([raw_params[k][0] for k in ks])
    Psm = P.copy()
    for i in range(len(ks)):
        lo, hi = max(0, i - 2), min(len(ks), i + 3)
        Psm[i] = np.median(P[lo:hi], axis=0)
    for i, k in enumerate(ks):
        p_k, n, err, prop = raw_params[k]
        frames_out[str(k)] = {"p": Psm[i].tolist(), "n": n, "err": err,
                              "prop": prop}

    frac = n_refined / max(1, len(frame_paths))
    log.append(f"per-frame: {n_refined}/{len(frame_paths)} refined "
               f"({frac:.0%}), rest composed from mosaic")

    # Per-frame OBSERVED image positions of every identified hold. Contacts
    # measured against these (instead of model projections) are immune to
    # per-frame transform error — both the hand keypoint and the hold
    # observation pass through the same transform, so its error cancels.
    track_obs: dict[str, dict[str, list[float]]] = {}
    for tr in tracks:
        if tr.hold_id is None:
            continue
        d = track_obs.setdefault(tr.hold_id, {})
        for f, uv in tr.obs.items():
            d[str(f)] = [float(uv[0]), float(uv[1])]

    return {
        "health": {"identified_tracks": len(pairs), "refined_frac": round(frac, 3)},
        "orientation": best,
        "anchor": -1,
        "hold_ids": ids,
        "track_obs": track_obs,
        "log": log,
        "frames": frames_out,
    }
