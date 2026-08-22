"""
Topology post-processing for cleaner expert-style A/V maps.
Conservative: operate on model vessel pixels only (no FOV flood-fill).
"""
from __future__ import annotations

import numpy as np

from .config import ARTERY_CLASS, UNCERTAIN_CLASS, VEIN_CLASS


def _od_center(intensity: np.ndarray, vessel: np.ndarray):
    import cv2

    blur = cv2.GaussianBlur(intensity.astype(np.float32), (25, 25), 0)
    dens = cv2.blur((vessel > 0).astype(np.float32), (25, 25))
    score = blur + 20.0 * dens
    _, _, _, loc = cv2.minMaxLoc(score.astype(np.float32))
    h, w = intensity.shape
    r = max(18, int(0.08 * min(h, w)))
    return loc[0], loc[1], r


def refine_av_map(
    class_map: np.ndarray,
    rgb: np.ndarray,
    vessel_prob: np.ndarray | None = None,
    soft_probs: np.ndarray | None = None,
) -> np.ndarray:
    """
    Clean A/V trees without expanding into background.
    soft_probs / vessel_prob optional — used only to re-score existing vessel pixels.
    """
    import cv2

    out = class_map.astype(np.int64).copy()
    h, w = out.shape
    intensity = 0.7 * rgb[:, :, 1].astype(np.float32) + 0.3 * rgb[:, :, 0].astype(
        np.float32
    )

    # strict vessel mask from CURRENT labels only
    vessel = (
        (out == ARTERY_CLASS) | (out == VEIN_CLASS) | (out == UNCERTAIN_CLASS)
    ).astype(np.uint8) * 255

    # optional: shrink using vessel head if available (do not expand)
    if vessel_prob is not None:
        vp = np.asarray(vessel_prob, dtype=np.float32)
        if vp.shape[:2] != (h, w):
            vp = cv2.resize(vp, (w, h), interpolation=cv2.INTER_LINEAR)
        # keep only high-confidence vessel core (reduce 2× overpaint vs GT)
        thr = float(np.percentile(vp[vessel > 0], 35)) if (vessel > 0).any() else 0.55
        thr = max(0.45, min(0.72, thr))
        vessel = np.where((vessel > 0) & (vp >= thr), 255, 0).astype(np.uint8)

    k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    vessel = cv2.morphologyEx(vessel, cv2.MORPH_CLOSE, k3, iterations=1)

    num, labs, stats, _ = cv2.connectedComponentsWithStats(vessel, 8)
    cleaned = np.zeros_like(vessel)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= 8:
            cleaned[labs == i] = 255
    vessel = cleaned

    work = np.zeros_like(out)
    work[vessel > 0] = out[vessel > 0]

    # soft re-score on vessel only (if available)
    if soft_probs is not None:
        sp = np.asarray(soft_probs)
        if sp.ndim == 3 and sp.shape[0] <= 8:
            if sp.shape[1:] != (h, w):
                sp = np.stack(
                    [
                        cv2.resize(sp[c], (w, h), interpolation=cv2.INTER_LINEAR)
                        for c in range(sp.shape[0])
                    ],
                    0,
                )
            if sp.shape[0] > ARTERY_CLASS:
                p_a = sp[ARTERY_CLASS]
                p_v = sp[VEIN_CLASS]
                on = vessel > 0
                med = float(np.median(intensity[on])) if on.any() else 0.0
                bright = intensity - med
                art = p_a + 0.15 * (bright > 0).astype(np.float32)
                vein = p_v + 0.15 * (bright <= 0).astype(np.float32)
                work[on & (art >= vein)] = ARTERY_CLASS
                work[on & (art < vein)] = VEIN_CLASS

    # restore vessel pixels wiped to 0
    miss = (vessel > 0) & (work == 0)
    if miss.any():
        med = float(np.median(intensity[vessel > 0]))
        work[miss & (intensity <= med)] = VEIN_CLASS
        work[miss & (intensity > med)] = ARTERY_CLASS

    od_x, od_y, od_r = _od_center(intensity, vessel)
    yy, xx = np.indices((h, w))
    dist_od = np.hypot(xx - od_x, yy - od_y)
    od_core = dist_od <= od_r * 0.95

    # propagate green → A/V using connectivity (leave OD core green)
    for _ in range(25):
        unc = (work == UNCERTAIN_CLASS) & ~od_core
        if not unc.any():
            break
        a = (work == ARTERY_CLASS).astype(np.uint8)
        v = (work == VEIN_CLASS).astype(np.uint8)
        a_d = cv2.dilate(a, k3, 1)
        v_d = cv2.dilate(v, k3, 1)
        only_a = unc & (a_d > 0) & (v_d == 0)
        only_v = unc & (v_d > 0) & (a_d == 0)
        both = unc & (a_d > 0) & (v_d > 0)
        work[only_a] = ARTERY_CLASS
        work[only_v] = VEIN_CLASS
        if both.any():
            med = float(np.median(intensity[work > 0]))
            work[both & (intensity <= med)] = VEIN_CLASS
            work[both & (intensity > med)] = ARTERY_CLASS

    left = (work == UNCERTAIN_CLASS) & ~od_core
    if left.any():
        width = cv2.distanceTransform((vessel > 0).astype(np.uint8), cv2.DIST_L2, 5)
        med_i = float(np.median(intensity[vessel > 0]))
        med_w = float(np.median(width[vessel > 0]))
        score = (med_i - intensity) / (np.std(intensity[vessel > 0]) + 1e-6) + 0.4 * (
            (width - med_w) / (np.std(width[vessel > 0]) + 1e-6)
        )
        work[left & (score >= 0)] = VEIN_CLASS
        work[left & (score < 0)] = ARTERY_CLASS

    work[od_core & (vessel > 0)] = UNCERTAIN_CLASS

    # thin green at true A/V crossings (not full FOV)
    a = (work == ARTERY_CLASS).astype(np.uint8)
    v = (work == VEIN_CLASS).astype(np.uint8)
    a_d = cv2.dilate(a, k2, 1)
    v_d = cv2.dilate(v, k2, 1)
    cross = (a_d > 0) & (v_d > 0) & (vessel > 0) & ~od_core
    work[cross] = UNCERTAIN_CLASS

    # component majority (cleaner trees) — only flecks
    bin_v = ((work == ARTERY_CLASS) | (work == VEIN_CLASS)).astype(np.uint8) * 255
    n2, l2, st2, _ = cv2.connectedComponentsWithStats(bin_v, 8)
    for i in range(1, n2):
        if st2[i, cv2.CC_STAT_AREA] < 20:
            continue
        m = l2 == i
        ac = int((work[m] == ARTERY_CLASS).sum())
        vc = int((work[m] == VEIN_CLASS).sum())
        if ac + vc == 0:
            continue
        maj = ARTERY_CLASS if ac >= vc else VEIN_CLASS
        minority = min(ac, vc)
        if minority > 0 and minority / (ac + vc) < 0.22:
            work[m] = maj

    # drop tiny islands
    for cls in (ARTERY_CLASS, VEIN_CLASS, UNCERTAIN_CLASS):
        m = (work == cls).astype(np.uint8) * 255
        n3, l3, st3, _ = cv2.connectedComponentsWithStats(m, 8)
        for i in range(1, n3):
            if st3[i, cv2.CC_STAT_AREA] < 5:
                yyx = l3 == i
                if cls == UNCERTAIN_CLASS and not (yyx & od_core).any():
                    med = float(np.median(intensity[vessel > 0]))
                    work[yyx] = (
                        VEIN_CLASS if intensity[yyx].mean() <= med else ARTERY_CLASS
                    )
                elif cls != UNCERTAIN_CLASS:
                    dil = cv2.dilate(yyx.astype(np.uint8), k2)
                    neigh = work[(dil > 0) & ~yyx]
                    ac = int((neigh == ARTERY_CLASS).sum())
                    vc = int((neigh == VEIN_CLASS).sum())
                    if ac + vc > 0:
                        work[yyx] = ARTERY_CLASS if ac >= vc else VEIN_CLASS
                    else:
                        work[yyx] = 0

    work[vessel == 0] = 0
    return work
