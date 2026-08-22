"""
Improved classical retinal vessel + A/V map aimed at DRIVE-style labels:
  red=artery, blue=vein, green=uncertain, black=background.

Uses Frangi vesselness (dark ridges on green+CLAHE) which matches ground-
truth vessel locations much better than adaptiveThreshold.
"""
from __future__ import annotations

import numpy as np

from .config import ARTERY_CLASS, UNCERTAIN_CLASS, VEIN_CLASS


def _fov_mask(gray: np.ndarray) -> np.ndarray:
    import cv2

    blur = cv2.GaussianBlur(gray, (9, 9), 0)
    _, m = cv2.threshold(blur, 10, 255, cv2.THRESH_BINARY)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num > 1:
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(labels == best, 255, 0).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    # mild border shrink only
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)), 1)
    return m


def _vessel_probability(rgb: np.ndarray, fov: np.ndarray) -> np.ndarray:
    """Return float map in [0,1] where vessels are high."""
    import cv2

    g = rgb[:, :, 1]
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g = clahe.apply(g)

    vessel = None
    try:
        from skimage.filters import frangi

        img = g.astype(np.float64) / 255.0
        # vessels are darker ridges on the fundus green channel
        vessel = frangi(img, sigmas=range(1, 6), black_ridges=True)
    except Exception:
        vessel = None

    if vessel is None or float(np.nanmax(vessel) or 0) < 1e-8:
        # black-hat fallback
        acc = np.zeros_like(g, dtype=np.float32)
        for k in (3, 5, 7, 9, 11, 15):
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            acc = np.maximum(acc, cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, ker).astype(np.float32))
        vessel = acc

    vessel = np.nan_to_num(vessel.astype(np.float64), nan=0.0)
    vessel[fov == 0] = 0
    mx = vessel.max()
    if mx > 0:
        vessel = vessel / mx
    return vessel.astype(np.float64)


def _binarize(vessel_prob: np.ndarray, fov: np.ndarray) -> np.ndarray:
    import cv2

    vals = vessel_prob[fov > 0]
    if vals.size == 0:
        return np.zeros(vessel_prob.shape, dtype=np.uint8)

    # slightly denser vessels for Frangi (better recall vs DRIVE-style labels)
    thr = float(np.percentile(vals, 88))
    thr = max(thr, 0.015)
    binary = ((vessel_prob >= thr) & (fov > 0)).astype(np.uint8) * 255

    # light cleanup only — keep continuous fine branches
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1
    )
    binary = cv2.morphologyEx(
        binary, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2)), iterations=1
    )

    # remove tiny isolated blobs (salt noise), keep tree
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    cleaned = np.zeros_like(binary)
    min_area = 12
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == i] = 255
    return cleaned


def _optic_disc(rgb: np.ndarray, fov: np.ndarray):
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (25, 25), 0)
    blur = cv2.bitwise_and(blur, blur, mask=fov)
    _, _, _, max_loc = cv2.minMaxLoc(blur)
    h, w = gray.shape
    r = max(20, int(0.08 * min(h, w)))
    return max_loc[0], max_loc[1], r


def _classify_av(rgb: np.ndarray, vessels: np.ndarray, fov: np.ndarray) -> np.ndarray:
    import cv2

    class_map = np.zeros(vessels.shape, dtype=np.int64)
    if vessels.max() == 0:
        return class_map

    # intensities on green/red; veins usually darker
    g = rgb[:, :, 1].astype(np.float32)
    r = rgb[:, :, 0].astype(np.float32)
    intensity = 0.7 * g + 0.3 * r
    width = cv2.distanceTransform(vessels, cv2.DIST_L2, 5)

    vmask = vessels > 0
    med_i = float(np.median(intensity[vmask]))
    std_i = float(np.std(intensity[vmask]) + 1e-6)
    med_w = float(np.median(width[vmask]))
    std_w = float(np.std(width[vmask]) + 1e-6)

    od_x, od_y, od_r = _optic_disc(rgb, fov)
    yy, xx = np.indices(vessels.shape)
    dist_od = np.hypot(xx - od_x, yy - od_y)

    # mark OD neighborhood as uncertain (green) on vessels — like sample GTs
    od_ring = (dist_od <= od_r * 1.15) & vmask
    class_map[od_ring] = UNCERTAIN_CLASS

    # remaining: segment-connected labeling
    work = vessels.copy()
    work[od_ring] = 0
    num, labels, stats, _ = cv2.connectedComponentsWithStats(work, connectivity=8)

    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] < 8:
            continue
        m = labels == i
        mean_i = float(intensity[m].mean())
        mean_w = float(width[m].mean())
        # vessel score: darker+wider → vein
        score = 0.7 * ((med_i - mean_i) / std_i) + 0.3 * ((mean_w - med_w) / std_w)

        # ultra-thin / tiny far branches → uncertain
        mean_d = float(dist_od[m].mean())
        if mean_w < 0.85 and stats[i, cv2.CC_STAT_AREA] < 35 and mean_d > od_r * 2.5:
            class_map[m] = UNCERTAIN_CLASS
            continue

        if score >= 0.05:
            class_map[m] = VEIN_CLASS
        else:
            class_map[m] = ARTERY_CLASS

    # any leftover vessel pixels
    leftover = vmask & (class_map == 0)
    class_map[leftover & (intensity <= med_i)] = VEIN_CLASS
    class_map[leftover & (intensity > med_i)] = ARTERY_CLASS
    return class_map


def predict_demo_class_map(rgb: np.ndarray) -> np.ndarray:
    import cv2

    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected HxWx3 RGB")
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fov = _fov_mask(gray)
    prob = _vessel_probability(rgb, fov)
    vessels = _binarize(prob, fov)
    return _classify_av(rgb, vessels, fov)
