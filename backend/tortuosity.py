"""
Tortuosity measurement + artery/vein *separation* views.

Implements the method from:
  Amir Hamzah et al. (2026), "An improved tortuosity measurement method
  combining curvature-based, breadth-first search and Euclidean distance
  for retinal image analysis", PeerJ.

Sits AFTER existing A/V classification. Does not replace the red/blue/green
label map shown first in the UI.

Project label IDs (VC-Net / this app — not the paper's 1=vein numbering):
  0 background, 1 overlap/uncertain, 2 vein, 3 artery
"""
from __future__ import annotations

import heapq
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from .config import ARTERY_CLASS, UNCERTAIN_CLASS, VEIN_CLASS

VEIN = VEIN_CLASS  # 2
ARTERY = ARTERY_CLASS  # 3
OVERLAP = UNCERTAIN_CLASS  # 1


# ---------------------------------------------------------------------
# 1. Optic disc detection
# ---------------------------------------------------------------------
def detect_optic_disc(rgb_fundus: np.ndarray) -> Tuple[int, int, int]:
    """
    Locate the optic disc as the brightest roughly circular region.
    Returns (cx, cy, radius) in pixels.
    """
    import cv2

    gray = cv2.cvtColor(rgb_fundus, cv2.COLOR_RGB2GRAY)
    gray = cv2.GaussianBlur(gray, (15, 15), 0)

    thresh_val = float(np.percentile(gray, 98))
    _, bright = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    bright = bright.astype(np.uint8)

    contours, _ = cv2.findContours(bright, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = gray.shape
        return (w // 2, h // 2, int(0.08 * h))

    largest = max(contours, key=cv2.contourArea)
    (cx, cy), radius = cv2.minEnclosingCircle(largest)
    r = int(max(8, radius))
    return (int(cx), int(cy), r)


# ---------------------------------------------------------------------
# 2. Per-class skeletonization
# ---------------------------------------------------------------------
def skeletonize_class(
    label_map: np.ndarray, cls: int, include_overlap: bool = True
) -> np.ndarray:
    """Reduce one vessel class to a 1-pixel-wide centerline."""
    from skimage.morphology import skeletonize

    mask = label_map == cls
    if include_overlap:
        mask = mask | (label_map == OVERLAP)
    return skeletonize(mask.astype(bool))


def class_mask(label_map: np.ndarray, cls: int, include_overlap: bool = True) -> np.ndarray:
    mask = label_map == cls
    if include_overlap:
        mask = mask | (label_map == OVERLAP)
    return mask.astype(bool)


# ---------------------------------------------------------------------
# 3 & 4. Start / end point identification
# ---------------------------------------------------------------------
def find_start_points(
    skeleton: np.ndarray,
    od_center: Tuple[int, int],
    od_radius: int,
    buffer: int = 8,
) -> Set[Tuple[int, int]]:
    cx, cy = od_center
    ys, xs = np.nonzero(skeleton)
    dists = np.sqrt((xs.astype(np.float64) - cx) ** 2 + (ys.astype(np.float64) - cy) ** 2)
    valid = (dists >= od_radius) & (dists <= od_radius + buffer)
    return set(zip(xs[valid].tolist(), ys[valid].tolist()))


def find_end_points(
    skeleton: np.ndarray, od_center: Tuple[int, int], od_radius: int
) -> List[Tuple[int, int]]:
    import cv2

    kernel = np.array([[1, 1, 1], [1, 10, 1], [1, 1, 1]], dtype=np.float32)
    neighbor_count = cv2.filter2D(
        skeleton.astype(np.uint8), -1, kernel, borderType=cv2.BORDER_CONSTANT
    )
    endpoints_mask = (neighbor_count == 11) & skeleton

    cx, cy = od_center
    ys, xs = np.nonzero(endpoints_mask)
    dists = np.sqrt((xs.astype(np.float64) - cx) ** 2 + (ys.astype(np.float64) - cy) ** 2)
    outside = dists > od_radius
    return list(zip(xs[outside].tolist(), ys[outside].tolist()))


# ---------------------------------------------------------------------
# 5. Weighted shortest path (curve) + Euclidean straight length
# ---------------------------------------------------------------------
def _bfs_path_length(
    skeleton: np.ndarray,
    start_pixels: Set[Tuple[int, int]],
    end_point: Tuple[int, int],
) -> Optional[float]:
    if not start_pixels:
        return None
    h, w = skeleton.shape
    dist_map = {end_point: 0.0}
    heap = [(0.0, end_point)]
    visited: Set[Tuple[int, int]] = set()
    sqrt2 = float(np.sqrt(2.0))
    neighbors_8 = [
        (-1, -1, sqrt2),
        (-1, 0, 1.0),
        (-1, 1, sqrt2),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (1, -1, sqrt2),
        (1, 0, 1.0),
        (1, 1, sqrt2),
    ]

    while heap:
        dist, (x, y) = heapq.heappop(heap)
        if (x, y) in visited:
            continue
        visited.add((x, y))
        if (x, y) in start_pixels:
            return dist
        for dx, dy, step in neighbors_8:
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and skeleton[ny, nx] and (nx, ny) not in visited:
                new_dist = dist + step
                if new_dist < dist_map.get((nx, ny), float("inf")):
                    dist_map[(nx, ny)] = new_dist
                    heapq.heappush(heap, (new_dist, (nx, ny)))
    return None


def trace_vessel_paths(
    skeleton: np.ndarray,
    od_center: Tuple[int, int],
    od_radius: int,
    buffer: int = 8,
) -> List[Dict[str, Any]]:
    start_pixels = find_start_points(skeleton, od_center, od_radius, buffer)
    end_points = find_end_points(skeleton, od_center, od_radius)

    results: List[Dict[str, Any]] = []
    cx, cy = od_center
    for ep in end_points:
        curve_len = _bfs_path_length(skeleton, start_pixels, ep)
        if curve_len is None:
            continue
        straight_len = float(np.sqrt((ep[0] - cx) ** 2 + (ep[1] - cy) ** 2))
        results.append(
            {
                "start": od_center,
                "end": ep,
                "curve_len": round(float(curve_len), 2),
                "straight_len": round(straight_len, 2),
            }
        )
    return results


def compute_tortuosity(vessel_paths: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    for v in vessel_paths:
        if v["straight_len"] > 0:
            v["tortuosity"] = round(v["curve_len"] / v["straight_len"], 4)
        else:
            v["tortuosity"] = None
    return vessel_paths


def _summarize(paths: List[Dict[str, Any]]) -> Dict[str, Any]:
    valid = [v["tortuosity"] for v in paths if v.get("tortuosity") is not None]
    return {
        "vessels": paths[:40],
        "mean_tortuosity": round(float(np.mean(valid)), 4) if valid else None,
        "count": len(valid),
    }


def analyze_tortuosity(
    label_map: np.ndarray,
    rgb_fundus: np.ndarray,
    include_overlap: bool = True,
) -> Dict[str, Any]:
    cx, cy, r = detect_optic_disc(rgb_fundus)
    report: Dict[str, Any] = {"od_center": (cx, cy), "od_radius": r}
    for name, cls in (("artery", ARTERY), ("vein", VEIN)):
        skel = skeletonize_class(label_map, cls, include_overlap=include_overlap)
        paths = compute_tortuosity(trace_vessel_paths(skel, (cx, cy), r))
        report[name] = _summarize(paths)
    return report


# ---------------------------------------------------------------------
# Figure-style separation images (paper Figure 4 c–h)
# ---------------------------------------------------------------------
def _binary_rgb(mask: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*mask.shape, 3), dtype=np.uint8)
    rgb[mask] = 255
    return rgb


def _skel_with_od(
    skeleton: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    line_rgb: Tuple[int, int, int],
) -> np.ndarray:
    import cv2

    rgb = np.zeros((*skeleton.shape, 3), dtype=np.uint8)
    rgb[skeleton] = line_rgb
    cv2.circle(rgb, (cx, cy), int(radius), (220, 40, 40), 2)
    cv2.circle(rgb, (cx, cy), 4, (220, 40, 40), -1)
    return rgb


def render_separation_views(
    label_map: np.ndarray,
    rgb_fundus: np.ndarray,
    include_overlap: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Extra outputs (does not modify the original A/V color map):
      artery_mask, vein_mask, artery_skel_od, vein_skel_od
    """
    cx, cy, r = detect_optic_disc(rgb_fundus)
    a_mask = class_mask(label_map, ARTERY, include_overlap)
    v_mask = class_mask(label_map, VEIN, include_overlap)
    a_skel = skeletonize_class(label_map, ARTERY, include_overlap)
    v_skel = skeletonize_class(label_map, VEIN, include_overlap)
    return {
        "artery_mask": _binary_rgb(a_mask),
        "vein_mask": _binary_rgb(v_mask),
        "artery_skel_od": _skel_with_od(a_skel, cx, cy, r, (255, 80, 80)),
        "vein_skel_od": _skel_with_od(v_skel, cx, cy, r, (80, 140, 255)),
    }
