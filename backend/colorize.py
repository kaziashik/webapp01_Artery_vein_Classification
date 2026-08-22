"""Map class IDs to red/blue vessel visualization (paper Figure 8 style)."""
from __future__ import annotations

import numpy as np
from PIL import Image

from .config import ARTERY_CLASS, UNCERTAIN_CLASS, VEIN_CLASS


def class_map_to_rgb(
    class_map: np.ndarray,
    vein_id: int = VEIN_CLASS,
    artery_id: int = ARTERY_CLASS,
    uncertain_id: int = UNCERTAIN_CLASS,
) -> np.ndarray:
    """
    Convert HxW integer class map to HxWx3 uint8 RGB image.
    Matches VC-Net restruction_av convention:
      artery (class 3) -> red
      vein   (class 2) -> blue
      uncertain (1)    -> green
      background (0)   -> black
    """
    h, w = class_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[class_map == artery_id] = (255, 0, 0)
    rgb[class_map == vein_id] = (0, 0, 255)
    rgb[class_map == uncertain_id] = (0, 255, 0)
    # rare joint / ambiguous class 4 in original code -> white
    rgb[class_map == 4] = (255, 255, 255)
    return rgb


def rgb_to_pil(rgb: np.ndarray) -> Image.Image:
    return Image.fromarray(rgb, mode="RGB")


def overlay_on_fundus(
    fundus_rgb: np.ndarray,
    label_rgb: np.ndarray,
    alpha: float = 0.55,
) -> np.ndarray:
    """Blend label colors over the fundus where vessels exist."""
    fund = fundus_rgb.astype(np.float32)
    lab = label_rgb.astype(np.float32)
    mask = (lab.sum(axis=2) > 0)[..., None]
    out = fund.copy()
    out = np.where(mask, fund * (1 - alpha) + lab * alpha, fund)
    return np.clip(out, 0, 255).astype(np.uint8)
