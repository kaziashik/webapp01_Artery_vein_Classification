"""Fundus preprocessing shared by train + inference (VC-Net paper style)."""
from __future__ import annotations

import numpy as np
from PIL import Image


def enhance_fundus_rgb(rgb: np.ndarray) -> np.ndarray:
    """
    Per-channel CLAHE + mild gamma — same family as VC-Net
    utils.data_utils (dataset_normalized / clahe_equalized / adjust_gamma).
    Keeps visual appearance but boosts thin vessels for CNN.
    """
    import cv2

    out = np.zeros_like(rgb, dtype=np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    for c in range(3):
        ch = rgb[:, :, c]
        # match paper: normalize then CLAHE on uint8 range
        ch_f = ch.astype(np.float32)
        mean = float(ch_f[ch_f > 10].mean()) if (ch_f > 10).any() else float(ch_f.mean())
        std = float(ch_f[ch_f > 10].std()) if (ch_f > 10).any() else float(ch_f.std() + 1e-6)
        ch_n = (ch_f - mean) / (std + 1e-6)
        ch_n = np.clip((ch_n * 40.0) + 128.0, 0, 255).astype(np.uint8)
        ch_c = clahe.apply(ch_n)
        # gamma 1.2
        inv = 1.0 / 1.2
        table = np.array(
            [((i / 255.0) ** inv) * 255 for i in range(256)], dtype=np.uint8
        )
        out[:, :, c] = cv2.LUT(ch_c, table)
    return out


def pil_enhance(img: Image.Image) -> Image.Image:
    arr = np.asarray(img.convert("RGB"))
    return Image.fromarray(enhance_fundus_rgb(arr), mode="RGB")
