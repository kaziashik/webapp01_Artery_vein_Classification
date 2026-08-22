"""
Batch A/V labeling for images/ → output/.

  python -m backend.batch_predict
  python -m backend.batch_predict --images ../images --out ../output/vcnet
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_THIS = Path(__file__).resolve()
_WEBAPP = _THIS.parent.parent
_PROJECT = _WEBAPP.parent
if str(_WEBAPP) not in sys.path:
    sys.path.insert(0, str(_WEBAPP))

from backend.predict import AVPredictor, reset_predictor  # noqa: E402
from backend.colorize import class_map_to_rgb  # noqa: E402
from backend import config  # noqa: E402


def _gt_to_class(label_rgb: np.ndarray) -> np.ndarray:
    r = label_rgb[:, :, 0]
    g = label_rgb[:, :, 1]
    b = label_rgb[:, :, 2]
    label = np.zeros(r.shape, dtype=np.int64)
    label[b == 255] = 2
    label[r == 255] = 3
    label[g == 255] = 1
    grey = (r == g) & (g == b)
    label[grey] = 0
    return label


def dice(pred: np.ndarray, gt: np.ndarray, cls: int) -> float:
    p = pred == cls
    g = gt == cls
    inter = np.logical_and(p, g).sum()
    s = p.sum() + g.sum()
    if s == 0:
        return float("nan")  # both empty — do not count as perfect
    return float(2 * inter / s)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", default=str(_PROJECT / "images"))
    ap.add_argument("--labels", default=str(_PROJECT / "label"))
    ap.add_argument("--out", default=str(_PROJECT / "output" / "vcnet"))
    ap.add_argument("--weights", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--refine", action="store_true", default=True)
    ap.add_argument("--no-refine", action="store_true")
    args = ap.parse_args()

    img_dir = Path(args.images)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir = Path(args.labels)

    reset_predictor()
    pred = AVPredictor(
        weights_path=Path(args.weights) if args.weights else None,
        device=args.device,
        allow_demo=True,
    )
    print(f"[batch] mode={pred.mode} device={pred.device_name}")

    files = sorted(
        [
            p
            for p in img_dir.iterdir()
            if p.suffix.lower() in config.ALLOWED_EXTENSIONS
        ],
        key=lambda p: p.name,
    )
    metrics = []
    for p in files:
        class_map, rgb, meta = pred.predict_class_map(p)
        if not args.no_refine:
            try:
                from backend.refine import refine_av_map

                class_map = refine_av_map(class_map, rgb)
            except Exception as e:
                print(f" refine skip {p.name}: {e}")
        lab = class_map_to_rgb(class_map)
        out_p = out_dir / f"{p.stem}_av_label.png"
        Image.fromarray(lab).save(out_p)
        Image.fromarray(rgb).save(out_dir / f"{p.stem}_input.png")
        row = {"image": p.name, "mode": meta.get("mode"), "out": str(out_p)}
        gt_path = lbl_dir / p.name
        if gt_path.is_file():
            gt = np.asarray(Image.open(gt_path).convert("RGB"))
            if gt.shape[:2] == class_map.shape[:2]:
                gtc = _gt_to_class(gt)
                row["dice_a"] = dice(class_map, gtc, 3)
                row["dice_v"] = dice(class_map, gtc, 2)
                row["dice_vessel"] = dice(
                    (class_map > 0).astype(np.int64),
                    (gtc > 0).astype(np.int64),
                    1,
                )
        metrics.append(row)
        extra = (
            f"  Da={row.get('dice_a', 0):.3f} Dv={row.get('dice_v', 0):.3f}"
            if "dice_a" in row
            else ""
        )
        print(f"  {p.name} -> {out_p.name}{extra}")

    da_list = [m["dice_a"] for m in metrics if "dice_a" in m and m["dice_a"] == m["dice_a"]]
    dv_list = [m["dice_v"] for m in metrics if "dice_v" in m and m["dice_v"] == m["dice_v"]]
    summary = {
        "mode": pred.mode,
        "n": len(metrics),
        "mean_dice_a": float(np.mean(da_list)) if da_list else None,
        "mean_dice_v": float(np.mean(dv_list)) if dv_list else None,
        "items": metrics,
    }
    (out_dir / "batch_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[batch] saved {len(files)} labels to {out_dir}")
    if summary["mean_dice_a"] is not None:
        print(
            f"[batch] mean Dice artery={summary['mean_dice_a']:.4f} "
            f"vein={summary['mean_dice_v']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
