"""
Train higher-accuracy A/V models from project data/ datasets.

Two-stage supervised model (no PyTorch required):
  1) vessel binary classifier  (from vessel/ + mask/)
  2) artery/vein(+uncertain) classifier on vessel pixels (from label/)

Preferred training root:
  data/DRIVE_AV/training/{images,label,mask,vessel}

Usage (from this project folder):
  python -m backend.train_drive
  python -m backend.train_drive --datasets DRIVE_AV LES_AV
"""
from __future__ import annotations

import argparse
import pickle
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .config import (
    ARTERY_CLASS,
    PROJECT_ROOT,
    UNCERTAIN_CLASS,
    VEIN_CLASS,
    WEBAPP_ROOT,
    WEIGHTS_DIR,
)
from .demo_vessel import _fov_mask, _vessel_probability
from .label_model import _features, _rgb_label_to_class

# Prefer DRIVE (matched FOV + paper baseline)
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
MODEL_PATH = WEIGHTS_DIR / "av_pixel_model.pkl"
METRICS_PATH = WEIGHTS_DIR / "train_metrics.json"


def _load_png(path: Path, mode: str = "RGB") -> np.ndarray:
    from PIL import Image

    return np.array(Image.open(path).convert(mode))


def _list_samples(split_dir: Path) -> List[str]:
    img_dir = split_dir / "images"
    if not img_dir.is_dir():
        return []
    names = sorted(
        [p.stem for p in img_dir.glob("*.png")],
        key=lambda s: int(s) if s.isdigit() else s,
    )
    return names


def _load_sample(split_dir: Path, stem: str):
    rgb = _load_png(split_dir / "images" / f"{stem}.png", "RGB")
    label = _rgb_label_to_class(_load_png(split_dir / "label" / f"{stem}.png", "RGB"))
    mask_p = split_dir / "mask" / f"{stem}.png"
    ves_p = split_dir / "vessel" / f"{stem}.png"
    if mask_p.is_file():
        mask = (_load_png(mask_p, "L") > 127).astype(np.uint8)
    else:
        import cv2

        mask = (_fov_mask(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)) > 0).astype(np.uint8)
    if ves_p.is_file():
        vessel = (_load_png(ves_p, "L") > 0).astype(np.uint8)
        # Some LES vessel maps are multi-class integer; treat any >0 as vessel
        vessel = (vessel > 0).astype(np.uint8)
    else:
        vessel = (label > 0).astype(np.uint8)
    # Resize GT maps if needed
    if label.shape[:2] != rgb.shape[:2]:
        from PIL import Image

        label = np.array(
            Image.fromarray(label.astype(np.uint8)).resize(
                (rgb.shape[1], rgb.shape[0]), Image.NEAREST
            )
        )
    if mask.shape[:2] != rgb.shape[:2]:
        from PIL import Image

        mask = np.array(
            Image.fromarray(mask * 255).resize(
                (rgb.shape[1], rgb.shape[0]), Image.NEAREST
            )
        )
        mask = (mask > 127).astype(np.uint8)
    if vessel.shape[:2] != rgb.shape[:2]:
        from PIL import Image

        vessel = np.array(
            Image.fromarray(vessel * 255).resize(
                (rgb.shape[1], rgb.shape[0]), Image.NEAREST
            )
        )
        vessel = (vessel > 127).astype(np.uint8)
    return rgb, label, mask, vessel


def _sample_indices(
    mask: np.ndarray,
    n: int,
    rng: np.random.Generator,
) -> np.ndarray:
    idx = np.argwhere(mask)
    if len(idx) == 0:
        return idx
    if len(idx) <= n:
        return idx
    ch = rng.choice(len(idx), size=n, replace=False)
    return idx[ch]


def _collect_dataset(
    split_dirs: Sequence[Path],
    max_vessel_per_image: int = 10000,
    max_bg_per_image: int = 4000,
    seed: int = 42,
    max_side: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      X_ves, y_ves  for vessel binary (y in {0,1})
      X_av,  y_av   for A/V on true vessels (y in {1,2,3})
    """
    from PIL import Image
    import cv2

    rng = np.random.default_rng(seed)
    X_ves, y_ves = [], []
    X_av, y_av = [], []

    for split_dir in split_dirs:
        names = _list_samples(split_dir)
        print(f"[train] {split_dir}: {len(names)} samples")
        for stem in names:
            try:
                rgb, label, mask, vessel = _load_sample(split_dir, stem)
            except Exception as e:
                print(f"  skip {stem}: {e}")
                continue

            # optional downscale large HRF for training memory
            h, w = rgb.shape[:2]
            if max_side and max(h, w) > max_side:
                scale = max_side / float(max(h, w))
                nw, nh = int(round(w * scale)), int(round(h * scale))
                rgb = np.array(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
                label = np.array(
                    Image.fromarray(label.astype(np.uint8)).resize((nw, nh), Image.NEAREST)
                )
                mask = np.array(
                    Image.fromarray(mask * 255).resize((nw, nh), Image.NEAREST)
                )
                mask = (mask > 127).astype(np.uint8)
                vessel = np.array(
                    Image.fromarray(vessel * 255).resize((nw, nh), Image.NEAREST)
                )
                vessel = (vessel > 127).astype(np.uint8)

            import cv2 as cv

            fov = mask if mask.any() else (_fov_mask(cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)) > 0).astype(
                np.uint8
            )
            vprob = _vessel_probability(rgb, (fov * 255).astype(np.uint8))
            feats = _features(rgb, vprob)

            # --- vessel samples ---
            v_pos = _sample_indices((vessel > 0) & (fov > 0), max_vessel_per_image, rng)
            v_neg = _sample_indices((vessel == 0) & (fov > 0), max_bg_per_image, rng)
            for y, x in v_pos:
                X_ves.append(feats[y, x])
                y_ves.append(1)
            for y, x in v_neg:
                X_ves.append(feats[y, x])
                y_ves.append(0)

            # --- A/V samples (only true vessels & labeled A/V/unc) ---
            for cls, n_take in (
                (ARTERY_CLASS, max_vessel_per_image // 2),
                (VEIN_CLASS, max_vessel_per_image // 2),
                (UNCERTAIN_CLASS, max_vessel_per_image // 5),
            ):
                pts = _sample_indices((label == cls) & (fov > 0), n_take, rng)
                for y, x in pts:
                    X_av.append(feats[y, x])
                    y_av.append(int(cls))

            print(f"  + {stem} RGB={rgb.shape[1]}x{rgb.shape[0]}")

    return (
        np.asarray(X_ves, dtype=np.float32),
        np.asarray(y_ves, dtype=np.int64),
        np.asarray(X_av, dtype=np.float32),
        np.asarray(y_av, dtype=np.int64),
    )


def _train_classifiers(X_ves, y_ves, X_av, y_av, seed: int = 42):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    print(f"[train] vessel samples={len(y_ves)} classes={np.bincount(y_ves)}")
    print(f"[train] av samples={len(y_av)} classes={np.unique(y_av, return_counts=True)}")

    ves_clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=20,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
        class_weight="balanced_subsample",
    )
    # scale not needed for RF but keep for future models
    ves_clf.fit(X_ves, y_ves)

    av_clf = RandomForestClassifier(
        n_estimators=140,
        max_depth=22,
        min_samples_leaf=3,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
        class_weight={
            UNCERTAIN_CLASS: 0.7,
            VEIN_CLASS: 1.25,
            ARTERY_CLASS: 1.25,
        },
    )
    av_clf.fit(X_av, y_av)
    return ves_clf, av_clf


def _dice(pred: np.ndarray, gt: np.ndarray, cls: int) -> float:
    p = pred == cls
    g = gt == cls
    inter = np.logical_and(p, g).sum()
    s = p.sum() + g.sum()
    return float(2 * inter / s) if s else 1.0


def evaluate_split(ves_clf, av_clf, split_dir: Path, max_side: Optional[int] = 1024) -> dict:
    from PIL import Image
    import cv2

    from .refine import refine_av_map

    metrics = []
    for stem in _list_samples(split_dir):
        rgb, label, mask, vessel_gt = _load_sample(split_dir, stem)
        h, w = rgb.shape[:2]
        if max_side and max(h, w) > max_side:
            scale = max_side / float(max(h, w))
            nw, nh = int(round(w * scale)), int(round(h * scale))
            rgb = np.array(Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR))
            label = np.array(
                Image.fromarray(label.astype(np.uint8)).resize((nw, nh), Image.NEAREST)
            )
            mask = np.array(
                Image.fromarray(mask * 255).resize((nw, nh), Image.NEAREST)
            )
            mask = (mask > 127).astype(np.uint8)

        fov = (mask * 255).astype(np.uint8) if mask.any() else _fov_mask(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        )
        vprob = _vessel_probability(rgb, fov)
        feats = _features(rgb, vprob)
        ys, xs = np.where(fov > 0 if fov.max() <= 1 else fov > 0)
        # fov may be 0/1 or 0/255
        if fov.max() > 1:
            ys, xs = np.where(fov > 0)
        else:
            ys, xs = np.where(fov > 0)

        X = feats[ys, xs]
        # vessel probability / threshold
        if hasattr(ves_clf, "predict_proba"):
            p_ves = ves_clf.predict_proba(X)
            # column for class 1
            classes = list(ves_clf.classes_)
            i1 = classes.index(1) if 1 in classes else -1
            ves_score = p_ves[:, i1] if i1 >= 0 else ves_clf.predict(X).astype(np.float32)
        else:
            ves_score = ves_clf.predict(X).astype(np.float32)

        # combine with frangi likelihood
        thr = 0.45
        is_ves = (ves_score >= thr) | (vprob[ys, xs] >= max(float(np.percentile(vprob[fov > 0], 90)), 0.05))
        class_map = np.zeros(rgb.shape[:2], dtype=np.int64)
        if is_ves.any():
            coords = np.column_stack([ys[is_ves], xs[is_ves]])
            Xv = feats[coords[:, 0], coords[:, 1]]
            if hasattr(av_clf, "predict_proba"):
                proba = av_clf.predict_proba(Xv)
                classes = list(av_clf.classes_)
                pred = np.zeros(len(Xv), dtype=np.int64)
                for i in range(len(Xv)):
                    scores = {int(c): float(proba[i, j]) for j, c in enumerate(classes)}
                    a = scores.get(ARTERY_CLASS, 0.0)
                    v = scores.get(VEIN_CLASS, 0.0)
                    u = scores.get(UNCERTAIN_CLASS, 0.0)
                    if max(a, v) >= u * 0.9 and max(a, v) >= 0.28:
                        pred[i] = ARTERY_CLASS if a >= v else VEIN_CLASS
                    elif u >= 0.4 and u > max(a, v):
                        pred[i] = UNCERTAIN_CLASS
                    else:
                        pred[i] = ARTERY_CLASS if a >= v else VEIN_CLASS
            else:
                pred = av_clf.predict(Xv)
            class_map[coords[:, 0], coords[:, 1]] = pred

        class_map = refine_av_map(class_map, rgb, vprob)

        ves_d = _dice(class_map > 0, label > 0, 1) if False else None
        # vessel dice
        pv = class_map > 0
        gv = label > 0
        inter = np.logical_and(pv, gv).sum()
        ves_dice = float(2 * inter / (pv.sum() + gv.sum() + 1e-9))
        metrics.append(
            {
                "stem": stem,
                "vessel_dice": ves_dice,
                "artery_dice": _dice(class_map, label, ARTERY_CLASS),
                "vein_dice": _dice(class_map, label, VEIN_CLASS),
                "uncertain_dice": _dice(class_map, label, UNCERTAIN_CLASS),
            }
        )
        print(
            f"  eval {stem}: V={ves_dice:.3f} A={metrics[-1]['artery_dice']:.3f} "
            f"Vein={metrics[-1]['vein_dice']:.3f}"
        )

    if not metrics:
        return {}
    out = {
        "n": len(metrics),
        "vessel_dice_mean": float(np.mean([m["vessel_dice"] for m in metrics])),
        "artery_dice_mean": float(np.mean([m["artery_dice"] for m in metrics])),
        "vein_dice_mean": float(np.mean([m["vein_dice"] for m in metrics])),
        "uncertain_dice_mean": float(np.mean([m["uncertain_dice"] for m in metrics])),
        "per_image": metrics,
    }
    return out


def save_model(ves_clf, av_clf, meta: dict, path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "version": 3,
        "type": "two_stage_av",
        "vessel_clf": ves_clf,
        "av_clf": av_clf,
        "meta": meta,
    }
    with open(path, "wb") as f:
        pickle.dump(blob, f)
    print(f"[train] saved {path} ({path.stat().st_size/1e6:.1f} MB)")
    return path


def train(
    datasets: Sequence[str] = ("DRIVE_AV",),
    include_hrf: bool = False,
    hrf_max_side: int = 768,
    seed: int = 42,
) -> Path:
    train_dirs: List[Path] = []
    test_dirs: List[Path] = []
    for name in datasets:
        tr = DEFAULT_DATA_ROOT / name / "training"
        te = DEFAULT_DATA_ROOT / name / "test"
        if tr.is_dir():
            train_dirs.append(tr)
        if te.is_dir():
            test_dirs.append(te)
    if not train_dirs:
        raise FileNotFoundError(
            f"No training dirs found under {DEFAULT_DATA_ROOT}. Expected e.g. data/DRIVE_AV/training"
        )

    max_side = None
    # If only DRIVE, full res; if include larger, cap
    for d in train_dirs:
        if "HRF" in str(d) or "LES" in str(d):
            max_side = hrf_max_side

    print("[train] collecting samples…")
    X_ves, y_ves, X_av, y_av = _collect_dataset(
        train_dirs,
        max_vessel_per_image=7000,
        max_bg_per_image=3000,
        seed=seed,
        max_side=max_side,
    )
    print("[train] fitting classifiers…")
    ves_clf, av_clf = _train_classifiers(X_ves, y_ves, X_av, y_av, seed=seed)

    metrics = {}
    for te in test_dirs:
        if "DRIVE" in str(te):
            print(f"[train] evaluating {te}…")
            metrics[str(te)] = evaluate_split(ves_clf, av_clf, te, max_side=None)
            print(
                f"[train] DRIVE test mean vessel={metrics[str(te)].get('vessel_dice_mean'):.3f} "
                f"artery={metrics[str(te)].get('artery_dice_mean'):.3f} "
                f"vein={metrics[str(te)].get('vein_dice_mean'):.3f}"
            )

    meta = {
        "datasets": list(datasets),
        "train_dirs": [str(d) for d in train_dirs],
        "metrics": metrics,
        "feature_version": 3,
    }
    # save metrics json
    import json

    METRICS_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return save_model(ves_clf, av_clf, meta, MODEL_PATH)


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Train A/V model from data/")
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["DRIVE_AV"],
        help="Dataset folder names under data/ (default: DRIVE_AV)",
    )
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args(argv)
    path = train(datasets=args.datasets, seed=args.seed)
    print("Done:", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
