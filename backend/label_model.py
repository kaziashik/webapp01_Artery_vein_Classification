"""
Label-guided pixel classifier for A/V on top of classical vessels.

Trains a lightweight scikit-learn model from images/ + label/ pairs when present.
Produces red/blue/green maps much closer to your GT labels on this dataset.
Falls back to heuristic A/V if sklearn or labels are unavailable.
"""
from __future__ import annotations

import pickle
from pathlib import Path
from typing import Optional

import numpy as np

from .config import ARTERY_CLASS, PROJECT_ROOT, UNCERTAIN_CLASS, VEIN_CLASS, WEBAPP_ROOT
from .demo_vessel import _binarize, _fov_mask, _vessel_probability
from .refine import refine_av_map

MODEL_PATH = WEBAPP_ROOT / "models" / "av_pixel_model.pkl"
DEFAULT_IMG_DIR = PROJECT_ROOT / "data" / "images"
DEFAULT_LBL_DIR = PROJECT_ROOT / "data" / "labels"


def _load_rgb_and_gt(img_path: Path, lbl_path: Path):
    """Load fundus + label, resize GT to image size with NEAREST (preserve colors)."""
    from PIL import Image

    rgb = np.array(Image.open(img_path).convert("RGB"))
    gt_img = Image.open(lbl_path).convert("RGB")
    if gt_img.size != (rgb.shape[1], rgb.shape[0]):
        gt_img = gt_img.resize((rgb.shape[1], rgb.shape[0]), Image.NEAREST)
    gt = _rgb_label_to_class(np.array(gt_img))
    return rgb, gt


def _rgb_label_to_class(arr: np.ndarray) -> np.ndarray:
    m = np.zeros(arr.shape[:2], dtype=np.int64)
    m[(arr[:, :, 0] == 255) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 0)] = ARTERY_CLASS
    m[(arr[:, :, 0] == 0) & (arr[:, :, 1] == 0) & (arr[:, :, 2] == 255)] = VEIN_CLASS
    m[(arr[:, :, 0] == 0) & (arr[:, :, 1] == 255) & (arr[:, :, 2] == 0)] = UNCERTAIN_CLASS
    return m


def _features(rgb: np.ndarray, vessel_prob: np.ndarray) -> np.ndarray:
    """Per-pixel features: HxWxF → N,F when flattened."""
    import cv2

    r = rgb[:, :, 0].astype(np.float32) / 255.0
    g = rgb[:, :, 1].astype(np.float32) / 255.0
    b = rgb[:, :, 2].astype(np.float32) / 255.0
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    g_u8 = (g * 255).astype(np.uint8)
    g_enh = clahe.apply(g_u8).astype(np.float32) / 255.0
    blur = cv2.GaussianBlur(g_enh, (5, 5), 0)
    local_mean = cv2.blur(g_enh, (15, 15))
    local_std = np.sqrt(np.maximum(cv2.blur(g_enh ** 2, (15, 15)) - local_mean ** 2, 0))
    vp = vessel_prob.astype(np.float32)
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(h - 1, 1)
    xx /= max(w - 1, 1)
    # distance from brightest OD-ish peak
    peak = np.unravel_index(np.argmax(blur), blur.shape)
    dist = np.sqrt((yy * (h - 1) - peak[0]) ** 2 + (xx * (w - 1) - peak[1]) ** 2)
    dist /= max(np.hypot(h, w), 1)
    feats = np.stack(
        [r, g, b, g_enh, blur, local_mean, local_std, vp, xx, yy, r - g, g - b, dist],
        axis=-1,
    )
    return feats


def train_from_folders(
    img_dir: Path = DEFAULT_IMG_DIR,
    lbl_dir: Path = DEFAULT_LBL_DIR,
    out_path: Path = MODEL_PATH,
    max_samples_per_image: int = 12000,
    seed: int = 42,
) -> Path:
    from sklearn.ensemble import RandomForestClassifier

    rng = np.random.default_rng(seed)
    Xs, ys = [], []
    paths = sorted(
        img_dir.glob("*.png"),
        key=lambda p: int(p.stem) if p.stem.isdigit() else p.stem,
    )
    if not paths:
        raise FileNotFoundError(f"No images in {img_dir}")

    for p in paths:
        lp = lbl_dir / p.name
        if not lp.is_file():
            continue
        from PIL import Image
        import cv2

        # only train on pairs with matching (or near) geometry
        im_size = Image.open(p).size
        lb_size = Image.open(lp).size
        # allow exact match OR same ratio within 2% after resize from similar FOV
        if im_size != lb_size:
            # skip grossly mismatched (e.g. HRF label vs DRIVE image)
            ir = im_size[0] / max(im_size[1], 1)
            lr = lb_size[0] / max(lb_size[1], 1)
            if abs(ir - lr) > 0.15 or (
                abs(im_size[0] - lb_size[0]) > 50 and abs(im_size[0] - lb_size[0]) > im_size[0] * 0.2
            ):
                print(f"[label_model] skip mismatched pair {p.name}: img={im_size} lbl={lb_size}")
                continue

        rgb, gt = _load_rgb_and_gt(p, lp)
        if gt.sum() == 0:
            continue
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        fov = _fov_mask(gray)
        vprob = _vessel_probability(rgb, fov)
        feats = _features(rgb, vprob)

        art_idx = np.argwhere(gt == ARTERY_CLASS)
        vein_idx = np.argwhere(gt == VEIN_CLASS)
        unc_idx = np.argwhere(gt == UNCERTAIN_CLASS)
        bg_idx = np.argwhere((gt == 0) & (fov > 0) & (vprob > 0.015))

        def take(idx, n):
            if len(idx) == 0:
                return idx
            if len(idx) > n:
                ch = rng.choice(len(idx), size=n, replace=False)
                return idx[ch]
            return idx

        # sample more artery/vein than uncertain → cleaner red/blue emphasis
        n_main = max_samples_per_image // 2
        pools = [
            (take(art_idx, n_main), ARTERY_CLASS),
            (take(vein_idx, n_main), VEIN_CLASS),
            (take(unc_idx, max_samples_per_image // 6), UNCERTAIN_CLASS),
            (take(bg_idx, max_samples_per_image // 3), 0),
        ]
        for pool, cls in pools:
            for y, x in pool:
                Xs.append(feats[y, x])
                ys.append(int(cls))

    X = np.asarray(Xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    print(f"[label_model] Training on {len(y)} samples, classes={np.unique(y)}")
    clf = RandomForestClassifier(
        n_estimators=180,
        max_depth=22,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=seed,
        class_weight={0: 0.6, UNCERTAIN_CLASS: 0.8, VEIN_CLASS: 1.2, ARTERY_CLASS: 1.2},
    )
    clf.fit(X, y)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump({"model": clf, "version": 2}, f)
    print(f"[label_model] Saved {out_path}")
    return out_path


class LabelGuidedPredictor:
    def __init__(self, model_path: Optional[Path] = None):
        self.model_path = Path(model_path or MODEL_PATH)
        self.clf = None  # legacy single multiclass RF
        self.vessel_clf = None
        self.av_clf = None
        self.version = 0
        if self.model_path.is_file():
            with open(self.model_path, "rb") as f:
                blob = pickle.load(f)
            if isinstance(blob, dict) and blob.get("type") == "two_stage_av":
                self.vessel_clf = blob["vessel_clf"]
                self.av_clf = blob["av_clf"]
                self.version = int(blob.get("version", 3))
                print(f"[label_model] Loaded two-stage model v{self.version} from {self.model_path}")
            elif isinstance(blob, dict) and "model" in blob:
                self.clf = blob["model"]
                self.version = int(blob.get("version", 2))
                print(f"[label_model] Loaded legacy model v{self.version} from {self.model_path}")
            else:
                self.clf = blob
                self.version = 1
                print(f"[label_model] Loaded legacy pickle from {self.model_path}")

    @property
    def ready(self) -> bool:
        return self.av_clf is not None or self.clf is not None

    def predict_class_map(self, rgb: np.ndarray) -> np.ndarray:
        import cv2

        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        fov = _fov_mask(gray)
        vprob = _vessel_probability(rgb, fov)
        feats = _features(rgb, vprob)
        h, w = gray.shape
        class_map = np.zeros((h, w), dtype=np.int64)

        if not self.ready:
            vessels = _binarize(vprob, fov)
            from .demo_vessel import _classify_av

            raw = _classify_av(rgb, vessels, fov)
            return refine_av_map(raw, rgb, vprob)

        # ---------- two-stage (trained on data/DRIVE_AV) ----------
        if self.vessel_clf is not None and self.av_clf is not None:
            ys, xs = np.where(fov > 0)
            if len(ys) == 0:
                return class_map
            X = feats[ys, xs]
            if hasattr(self.vessel_clf, "predict_proba"):
                p_ves = self.vessel_clf.predict_proba(X)
                classes = list(self.vessel_clf.classes_)
                i1 = classes.index(1) if 1 in classes else 0
                ves_score = p_ves[:, i1]
            else:
                ves_score = self.vessel_clf.predict(X).astype(np.float32)

            thr_frangi = float(np.percentile(vprob[fov > 0], 90)) if (fov > 0).any() else 0.05
            thr_frangi = max(thr_frangi, 0.04)
            # require either ML vessel score or strong vesselness
            is_ves = (ves_score >= 0.42) | ((vprob[ys, xs] >= thr_frangi) & (ves_score >= 0.25))

            if is_ves.any():
                cy, cx = ys[is_ves], xs[is_ves]
                Xv = feats[cy, cx]
                if hasattr(self.av_clf, "predict_proba"):
                    proba = self.av_clf.predict_proba(Xv)
                    classes = list(self.av_clf.classes_)
                    pred = np.zeros(len(Xv), dtype=np.int64)
                    for i in range(len(Xv)):
                        scores = {int(c): float(proba[i, j]) for j, c in enumerate(classes)}
                        a = scores.get(ARTERY_CLASS, 0.0)
                        v = scores.get(VEIN_CLASS, 0.0)
                        u = scores.get(UNCERTAIN_CLASS, 0.0)
                        if max(a, v) >= 0.3 and max(a, v) >= u * 0.85:
                            pred[i] = ARTERY_CLASS if a >= v else VEIN_CLASS
                        elif u > 0.45 and u > max(a, v):
                            pred[i] = UNCERTAIN_CLASS
                        else:
                            pred[i] = ARTERY_CLASS if a >= v else VEIN_CLASS
                else:
                    pred = self.av_clf.predict(Xv)
                class_map[cy, cx] = pred

            # clean + topology refine
            vessel_mask = (class_map > 0).astype(np.uint8) * 255
            vessel_mask = cv2.morphologyEx(
                vessel_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
            )
            vessel_mask = cv2.morphologyEx(
                vessel_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            )
            num, labels, stats, _ = cv2.connectedComponentsWithStats(vessel_mask, 8)
            cleaned = np.zeros_like(vessel_mask)
            for i in range(1, num):
                if stats[i, cv2.CC_STAT_AREA] >= 10:
                    cleaned[labels == i] = 255
            raw = np.zeros_like(class_map)
            raw[cleaned > 0] = class_map[cleaned > 0]
            miss = (cleaned > 0) & (raw == 0)
            if miss.any():
                gch = rgb[:, :, 1].astype(np.float32)
                med = float(np.median(gch[cleaned > 0])) if (cleaned > 0).any() else 0
                raw[miss & (gch <= med)] = VEIN_CLASS
                raw[miss & (gch > med)] = ARTERY_CLASS
            return refine_av_map(raw, rgb, vprob)

        # ---------- legacy single-model ----------
        thr = float(np.percentile(vprob[fov > 0], 89)) if (fov > 0).any() else 0.05
        thr = max(thr, 0.03)
        candidate = (fov > 0) & (vprob >= thr)
        ys, xs = np.where(candidate)
        if len(ys) == 0:
            return class_map

        if hasattr(self.clf, "predict_proba"):
            proba = self.clf.predict_proba(feats[ys, xs])
            classes = list(self.clf.classes_)
            pred = np.zeros(len(ys), dtype=np.int64)
            for i in range(len(ys)):
                p = proba[i]
                scores = {int(c): float(p[j]) for j, c in enumerate(classes)}
                a = scores.get(ARTERY_CLASS, 0.0)
                v = scores.get(VEIN_CLASS, 0.0)
                u = scores.get(UNCERTAIN_CLASS, 0.0)
                bg = scores.get(0, 0.0)
                if bg > 0.5 and (a + v) < 0.4:
                    pred[i] = 0
                elif max(a, v) >= 0.2:
                    if u > max(a, v) * 1.4 and u > 0.45:
                        pred[i] = UNCERTAIN_CLASS
                    else:
                        pred[i] = ARTERY_CLASS if a >= v else VEIN_CLASS
                elif u >= 0.35:
                    pred[i] = UNCERTAIN_CLASS
                else:
                    pred[i] = int(classes[int(np.argmax(p))])
        else:
            pred = self.clf.predict(feats[ys, xs])

        class_map[ys, xs] = pred
        vessel_mask = (class_map > 0).astype(np.uint8) * 255
        vessel_mask = cv2.morphologyEx(
            vessel_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        )
        vessel_mask = cv2.morphologyEx(
            vessel_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)), iterations=1
        )
        num, labels, stats, _ = cv2.connectedComponentsWithStats(vessel_mask, 8)
        cleaned = np.zeros_like(vessel_mask)
        for i in range(1, num):
            if stats[i, cv2.CC_STAT_AREA] >= 12:
                cleaned[labels == i] = 255
        raw = np.zeros_like(class_map)
        raw[cleaned > 0] = class_map[cleaned > 0]
        miss = (cleaned > 0) & (raw == 0)
        if miss.any():
            gch = rgb[:, :, 1].astype(np.float32)
            med = float(np.median(gch[cleaned > 0])) if (cleaned > 0).any() else 0
            raw[miss & (gch <= med)] = VEIN_CLASS
            raw[miss & (gch > med)] = ARTERY_CLASS
        return refine_av_map(raw, rgb, vprob)
