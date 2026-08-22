"""
VC-Net single-image inference for artery/vein labeling.

Uses the original VC-Net model when a checkpoint is available.
Falls back to a classical demo pipeline when ALLOW_DEMO_FALLBACK=1
and no weights are found (keeps the full upload→view→download flow testable).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from . import config
from .colorize import class_map_to_rgb, overlay_on_fundus, rgb_to_pil


def _ensure_vcnet_path() -> None:
    root = str(config.VC_NET_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def _import_torch():
    import torch
    return torch


def resolve_device(prefer: str = "auto") -> str:
    try:
        torch = _import_torch()
        has_cuda = hasattr(torch, "cuda") and torch.cuda.is_available()
    except Exception:
        return "cpu"
    if prefer == "cpu":
        return "cpu"
    if prefer == "cuda":
        return "cuda" if has_cuda else "cpu"
    return "cuda" if has_cuda else "cpu"


def weights_available(path: Optional[Path] = None) -> bool:
    p = Path(path or config.WEIGHTS_PATH)
    return p.is_file() and p.stat().st_size > 0


class AVPredictor:
    """Load once, run many times (API-friendly)."""

    def __init__(
        self,
        weights_path: Optional[Path] = None,
        device: Optional[str] = None,
        allow_demo: Optional[bool] = None,
    ):
        self.weights_path = Path(weights_path or config.WEIGHTS_PATH)
        self.device_name = resolve_device(device or config.DEVICE)
        self.allow_demo = (
            config.ALLOW_DEMO_FALLBACK if allow_demo is None else allow_demo
        )
        self.mode = "demo"  # "vcnet" | "demo" | "label_guided"
        self.model = None
        self.torch = None
        self.num_class = config.NUM_CLASSES
        self.label_guided = None
        self._load()

    @property
    def device(self):
        if self.torch is None:
            return self.device_name
        return self.torch.device(self.device_name)

    def _load(self) -> None:
        if weights_available(self.weights_path):
            try:
                self._load_vcnet()
                self.mode = "vcnet"
                print(
                    f"[AVPredictor] VC-Net loaded from {self.weights_path} on {self.device_name}"
                )
                return
            except Exception as e:
                print(f"[AVPredictor] Failed to load VC-Net weights: {e}")
                if not self.allow_demo:
                    raise

        # Prefer label-guided classical model (trained on data/DRIVE_AV via train_drive)
        try:
            from .label_model import LabelGuidedPredictor, MODEL_PATH
            from .train_drive import train as train_drive_model

            if not MODEL_PATH.is_file():
                data_train = config.PROJECT_ROOT / "data" / "DRIVE_AV" / "training"
                if data_train.is_dir():
                    print("[AVPredictor] Training two-stage model on data/DRIVE_AV …")
                    train_drive_model(datasets=("DRIVE_AV",))
                else:
                    from .label_model import train_from_folders

                    img_dir = config.PROJECT_ROOT / "data" / "images"
                    lbl_dir = config.PROJECT_ROOT / "data" / "labels"
                    if img_dir.is_dir() and lbl_dir.is_dir() and any(lbl_dir.glob("*.png")):
                        print("[AVPredictor] Training fallback model from images/ + label/ …")
                        train_from_folders(img_dir, lbl_dir, MODEL_PATH)
            self.label_guided = LabelGuidedPredictor(MODEL_PATH)
            if self.label_guided.ready:
                self.mode = "label_guided"
                print("[AVPredictor] Label-guided A/V model ready (closer to your label/ style).")
                return
        except Exception as e:
            print(f"[AVPredictor] Label-guided model unavailable: {e}")

        if self.allow_demo:
            self.mode = "demo"
            print(
                "[AVPredictor] Classical DEMO mode. For best quality add "
                f"VC-Net weights at {self.weights_path}"
            )
        else:
            raise FileNotFoundError(
                f"Weights not found: {self.weights_path}. "
                "Train VC-Net or set VC_NET_WEIGHTS / place net_params_best.pkl in models/."
            )

    def _load_vcnet(self) -> None:
        torch = _import_torch()
        self.torch = torch
        ckpt = torch.load(str(self.weights_path), map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        state = {k.replace("module.", ""): v for k, v in state.items()}
        self.ckpt_meta = {
            k: ckpt.get(k)
            for k in ("epoch", "best_prec", "arch", "base", "num_class", "enhance", "metrics")
            if k in ckpt or True
        }
        # normalize enhance flag
        self.ckpt_meta["enhance"] = bool(ckpt.get("enhance", False))
        arch = ckpt.get("arch")
        # auto-detect lite from keys if flag missing
        if arch is None:
            keys = list(state.keys())
            if any(k.startswith("enc1.") for k in keys) or any(
                "enc1." in k for k in keys
            ):
                arch = "lite"
            else:
                arch = "full"

        if arch == "lite":
            from .vcnet_lite import VCNetLite

            base = int(ckpt.get("base", 32))
            ncls = int(ckpt.get("num_class", self.num_class))
            model = VCNetLite(in_ch=3, num_class=ncls, base=base)
            print(f"[AVPredictor] loading VCNetLite base={base}")
        else:
            _ensure_vcnet_path()
            try:
                from model.VC_Net import VC_Net as Net
            except ModuleNotFoundError as e:
                raise ModuleNotFoundError(
                    "This checkpoint looks like full Res2Net VC-Net, which needs "
                    "vendor/VC-Net-master (or set VC_NET_ROOT). "
                    "For the portable app use a VCNetLite checkpoint "
                    "(arch='lite', keys like enc1.*). "
                    f"Original error: {e}"
                ) from e

            model = Net(in_ch=3, out_ch=self.num_class, is_pretrained=False)
            print("[AVPredictor] loading full VC_Net (Res2Net)")

        model_state = model.state_dict()
        filtered = {
            k: v
            for k, v in state.items()
            if k in model_state and v.shape == model_state[k].shape
        }
        missing = set(model_state) - set(filtered)
        if missing and len(missing) > 5:
            print(f"[AVPredictor] warning: {len(missing)} missing keys")
        model_state.update(filtered)
        model.load_state_dict(model_state)
        model.to(self.device)
        model.eval()
        self.model = model
        self.arch = arch
        if "best_prec" in ckpt:
            print(
                f"[AVPredictor] checkpoint best_prec={ckpt.get('best_prec')} "
                f"epoch={ckpt.get('epoch')} arch={arch}"
            )

    # ------------------------------------------------------------------ preprocess
    @staticmethod
    def _load_rgb(path_or_img) -> Tuple[Image.Image, np.ndarray]:
        if isinstance(path_or_img, (str, Path)):
            img = Image.open(path_or_img).convert("RGB")
        elif isinstance(path_or_img, Image.Image):
            img = path_or_img.convert("RGB")
        else:
            raise TypeError("Expected path or PIL.Image")
        arr = np.asarray(img)
        return img, arr

    @staticmethod
    def _resize_long_side(img: Image.Image, max_side: int) -> Tuple[Image.Image, float]:
        w, h = img.size
        long = max(w, h)
        if long <= max_side:
            return img, 1.0
        scale = max_side / float(long)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        return img.resize((nw, nh), Image.BILINEAR), scale

    @staticmethod
    def _pad_to_multiple(img: Image.Image, p: int) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        from torchvision.transforms import functional as TF

        w, h = img.size
        pad_w = (p - w % p) % p
        pad_h = (p - h % p) % p
        left = pad_w // 2
        right = pad_w - left
        top = pad_h // 2
        bottom = pad_h - top
        if pad_w or pad_h:
            img = TF.pad(img, (left, top, right, bottom))
        return img, (left, top, right, bottom)

    @staticmethod
    def _unpad(arr: np.ndarray, pads: Tuple[int, int, int, int]) -> np.ndarray:
        left, top, right, bottom = pads
        h, w = arr.shape[:2]
        return arr[top : h - bottom if bottom else h, left : w - right if right else w]

    # ------------------------------------------------------------------ demo / label-guided
    def _predict_demo(self, rgb: np.ndarray) -> np.ndarray:
        if self.label_guided is not None and self.label_guided.ready:
            return self.label_guided.predict_class_map(rgb)
        try:
            from .demo_vessel import predict_demo_class_map
        except ImportError:
            from backend.demo_vessel import predict_demo_class_map  # type: ignore
        return predict_demo_class_map(rgb)

    # ------------------------------------------------------------------ VC-Net
    def _forward_full(self, tensor):
        """Return class_map, vessel_prob HxW, soft_probs CxHxW numpy."""
        assert self.model is not None
        with self.torch.no_grad():
            outputs, ves = self.model(tensor)
            probs = self.torch.softmax(outputs, dim=1)
            # vessel gate: mildly suppress false vessels (calibrated for VCNetLite)
            if ves is not None:
                v = ves.clamp(0, 1)
                bg_boost = self.torch.relu(0.25 - v) * 1.5
                probs = probs.clone()
                probs[:, 0:1] = probs[:, 0:1] + bg_boost
                probs = probs / probs.sum(dim=1, keepdim=True).clamp_min(1e-6)
            _, pred = self.torch.max(probs, dim=1)
        class_map = pred.squeeze(0).cpu().numpy()
        soft = probs.squeeze(0).cpu().numpy()
        vessel = ves.squeeze().detach().cpu().numpy() if ves is not None else None
        return class_map, vessel, soft

    def _forward_full_tta(self, tensor):
        """Average softmax over original + flips (better A/V on thin vessels)."""
        assert self.model is not None
        variants = [
            (tensor, lambda x: x),
            (self.torch.flip(tensor, dims=[3]), lambda x: np.flip(x, axis=-1).copy()),
            (self.torch.flip(tensor, dims=[2]), lambda x: np.flip(x, axis=-2).copy()),
            (
                self.torch.flip(tensor, dims=[2, 3]),
                lambda x: np.flip(np.flip(x, axis=-1), axis=-2).copy(),
            ),
        ]
        soft_acc = None
        ves_acc = None
        with self.torch.no_grad():
            for t, unflip in variants:
                outputs, ves = self.model(t)
                probs = self.torch.softmax(outputs, dim=1).cpu().numpy()[0]
                if ves is not None:
                    v = ves.cpu().numpy()[0, 0]
                    v = unflip(v)
                    ves_acc = v if ves_acc is None else ves_acc + v
                chans = [unflip(probs[c]) for c in range(probs.shape[0])]
                probs_u = np.stack(chans, 0)
                soft_acc = probs_u if soft_acc is None else soft_acc + probs_u
        soft = soft_acc / float(len(variants))
        vessel = ves_acc / float(len(variants)) if ves_acc is not None else None
        if vessel is not None:
            bg_boost = np.maximum(0.25 - vessel, 0.0) * 1.5
            soft = soft.copy()
            soft[0] = soft[0] + bg_boost
            soft = soft / np.clip(soft.sum(axis=0, keepdims=True), 1e-6, None)
        class_map = soft.argmax(axis=0).astype(np.int64)
        return class_map, vessel, soft

    def _forward_patches(self, tensor):
        """Sliding-window inference without VC-Net-master ``utils`` dependency.

        Large images (after MAX_SIDE resize) used to call ``utils.data_utils``,
        which lives only in the full research tree. This portable app implements
        the same overlap-average idea locally so ``models/net_params_best.pkl``
        works after a clean clone.
        """
        assert self.model is not None
        patch_size = config.PATCH_SIZE
        stride = config.PATCH_STRIDE
        _, _, oh, ow = tensor.shape

        # Pad so height/width allow an integer number of strides.
        def _pad_dim(n: int) -> int:
            if n <= patch_size:
                return patch_size - n
            rem = (n - patch_size) % stride
            return 0 if rem == 0 else stride - rem

        pad_h, pad_w = _pad_dim(oh), _pad_dim(ow)
        if pad_h or pad_w:
            img = self.torch.nn.functional.pad(tensor, (0, pad_w, 0, pad_h))
        else:
            img = tensor
        _, _, H, W = img.shape

        n_cls = self.num_class
        prob_sum = self.torch.zeros((1, n_cls, H, W), device=self.device)
        ves_sum = self.torch.zeros((1, 1, H, W), device=self.device)
        weight = self.torch.zeros((1, 1, H, W), device=self.device)

        ys = list(range(0, H - patch_size + 1, stride))
        xs = list(range(0, W - patch_size + 1, stride))
        if not ys:
            ys = [0]
        if not xs:
            xs = [0]

        with self.torch.no_grad():
            for y in ys:
                for x in xs:
                    patch = img[:, :, y : y + patch_size, x : x + patch_size]
                    out, ves = self.model(patch)
                    probs = self.torch.softmax(out, dim=1)
                    prob_sum[:, :, y : y + patch_size, x : x + patch_size] += probs
                    if ves is not None:
                        ves_sum[:, :, y : y + patch_size, x : x + patch_size] += ves
                    weight[:, :, y : y + patch_size, x : x + patch_size] += 1.0

        weight = weight.clamp_min(1e-6)
        recon = prob_sum / weight
        vessel_t = (ves_sum / weight)[:, 0]
        recon = recon[:, :, :oh, :ow]
        vessel_t = vessel_t[:, :oh, :ow]

        bg_boost = self.torch.relu(0.25 - vessel_t.clamp(0, 1)).unsqueeze(1) * 1.5
        recon = recon.clone()
        recon[:, 0:1] = recon[:, 0:1] + bg_boost
        recon = recon / recon.sum(dim=1, keepdim=True).clamp_min(1e-6)
        _, pred = self.torch.max(recon, dim=1)
        return (
            pred.squeeze(0).cpu().numpy(),
            vessel_t.squeeze(0).cpu().numpy(),
            recon.squeeze(0).cpu().numpy(),
        )

    def predict_class_map(
        self, image: Image.Image | Path | str
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        pil, rgb_orig = self._load_rgb(image)
        work, scale = self._resize_long_side(pil, config.MAX_SIDE)
        work_rgb = np.asarray(work)

        if self.mode == "demo" or self.mode == "label_guided":
            class_map = self._predict_demo(work_rgb)
            meta = {
                "mode": self.mode,
                "device": self.device_name,
                "scale": scale,
                "size": list(work.size),
                "original_size": list(pil.size),
            }
            return class_map, work_rgb, meta

        from torchvision import transforms

        # CLAHE only when weights were trained with enhance (avoids domain shift)
        use_enhance = getattr(self, "train_enhance", False) or (
            hasattr(self, "ckpt_meta") and self.ckpt_meta.get("enhance")
        )
        if use_enhance:
            try:
                from .preprocess import pil_enhance

                work_in = pil_enhance(work)
            except Exception:
                work_in = work
        else:
            work_in = work

        padded, pads = self._pad_to_multiple(work_in, config.PAD_MULTIPLE)
        tensor = transforms.ToTensor()(padded).unsqueeze(0).to(self.device)
        h, w = tensor.shape[2], tensor.shape[3]
        use_patches = max(h, w) > config.PATCH_SIZE + 64

        if use_patches:
            class_map, vessel_prob, soft = self._forward_patches(tensor)
        else:
            # simple test-time augmentation (H/V flip average)
            class_map, vessel_prob, soft = self._forward_full_tta(tensor)

        class_map = self._unpad(class_map, pads)
        th, tw = work_rgb.shape[:2]
        class_map = class_map[:th, :tw]
        if vessel_prob is not None:
            vessel_prob = self._unpad(vessel_prob, pads)[:th, :tw]
        if soft is not None:
            soft = np.stack(
                [self._unpad(soft[c], pads)[:th, :tw] for c in range(soft.shape[0])],
                axis=0,
            )

        try:
            from .refine import refine_av_map

            class_map = refine_av_map(
                class_map, work_rgb, vessel_prob=vessel_prob, soft_probs=soft
            )
        except Exception as e:
            print(f"[AVPredictor] refine skipped: {e}")

        meta = {
            "mode": "vcnet",
            "device": self.device_name,
            "scale": scale,
            "size": list(work.size),
            "original_size": list(pil.size),
            "patched": use_patches,
            "weights": str(self.weights_path),
            "arch": getattr(self, "arch", "unknown"),
            "enhance": bool(use_enhance),
        }
        return class_map, work_rgb, meta

    def predict_label_images(
        self, image: Image.Image | Path | str
    ) -> Tuple[Image.Image, Image.Image, Image.Image, dict, np.ndarray, np.ndarray]:
        class_map, rgb, meta = self.predict_class_map(image)
        label_rgb = class_map_to_rgb(class_map)
        overlay = overlay_on_fundus(rgb, label_rgb)
        return (
            rgb_to_pil(rgb),
            rgb_to_pil(label_rgb),
            rgb_to_pil(overlay),
            meta,
            class_map,
            rgb,
        )


_predictor: Optional[AVPredictor] = None


def get_predictor() -> AVPredictor:
    global _predictor
    if _predictor is None:
        _predictor = AVPredictor()
    return _predictor


def reset_predictor() -> None:
    global _predictor
    _predictor = None
