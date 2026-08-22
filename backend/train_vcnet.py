"""
Device-agnostic VC-Net training on DRIVE_AV (CPU or CUDA).

Based on yiyg510/VC-Net (main.py + data_flow) with:
  - auto device (no hard-coded .cuda())
  - optional class-weighted CE + Dice on vessel classes
  - safe Random crop when H/W slightly > patch
  - saves net_params_best.pkl to models/ for AVPredictor

Usage (from this project folder):
  python -m backend.train_vcnet --epochs 40 --batch-size 1
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
from torchvision import transforms
import torchvision.transforms.functional as TF

_THIS = Path(__file__).resolve()
_WEBAPP = _THIS.parent.parent
_PROJECT = _WEBAPP
_VCNET = Path(os.environ.get("VC_NET_ROOT", str(_WEBAPP / "vendor" / "VC-Net-master")))

if str(_WEBAPP) not in sys.path:
    sys.path.insert(0, str(_WEBAPP))
if str(_VCNET) not in sys.path:
    sys.path.insert(0, str(_VCNET))

from backend import config  # noqa: E402


# ---------------------------------------------------------------------------
# Dataset (DRIVE_AV folder layout: images / label / mask / vessel)
# ---------------------------------------------------------------------------
class DriveAVDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        patch_size: int = 512,
        is_train: bool = True,
        pad_multiple: int = 32,
        enhance: bool = True,
    ):
        self.images_dir = Path(images_dir)
        self.patch_size = patch_size
        self.is_train = is_train
        self.pad_multiple = pad_multiple
        self.enhance = enhance
        names = sorted(
            [
                p.name
                for p in self.images_dir.iterdir()
                if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
            ]
        )
        if not names:
            raise FileNotFoundError(f"No images in {self.images_dir}")
        self.names = names

    @staticmethod
    def decomposition_av(label_av) -> np.ndarray:
        """RGB expert label → class map (VC-Net convention).

        Fixed vs upstream bug: original `utils.data_utils.decomposition_av`
        zeroed all pixels with R==G, which wipes pure blue veins (0,0,255).
        We only clear true greyscale (R==G==B) non-primary labels.
        """
        label_av = np.asarray(label_av)
        r = label_av[:, :, 0]
        g = label_av[:, :, 1]
        b = label_av[:, :, 2]
        label = np.zeros(r.shape, dtype=np.int64)
        # pure primary colours (DRIVE_AV / paper style)
        label[b == 255] = 2  # vein
        label[r == 255] = 3  # artery (overwrite if both — rare)
        label[g == 255] = 1  # uncertain / OD / crossing
        # clear greyscale junk (not pure R/G/B primaries)
        grey = (r == g) & (g == b)
        label[grey] = 0
        return label

    def __len__(self) -> int:
        return len(self.names)

    def _load_quad(self, name: str):
        img = Image.open(self.images_dir / name).convert("RGB")
        label = Image.open(
            self.images_dir.parent / "label" / name
        ).convert("RGB")
        mask = Image.open(self.images_dir.parent / "mask" / name).convert("L")
        vessel = Image.open(self.images_dir.parent / "vessel" / name).convert("L")
        return img, label, mask, vessel

    def _safe_crop(
        self, img: Image.Image, label: Image.Image, mask: Image.Image, vessel: Image.Image
    ):
        ps = self.patch_size
        # random rotation helps A/V continuity learning
        angle = random.uniform(-35, 35) if self.is_train else 0.0
        if angle != 0:
            img = img.rotate(angle, resample=Image.BILINEAR)
            label = label.rotate(angle, resample=Image.NEAREST)
            mask = mask.rotate(angle, resample=Image.NEAREST)
            vessel = vessel.rotate(angle, resample=Image.NEAREST)

        w, h = img.size
        if w < ps or h < ps:
            pad_w = max(0, ps - w)
            pad_h = max(0, ps - h)
            img = TF.pad(img, (0, 0, pad_w, pad_h))
            label = TF.pad(label, (0, 0, pad_w, pad_h))
            mask = TF.pad(mask, (0, 0, pad_w, pad_h))
            vessel = TF.pad(vessel, (0, 0, pad_w, pad_h))
            w, h = img.size

        # prefer patches that contain both artery (red) and vein (blue)
        best = None
        best_score = -1.0
        lab_np = np.asarray(label)
        tries = 8 if self.is_train else 1
        for _ in range(tries):
            x1 = random.randint(0, max(0, w - ps))
            y1 = random.randint(0, max(0, h - ps))
            crop = lab_np[y1 : y1 + ps, x1 : x1 + ps]
            r, g, b = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
            n_a = int(((r == 255) & (g == 0) & (b == 0)).sum())
            n_v = int(((b == 255) & (r == 0) & (g == 0)).sum())
            score = min(n_a, n_v) + 0.05 * (n_a + n_v)
            if score > best_score:
                best_score = score
                best = (x1, y1)
        x1, y1 = best if best is not None else (0, 0)
        box = (x1, y1, x1 + ps, y1 + ps)
        return (
            img.crop(box),
            label.crop(box),
            mask.crop(box),
            vessel.crop(box),
        )

    def _pad_test(self, img, label, mask, vessel):
        p = self.pad_multiple
        w, h = img.size
        w_ = w % p
        if w_ > 0:
            left = (p - w_) // 2
            right = p - w_ - left
            img = TF.pad(img, (left, 0, right, 0))
            label = TF.pad(label, (left, 0, right, 0))
            mask = TF.pad(mask, (left, 0, right, 0))
            vessel = TF.pad(vessel, (left, 0, right, 0))
        h_ = img.size[1] % p
        if h_ > 0:
            top = (p - h_) // 2
            bottom = p - h_ - top
            img = TF.pad(img, (0, top, 0, bottom))
            label = TF.pad(label, (0, top, 0, bottom))
            mask = TF.pad(mask, (0, top, 0, bottom))
            vessel = TF.pad(vessel, (0, top, 0, bottom))
        return img, label, mask, vessel

    def __getitem__(self, index: int):
        name = self.names[index]
        img, label, mask, vessel = self._load_quad(name)

        if self.is_train:
            if random.random() < 0.5:
                img = TF.hflip(img)
                label = TF.hflip(label)
                mask = TF.hflip(mask)
                vessel = TF.hflip(vessel)
            if random.random() < 0.5:
                img = TF.vflip(img)
                label = TF.vflip(label)
                mask = TF.vflip(mask)
                vessel = TF.vflip(vessel)
            img, label, mask, vessel = self._safe_crop(img, label, mask, vessel)
            img = transforms.ColorJitter(0.18, 0.18, 0.12, 0.04)(img)
        else:
            img, label, mask, vessel = self._pad_test(img, label, mask, vessel)

        if self.enhance:
            from backend.preprocess import pil_enhance

            img = pil_enhance(img)

        y_av = self.decomposition_av(label)
        y_v = np.asarray(vessel)
        y_v = (y_v > 0).astype(np.float32)

        img_t = transforms.ToTensor()(img)
        mask_t = transforms.ToTensor()(mask)
        mask_t = (mask_t > 0.5).float().squeeze(0)

        return (
            img_t,
            torch.as_tensor(y_av, dtype=torch.long),
            torch.as_tensor(y_v, dtype=torch.float32),
            mask_t,
            name,
        )


# ---------------------------------------------------------------------------
# Losses (paper: 0.6 CE_AV + 0.4 BCE_vessel) + Dice boost for cleaner A/V
# ---------------------------------------------------------------------------
def soft_dice_multiclass(
    logits: torch.Tensor, target: torch.Tensor, classes: Tuple[int, ...], eps: float = 1e-6
) -> torch.Tensor:
    """Mean Dice over selected class indices (one-hot soft)."""
    probs = F.softmax(logits, dim=1)
    loss = 0.0
    for c in classes:
        p = probs[:, c]
        t = (target == c).float()
        inter = (p * t).sum()
        den = p.sum() + t.sum()
        loss = loss + (1.0 - (2 * inter + eps) / (den + eps))
    return loss / max(1, len(classes))


def build_class_weights(device: torch.device) -> torch.Tensor:
    # bg ≪ uncertain ∼ artery/vein; suppresses salt-and-pepper background
    w = torch.tensor([0.25, 1.5, 2.0, 2.0], dtype=torch.float32, device=device)
    return w


# ---------------------------------------------------------------------------
# Train / validate
# ---------------------------------------------------------------------------
def resolve_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if prefer == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def find_drive_root() -> Path:
    for p in (
        _PROJECT / "data" / "DRIVE_AV",
        _VCNET / "data" / "DRIVE_AV",
    ):
        if (p / "training" / "images").is_dir():
            return p
    raise FileNotFoundError("DRIVE_AV not found under data/")


def try_load_pretrained_flag() -> bool:
    local = _VCNET / "model" / "res2net" / "res2net50_26w_4s-06e79181.pth"
    if local.is_file() and local.stat().st_size > 1_000_000:
        # res2net50() loads relative path; must chdir to VC-Net root when constructing
        return True
    return False


@torch.no_grad()
def validate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    v_a: Tuple[int, int] = (2, 3),
) -> Dict[str, float]:
    from utils.metrics import metrics_test_drive_all

    model.eval()
    F1AV: List = []
    BA_AV: List = []
    Dice_V: List = []
    AUC: List = []

    for batch in loader:
        image, label_av, label_v, mask, _name = batch
        image = image.to(device)
        outputs, ves = model(image)
        outputs = torch.softmax(outputs, 1)
        _, predict_av = torch.max(outputs.cpu().data, 1)

        # crop prediction/label to common FOV size if padded mismatch is rare
        h = min(predict_av.shape[-2], label_av.shape[-2], mask.shape[-2])
        w = min(predict_av.shape[-1], label_av.shape[-1], mask.shape[-1])
        predict_av = predict_av[..., :h, :w]
        label_av = label_av[..., :h, :w]
        mask = mask[..., :h, :w]
        ves = ves.cpu()[..., :h, :w]
        label_v = label_v[..., :h, :w]

        try:
            _, f1av, seav, spav, bacc, se, sp, acc, auc, f1 = metrics_test_drive_all(
                predict_av.squeeze(0),
                label_av.squeeze(0),
                ves.squeeze(),
                label_v.squeeze(0),
                mask.squeeze(0),
                list(v_a),
            )
            F1AV.append(f1av)
            BA_AV.append(bacc)
            Dice_V.append(f1)
            AUC.append(auc)
        except Exception as e:
            print(f"[val] metric skip: {e}")

    if not F1AV:
        return {"Dice_v": 0.0, "Dice_a": 0.0, "BA_AV": 0.0, "Dice_V": 0.0, "AUC": 0.0}

    stack = np.stack(F1AV)
    return {
        "Dice_v": float(np.mean(stack[:, 0])),
        "Dice_a": float(np.mean(stack[:, 1])),
        "BA_AV": float(np.mean(BA_AV)),
        "Dice_V": float(np.mean(Dice_V)),
        "AUC": float(np.mean(AUC)),
    }


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ce: nn.Module,
    device: torch.device,
    epoch: int,
    max_epochs: int,
    base_lr: float,
    n_samples: int,
    batch_size: int,
    dice_w: float = 0.3,
) -> float:
    model.train()
    losses: List[float] = []
    steps_per_epoch = max(1, n_samples / max(1, batch_size))
    max_iters = max_epochs * steps_per_epoch

    for step, batch in enumerate(loader):
        image, label_av, label_v, mask, _name = batch
        image = image.to(device)
        label_av = label_av.to(device)
        label_v = label_v.to(device)
        mask = mask.to(device)

        # poly LR (paper utils)
        cur = epoch * steps_per_epoch + step
        lr = base_lr * ((1.0 - float(cur) / max_iters) ** 0.9)
        optimizer.param_groups[0]["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        outputs, vessel = model(image)

        # --- vessel BCE (paper criterion1) ---
        loss_v = F.binary_cross_entropy(
            vessel.squeeze(1).clamp(1e-6, 1 - 1e-6), label_v, reduction="none"
        )
        loss_v = (loss_v * mask).sum() / (mask.sum() + 1e-6)

        # --- AV CE (paper 0.6 weight): vessel-focused, balanced A/V ---
        logp = F.log_softmax(outputs, dim=1)
        # bg low; unc medium; vein/artery EQUAL high (prevent all-red collapse)
        cw = torch.tensor([0.20, 1.4, 3.8, 3.8], device=device, dtype=logp.dtype)
        gather = logp.gather(1, label_av.unsqueeze(1)).squeeze(1)
        px_w = cw[label_av.clamp(0, 3)]
        vessel_px = (label_v > 0.5) | (label_av > 0)
        px_w = px_w * mask
        px_w = px_w * torch.where(
            vessel_px, torch.ones_like(px_w), torch.full_like(px_w, 0.08)
        )
        # hard-mine uncertain / crossing labels a bit more
        px_w = px_w * torch.where(
            label_av == 1, torch.full_like(px_w, 1.3), torch.ones_like(px_w)
        )
        loss_av = -(gather * px_w).sum() / (px_w.sum() + 1e-6)

        # Dice for vessel classes + thin structure (artery, vein, uncertain)
        loss_dice = soft_dice_multiclass(outputs, label_av, classes=(1, 2, 3))
        av_only = vessel_px & (label_av >= 2)
        if av_only.any():
            probs = F.softmax(outputs, dim=1)
            for cls in (2, 3):
                msel = av_only & (label_av == cls)
                if msel.any():
                    p = probs[:, cls][msel]
                    loss_dice = loss_dice + (1.0 - p.mean()) * 0.20
            # penalize class collapse (entropy of mean A vs V)
            mean_a = probs[:, 3][av_only].mean()
            mean_v = probs[:, 2][av_only].mean()
            # want both non-zero
            bal = (mean_a - mean_v).abs()
            loss_dice = loss_dice + 0.10 * bal

        # paper mix: 0.6 AV + 0.4 vessel, plus Dice (our addition for quality)
        loss = 0.55 * loss_av + 0.30 * loss_v + 0.40 * loss_dice
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        losses.append(float(loss.item()))

    return float(np.mean(losses)) if losses else 0.0


def save_checkpoint(
    path: Path,
    model: nn.Module,
    epoch: int,
    best_prec: float,
    metrics: Optional[Dict[str, float]] = None,
    arch: str = "lite",
    base: int = 32,
    num_class: int = 4,
    enhance: bool = False,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "best_prec": best_prec,
            "metrics": metrics or {},
            "arch": arch,
            "base": base,
            "num_class": num_class,
            "enhance": enhance,
        },
        str(path),
    )


def build_model(
    arch: str,
    num_class: int,
    pretrained: bool,
    device: torch.device,
    base: int = 32,
) -> nn.Module:
    if arch == "lite":
        from backend.vcnet_lite import VCNetLite

        print(f"[train_vcnet] architecture=VCNetLite base={base}")
        return VCNetLite(in_ch=3, num_class=num_class, base=base).to(device)

    # Full Res2Net VC-Net (paper) — needs GPU for realistic training time
    import os

    cwd = Path.cwd()
    try:
        os.chdir(str(_VCNET))
        from model.VC_Net import VC_Net

        try:
            model = VC_Net(in_ch=3, out_ch=num_class, is_pretrained=pretrained)
        except Exception as e:
            print(f"[train_vcnet] pretrained load failed ({e}); using random init")
            model = VC_Net(in_ch=3, out_ch=num_class, is_pretrained=False)
    finally:
        os.chdir(str(cwd))
    print("[train_vcnet] architecture=VC_Net (Res2Net)")
    return model.to(device)


def run_train(args: argparse.Namespace) -> Path:
    device = resolve_device(args.device)
    print(f"[train_vcnet] device={device} torch={torch.__version__}")

    drive = Path(args.data) if args.data else find_drive_root()
    train_img = drive / "training" / "images"
    test_img = drive / "test" / "images"
    print(f"[train_vcnet] data={drive}")

    train_ds = DriveAVDataset(
        train_img,
        patch_size=args.patch_size,
        is_train=True,
        enhance=not args.no_enhance,
    )
    test_ds = DriveAVDataset(
        test_img,
        patch_size=args.patch_size,
        is_train=False,
        enhance=not args.no_enhance,
    )
    # optional extra training folders (HRF_AV, LES_AV)
    train_sets = [train_ds]
    if getattr(args, "extra_data", None):
        for extra in args.extra_data:
            ep = Path(extra)
            eimg = ep / "training" / "images" if (ep / "training" / "images").is_dir() else ep
            if eimg.is_dir():
                eds = DriveAVDataset(
                    eimg,
                    patch_size=args.patch_size,
                    is_train=True,
                    enhance=not args.no_enhance,
                )
                train_sets.append(eds)
                print(f"[train_vcnet] +extra train from {eimg} (n={len(eds)})")
    if len(train_sets) > 1:
        from torch.utils.data import ConcatDataset

        train_ds = ConcatDataset(train_sets)
    n_train = len(train_ds)
    print(f"[train_vcnet] CLAHE enhance={'on' if not args.no_enhance else 'off'} n_train={n_train}")
    if args.smoke:
        # only for single DriveAVDataset
        if hasattr(train_ds, "names"):
            train_ds.names = train_ds.names[:2]
            test_ds.names = test_ds.names[:1]
        print("[train_vcnet] smoke subset: 2 train / 1 val images")

    # Windows: num_workers=0 is safer
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
    )
    val_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
    # only first N val images for speed during training (smoke/full)
    val_limit = args.val_limit
    if val_limit and val_limit < len(test_ds) and hasattr(test_ds, "names"):
        test_ds.names = test_ds.names[:val_limit]
        val_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=0)
        print(f"[train_vcnet] val limited to {val_limit} images")

    pretrained = try_load_pretrained_flag() and not args.no_pretrained
    print(f"[train_vcnet] Res2Net pretrained={pretrained} (full only)")
    model = build_model(args.arch, args.num_class, pretrained, device, base=args.base)

    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        state = ckpt.get("state_dict", ckpt)
        state = {k.replace("module.", ""): v for k, v in state.items()}
        model.load_state_dict(state, strict=False)
        print(f"[train_vcnet] resumed {args.resume}")

    ce_w = build_class_weights(device)
    ce = nn.CrossEntropyLoss(weight=ce_w)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "net_params_best.pkl"
    last_path = out_dir / "net_params_last.pkl"
    log_path = out_dir / "vcnet_train_log.jsonl"
    metrics_path = out_dir / "vcnet_train_metrics.json"
    # clear old log for this run
    if log_path.is_file() and not args.resume:
        log_path.unlink()

    best_score = -1.0
    if args.resume and Path(args.resume).is_file():
        # keep prior best so we never overwrite better weights with a worse epoch-0 val
        try:
            _ck = torch.load(args.resume, map_location="cpu", weights_only=False)
            if isinstance(_ck, dict) and "best_prec" in _ck:
                best_score = float(_ck["best_prec"])
                print(f"[train_vcnet] prior best_score={best_score:.4f} (will only save improvements)")
        except Exception as e:
            print(f"[train_vcnet] could not read prior best: {e}")
    history: List[Dict[str, Any]] = []
    t0 = time.time()
    torch.set_num_threads(max(1, min(8, (os.cpu_count() or 4))))

    # freeze a second copy of the original resumed weights path for safety
    orig_best_guard = out_dir / "net_params_prior_best.pkl"
    if args.resume and Path(args.resume).is_file() and not orig_best_guard.is_file():
        try:
            shutil.copy2(args.resume, orig_best_guard)
        except Exception:
            pass

    for epoch in range(args.epochs):
        ep_t0 = time.time()
        loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            ce,
            device,
            epoch,
            args.epochs,
            args.lr,
            len(train_ds),
            args.batch_size,
            dice_w=args.dice_weight,
        )
        row: Dict[str, Any] = {
            "epoch": epoch,
            "loss": loss,
            "lr": optimizer.param_groups[0]["lr"],
            "sec": time.time() - ep_t0,
            "arch": args.arch,
        }

        do_val = ((epoch + 1) % args.eval_every == 0) or (epoch + 1 == args.epochs)
        # first epoch eval only when not resuming (expensive on CPU)
        if epoch == 0 and not args.resume:
            do_val = True
        if do_val:
            m = validate(model, val_loader, device)
            row.update(m)
            # primary score: mean artery+vein Dice (higher = better vessels)
            da = m["Dice_a"] if m["Dice_a"] == m["Dice_a"] else 0.0  # NaN-safe
            dv = m["Dice_v"] if m["Dice_v"] == m["Dice_v"] else 0.0
            score = 0.5 * (da + dv)
            row["score"] = score
            print(
                f"Epoch {epoch+1:03d}/{args.epochs} loss={loss:.4f} "
                f"Dice_a={m['Dice_a']:.4f} Dice_v={m['Dice_v']:.4f} "
                f"Dice_V={m['Dice_V']:.4f} BA_AV={m['BA_AV']:.4f} "
                f"({row['sec']:.1f}s)"
            )
            if score > best_score + 1e-6:
                best_score = score
                save_checkpoint(
                    best_path,
                    model,
                    epoch,
                    best_score,
                    m,
                    arch=args.arch,
                    base=args.base,
                    num_class=args.num_class,
                    enhance=not args.no_enhance,
                )
                dest = config.WEIGHTS_DIR / "net_params_best.pkl"
                shutil.copy2(best_path, dest)
                print(f"  * best score={best_score:.4f} -> {dest}")
            else:
                print(f"  (score={score:.4f} < best={best_score:.4f}, keep prior best)")
        else:
            print(f"Epoch {epoch+1:03d}/{args.epochs} loss={loss:.4f} ({row['sec']:.1f}s)")

        save_checkpoint(
            last_path,
            model,
            epoch,
            best_score,
            row,
            arch=args.arch,
            base=args.base,
            num_class=args.num_class,
            enhance=not args.no_enhance,
        )
        history.append(row)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    summary = {
        "best_score": best_score,
        "best_path": str(best_path),
        "epochs": args.epochs,
        "arch": args.arch,
        "device": str(device),
        "elapsed_sec": time.time() - t0,
        "history": history,
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[train_vcnet] done best={best_score:.4f} in {summary['elapsed_sec']/60:.1f} min"
    )
    print(f"[train_vcnet] metrics saved: {metrics_path}")
    return best_path if best_path.is_file() else last_path


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train VC-Net on DRIVE_AV")
    p.add_argument("--data", default=None, help="Path to DRIVE_AV root")
    p.add_argument(
        "--out-dir",
        default=str(config.WEIGHTS_DIR / "vcnet_runs"),
        help="Checkpoint directory",
    )
    p.add_argument(
        "--arch",
        default="lite",
        choices=["lite", "full"],
        help="lite=CPU-friendly UNet dual-head; full=paper Res2Net VC-Net",
    )
    p.add_argument("--base", type=int, default=32, help="Lite net width multiplier")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--patch-size", type=int, default=384)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-class", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--val-limit", type=int, default=8, help="Val images per eval (0=all)")
    p.add_argument("--dice-weight", type=float, default=0.4)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--resume", default=None)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument(
        "--no-enhance",
        action="store_true",
        help="Disable CLAHE/gamma fundus preprocess (default: enabled)",
    )
    p.add_argument(
        "--extra-data",
        nargs="*",
        default=None,
        help="Extra dataset roots with training/images (e.g. data/HRF_AV)",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Tiny subset, 1 epoch (sanity check)",
    )
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    import os  # noqa: F401 — used in run_train for cpu threads

    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO)
    if args.smoke:
        args.epochs = 1
        args.eval_every = 1
        args.val_limit = 1
        print("[train_vcnet] SMOKE mode: 1 epoch")
    if args.val_limit == 0:
        args.val_limit = 999
    run_train(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
