"""App configuration."""
from __future__ import annotations

import os
from pathlib import Path

# Paths — this folder is the self-contained project root
WEBAPP_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = WEBAPP_ROOT
VC_NET_ROOT = Path(
    os.environ.get("VC_NET_ROOT", str(WEBAPP_ROOT / "vendor" / "VC-Net-master"))
)
MODELS_DIR = WEBAPP_ROOT / "models"
WEIGHTS_DIR = MODELS_DIR  # alias used by training scripts
WEIGHTS_PATH = Path(
    os.environ.get("VC_NET_WEIGHTS", str(MODELS_DIR / "net_params_best.pkl"))
)
FRONTEND_DIR = WEBAPP_ROOT / "frontend"
TEMP_DIR = WEBAPP_ROOT / "temp"
DATA_DIR = WEBAPP_ROOT / "data"
TEMP_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

# Model
NUM_CLASSES = int(os.environ.get("VC_NET_NUM_CLASS", "4"))
# DRIVE label IDs used in paper code: vein=2, artery=3
VEIN_CLASS = 2
ARTERY_CLASS = 3
UNCERTAIN_CLASS = 1

# Inference
DEVICE = os.environ.get("VC_NET_DEVICE", "auto")  # auto | cpu | cuda
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "20"))
MAX_SIDE = int(os.environ.get("MAX_SIDE", "1024"))  # resize long side for mem safety
PATCH_SIZE = int(os.environ.get("PATCH_SIZE", "512"))
PATCH_STRIDE = int(os.environ.get("PATCH_STRIDE", "256"))
PAD_MULTIPLE = 32  # DRIVE_AV style whole-image padding
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# When True and weights missing, use classical vessel fallback (UI still works)
ALLOW_DEMO_FALLBACK = os.environ.get("ALLOW_DEMO_FALLBACK", "1") == "1"
