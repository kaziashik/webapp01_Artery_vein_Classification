"""
FastAPI backend: upload fundus image → artery/vein labeled map → download.
"""
from __future__ import annotations

import base64
import io
import time
import uuid
from pathlib import Path

import traceback

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from . import config
from .predict import get_predictor, weights_available

app = FastAPI(
    title="Fundus Artery/Vein Classification",
    description="Upload a fundus image and get VC-Net style A/V vessel labeling.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


@app.on_event("startup")
def startup() -> None:
    config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
    # warm-load model / demo predictor
    try:
        get_predictor()
    except Exception as e:
        print(f"[startup] predictor load warning: {e}")


@app.get("/api/health")
def health():
    try:
        pred = get_predictor()
        return {
            "ok": True,
            "mode": pred.mode,
            "device": str(pred.device),
            "weights_path": str(pred.weights_path),
            "weights_found": weights_available(pred.weights_path),
            "vc_net_root": str(config.VC_NET_ROOT),
            "vc_net_exists": config.VC_NET_ROOT.is_dir(),
            "max_upload_mb": config.MAX_UPLOAD_MB,
            "max_side": config.MAX_SIDE,
        }
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"ok": False, "error": str(e)},
        )


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(400, "No filename provided.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in config.ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type '{suffix}'. Allowed: {sorted(config.ALLOWED_EXTENSIONS)}",
        )

    raw = await file.read()
    size_mb = len(raw) / (1024 * 1024)
    if size_mb > config.MAX_UPLOAD_MB:
        raise HTTPException(
            400,
            f"File too large ({size_mb:.1f} MB). Max {config.MAX_UPLOAD_MB} MB.",
        )

    try:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "Could not read image. Use a valid JPG/PNG fundus photo.")

    t0 = time.time()
    try:
        predictor = get_predictor()
        original, label, overlay, meta, class_map, rgb = predictor.predict_label_images(
            image
        )
    except Exception as e:
        raise HTTPException(500, f"Inference failed: {e}")

    elapsed = round(time.time() - t0, 3)

    # Save labeled map for direct download by id
    job_id = uuid.uuid4().hex[:12]
    out_path = config.TEMP_DIR / f"{job_id}_av_label.png"
    original_path = config.TEMP_DIR / f"{job_id}_original.png"
    overlay_path = config.TEMP_DIR / f"{job_id}_overlay.png"
    label.save(out_path)
    original.save(original_path)
    overlay.save(overlay_path)

    # Second output: separated artery / vein + tortuosity (does not change label)
    sep_images = {}
    tortuosity = None
    try:
        from .colorize import rgb_to_pil
        from .tortuosity import analyze_tortuosity, render_separation_views

        views = render_separation_views(class_map, rgb)
        raw_t = analyze_tortuosity(class_map, rgb)
        # JSON-safe (no numpy scalars)
        tortuosity = {
            "od_center": [int(raw_t["od_center"][0]), int(raw_t["od_center"][1])],
            "od_radius": int(raw_t["od_radius"]),
            "artery": {
                "mean_tortuosity": raw_t["artery"]["mean_tortuosity"],
                "count": int(raw_t["artery"]["count"]),
            },
            "vein": {
                "mean_tortuosity": raw_t["vein"]["mean_tortuosity"],
                "count": int(raw_t["vein"]["count"]),
            },
        }
        for key, arr in views.items():
            pil = rgb_to_pil(arr)
            pil.save(config.TEMP_DIR / f"{job_id}_{key}.png")
            b64 = _pil_to_b64_png(pil)
            sep_images[key] = b64
        print(f"[predict] separation keys={list(sep_images)}")
    except Exception as e:
        print(f"[predict] separation/tortuosity skipped: {e}")
        traceback.print_exc()

    stem = Path(file.filename).stem
    download_name = f"{stem}_av_label.png"

    return {
        "ok": True,
        "job_id": job_id,
        "elapsed_sec": elapsed,
        "meta": meta,
        "download_name": download_name,
        "download_url": f"/api/download/{job_id}",
        "images": {
            "original": _pil_to_b64_png(original),
            "label": _pil_to_b64_png(label),
            "overlay": _pil_to_b64_png(overlay),
            **sep_images,
        },
        "separation": sep_images,
        "tortuosity": tortuosity,
        "legend": {
            "artery": "red",
            "vein": "blue",
            "uncertain": "green",
            "background": "black",
        },
        "disclaimer": "Research demo only — not for clinical diagnosis.",
    }


@app.get("/api/download/{job_id}")
def download(job_id: str, kind: str = "label"):
    if not job_id.isalnum() or len(job_id) > 32:
        raise HTTPException(400, "Invalid job id.")
    name_map = {
        "label": f"{job_id}_av_label.png",
        "original": f"{job_id}_original.png",
        "overlay": f"{job_id}_overlay.png",
        "artery_mask": f"{job_id}_artery_mask.png",
        "vein_mask": f"{job_id}_vein_mask.png",
        "artery_skel_od": f"{job_id}_artery_skel_od.png",
        "vein_skel_od": f"{job_id}_vein_skel_od.png",
    }
    if kind not in name_map:
        raise HTTPException(
            400,
            "kind must be label|original|overlay|artery_mask|vein_mask|artery_skel_od|vein_skel_od",
        )
    path = config.TEMP_DIR / name_map[kind]
    if not path.is_file():
        raise HTTPException(404, "Result expired or not found. Run prediction again.")
    return FileResponse(
        path,
        media_type="image/png",
        filename=name_map[kind],
    )


# Serve frontend
if config.FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(config.FRONTEND_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = config.FRONTEND_DIR / "index.html"
    if not index_path.is_file():
        return HTMLResponse(
            "<h1>Frontend missing</h1><p>Expected frontend/index.html</p>",
            status_code=500,
        )
    return HTMLResponse(index_path.read_text(encoding="utf-8"))
