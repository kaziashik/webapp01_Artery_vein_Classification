# Fundus Artery / Vein Classification Web App

Self-contained research demo: upload a retinal fundus photograph, label **arteries (red)** and **veins (blue)**, then measure optic-disc-referenced tortuosity in the browser.

**Stack:** FastAPI + VCNetLite (PyTorch) + static HTML/JS UI

> ⚠️ **Research prototype only — not for clinical diagnosis.**

---

## Table of Contents

- [Overview](#overview)
- [Project Layout](#project-layout)
- [Requirements](#requirements)
- [Quick Start — Run Locally](#quick-start--run-locally)
- [Model Setup](#model-setup-required-for-ai-predictions)
- [How to Use the Web App](#how-to-use-the-web-app)
- [Results Preview](#results-preview)
- [API Reference](#api)
- [Configuration](#configuration-environment)
- [Docker](#docker)
- [Optional: Train a Checkpoint](#optional-train-a-checkpoint)
- [Troubleshooting](#troubleshooting)
- [Disclaimer](#disclaimer)

---

## Overview

This application takes a fundus (retinal) photograph and:

1. Classifies vessels as **artery** or **vein**
2. Separates them into individual masks
3. Extracts vessel skeletons
4. Computes **optic-disc-referenced tortuosity** per vessel class

The underlying model, **VCNetLite**, is a lightweight dual-head U-Net trained on public artery–vein fundus datasets. The full pipeline — model inference, mask separation, and tortuosity quantification — is wrapped in a FastAPI backend with a simple browser-based upload UI, so the research workflow can be used interactively instead of only offline.

---

## Project Layout

```text
webapp_Artery_vein_Classification/
    ├── backend/           # FastAPI, inference, tortuosity, training
    ├── data/               # optional DRIVE_AV (or images/labels) for training
    ├── frontend/          # upload UI (HTML, CSS, JS)
    ├── image/             # README screenshots (UI + result examples)
    ├── models/            # put net_params_best.pkl here (not on GitHub)
    ├── temp/              # created at runtime (gitignored)
    ├── run.py
    ├── requirements.txt
    ├── Dockerfile
    ├── docker-compose.yml
    ├── .gitignore
    ├── MODEL_SETUP.md     # how to add the trained .pkl model
    ├── BACKEND.md         # each backend file + how the API talks to the UI
    └── README.md          # this file
```

---

## Requirements

- Python **3.10+** (3.11 recommended)
- pip
- Optional: NVIDIA GPU + CUDA PyTorch for faster inference
- Optional: Docker Desktop if you prefer containers

CPU is enough to run the app (a few seconds per image).

---

## Quick Start — Run Locally

Follow these steps to get the app running on your machine end-to-end.

### 1. Clone the repository

```bash
git clone https://github.com/kaziashik/webapp_Artery_vein_Classification.git
cd webapp_Artery_vein_Classification
```

### 2. Create a virtual environment and install dependencies

**Windows (PowerShell)**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Linux / macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch CPU wheels are installed by default. For GPU, install the matching build from [pytorch.org](https://pytorch.org/get-started/locally/) **before** or instead of the `torch` line in `requirements.txt`.

### 3. Add the trained model weights

See [Model Setup](#model-setup-required-for-ai-predictions) below — place `net_params_best.pkl` inside `models/`.

> ⚠️ **Important:** Right after installation, the `models/` folder does **not** contain the real trained weights (they are gitignored due to file size). Without `net_params_best.pkl` in place, the app will still launch and run — but it silently falls back to a **classical demo heuristic**, not the actual VCNetLite model. This means the artery/vein classification, masks, and tortuosity results you see will **not** be the real/original model output. You must manually copy `net_params_best.pkl` into `models/` (see [Model Setup](#model-setup-required-for-ai-predictions)) to get the actual trained-model results.

### 4. Run the application

From the project root (`webapp_Artery_vein_Classification/`):

```bash
python run.py
```

Then open your browser at:

```
http://127.0.0.1:8000
```

That's it — the upload UI is now live and ready to accept a fundus image.

**Optional flags:**

| Flag | Default | Meaning |
|------|---------|---------|
| `--host` | `127.0.0.1` | Use `0.0.0.0` to allow other devices on the LAN |
| `--port` | `8000` | HTTP port (`PORT` env also works) |
| `--reload` | off | Auto-reload during UI/backend edits |

Example with custom host/port:

```bash
python run.py --host 0.0.0.0 --port 8000
```

**Run from the command line (no browser):**

```bash
python -m backend.predict_cli --image path/to/fundus.jpg --out av_label.png
```

---

## Model Setup (required for AI predictions)

**A GitHub clone does not include the trained model.** `.pkl` weights are gitignored because they are large. You must copy them in by hand.

Full instructions: **[MODEL_SETUP.md](MODEL_SETUP.md)**

Place the checkpoint here:

```text
models/net_params_best.pkl
```

| File | Role |
|------|------|
| `models/net_params_best.pkl` | **Main model** — VCNetLite weights for live A/V prediction |
| `models/av_pixel_model.pkl` | Optional sklearn fallback (created by `train_drive`) |

If this file is missing, the site still opens in **demo** mode (classical vessel heuristic). That is **not** VC-Net quality — results shown will not reflect the trained model's real predictions. Always check the UI chip / `/api/health` endpoint; it should show **vcnet** (not **demo**) once the `.pkl` is correctly placed and loaded.

Override the checkpoint path if needed:

**Windows**

```powershell
$env:VC_NET_WEIGHTS="D:\path\to\net_params_best.pkl"
```

**Linux / macOS**

```bash
export VC_NET_WEIGHTS=/path/to/net_params_best.pkl
```

To disable demo fallback and require the real model:

```powershell
$env:ALLOW_DEMO_FALLBACK="0"
```

---

## How to Use the Web App

1. Drop or browse a JPG/PNG fundus image (max 20 MB).
2. Click **Run prediction**.
3. Inspect the original image, A/V label map, overlay, separated masks, skeletons, and tortuosity cards.
4. Download the labeled map or the artery/vein masks.

**Colors:** 🔴 red = artery · 🔵 blue = vein · 🟢 green = uncertain / crossing

### Upload Screen

The upload page lets you drag and drop or browse for a fundus photograph before running inference.

![Upload UI](image/fig10_ui_upload.png)

---

## Results Preview

Once an image is processed, the app returns the artery/vein classification, separated vessel masks, skeletons, and tortuosity measurements directly in the browser.

**Example 1**

![Result Example 1](image/fig11_ui_result_ex1.png)

**Example 2**

![Result Example 2](image/fig12_ui_result_ex2.png)

**Example 3**

![Result Example 3](image/fig13_ui_result_ex3.png)

---

## API

How the photo is received and how JSON maps to the page: **[BACKEND.md](BACKEND.md)**.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Upload UI |
| GET | `/api/health` | Mode, device, weights status |
| POST | `/api/predict` | Multipart field `file` → JSON (Base64 images + tortuosity) |
| GET | `/api/download/{job_id}?kind=label` | PNG download (`label`, `overlay`, `original`, `artery_mask`, `vein_mask`, …) |

---

## Configuration (environment)

| Variable | Default | Meaning |
|----------|---------|---------|
| `VC_NET_WEIGHTS` | `models/net_params_best.pkl` | Checkpoint path |
| `VC_NET_DEVICE` | `auto` | `auto` / `cpu` / `cuda` |
| `VC_NET_NUM_CLASS` | `4` | Output classes (DRIVE = 4) |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |
| `MAX_SIDE` | `1024` | Resize long side before inference |
| `ALLOW_DEMO_FALLBACK` | `1` | Allow classical demo without weights |
| `HOST` | `127.0.0.1` | Bind address |
| `PORT` | `8000` | Bind port |
| `VC_NET_ROOT` | `vendor/VC-Net-master` | Optional full VC-Net code (full-arch training only) |

---

## Docker

From `webapp_Artery_vein_Classification/`:

```bash
docker compose up --build
```

Then open **http://127.0.0.1:8000**

Or:

```bash
docker build -t av-webapp .
docker run --rm -p 8000:8000 -v ${PWD}/models:/app/models av-webapp
```

Mount `models/` so the container can read `net_params_best.pkl` without baking weights into the image.

---

## Optional: Train a Checkpoint

Put DRIVE-AV under `data/DRIVE_AV/training/{images,label,mask,vessel}` then:

```bash
# CPU-friendly dual-head U-Net (recommended without GPU)
python -m backend.train_vcnet --arch lite --epochs 60 --batch-size 2 --patch-size 384
```

The best checkpoint is written to `models/net_params_best.pkl`.

Sklearn fallback (no PyTorch training):

```bash
python -m backend.train_drive --datasets DRIVE_AV
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| UI shows **Demo mode** | Add `models/net_params_best.pkl` and restart |
| `Inference failed: No module named 'utils'` | Fixed in current `predict.py` (patch inference no longer needs VC-Net-master). Restart the server after updating. |
| `ModuleNotFoundError: torch` | `pip install -r requirements.txt` inside the venv |
| Slow first request | Normal on CPU; later requests reuse the warm-loaded model |
| Port already in use | `python run.py --port 8001` |
| CUDA not used | `pip install` the CUDA wheel from pytorch.org; set `VC_NET_DEVICE=cuda` |

---

## Disclaimer

This is a **research / teaching demo**. It is not a medically validated device and must not be used for clinical decisions.
