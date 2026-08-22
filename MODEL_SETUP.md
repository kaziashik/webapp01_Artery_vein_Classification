# Model Setup

This website is an **AI application**. Cloning the GitHub repository is **not enough** to get VC-Net predictions.

GitHub does **not** include the trained model file. You must copy `net_params_best.pkl` into the `models/` folder yourself.

---

## Where the model goes

Put the checkpoint in the **project root** `models/` folder (next to `frontend/`, `backend/`, and `.dockerignore`):

```text
webapp_Artery_vein_Classification/
├── frontend/
├── backend/
├── models/
│   └── net_params_best.pkl    ← put the trained model here
├── data/
├── README.md
└── ...
```

**Exact path:**

```text
models/net_params_best.pkl
```

This file is the **main model** used by the live Artery/Vein predictor.

---

## What GitHub gives you vs what you must add

After `git clone`, `models/` only contains setup files:

| Already on GitHub | What it is |
|-------------------|------------|
| `models/README.md` | Short weights note |
| `models/train_metrics.json` | Training log (not the network) |
| `models/vcnet_train_metrics.json` | Training log (not the network) |

| You must add manually | What it is |
|-----------------------|------------|
| **`models/net_params_best.pkl`** | Trained VCNetLite / VC-Net weights (**required** for real AI results) |
| `models/av_pixel_model.pkl` | Optional sklearn fallback |

`.pkl` files are **gitignored** because they are large. They will **never** appear automatically after a clone.

---

## How to add the model

### Option A — copy from the original research project

If you still have the full MMU project on disk:

```text
Automatic ArteryVein Classification/webapp/weights/net_params_best.pkl
```

Copy that file to:

```text
webapp_Artery_vein_Classification/models/net_params_best.pkl
```

**Windows (PowerShell) example:**

```powershell
Copy-Item "D:\path\to\webapp\weights\net_params_best.pkl" ".\models\net_params_best.pkl"
```

### Option B — use a path without copying

```powershell
$env:VC_NET_WEIGHTS="D:\path\to\net_params_best.pkl"
```

```bash
export VC_NET_WEIGHTS=/path/to/net_params_best.pkl
```

Then start the app as usual (`python run.py`).

---

## How to know it loaded

1. Start the app: `python run.py`
2. Open http://127.0.0.1:8000
3. Check the status chip / `/api/health`

| Mode | Meaning |
|------|---------|
| **vcnet** | `net_params_best.pkl` loaded. Real AI predictions. |
| **demo** | No `.pkl` found. Classical vessel heuristic only — **not** VC-Net quality. |
| **label_guided** | Optional sklearn `av_pixel_model.pkl` is in use. |

The network **architecture** (code) is in `backend/vcnet_lite.py`. That file is on GitHub. The **learned weights** are the `.pkl` file, which is not.

---

## Demo fallback

If the main model is missing and `ALLOW_DEMO_FALLBACK=1` (default), the website still opens so you can test the UI. Results will **not** match the trained model.

For real predictions, `models/net_params_best.pkl` must be present.

To **require** the trained model (fail instead of demo):

```powershell
$env:ALLOW_DEMO_FALLBACK="0"
```

```bash
export ALLOW_DEMO_FALLBACK=0
```

---

## Checklist before sharing / running as AI

- [ ] `models/net_params_best.pkl` exists (not only the JSON logs)
- [ ] App health shows mode **vcnet**
- [ ] Upload a fundus JPG/PNG and confirm red = artery, blue = vein

Without the `.pkl` file, this project is a website shell plus demo heuristics — not the trained AI model.
