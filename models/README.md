# Model weights

**GitHub does not ship the trained network.** After clone, copy `net_params_best.pkl` into this folder.

See **[MODEL_SETUP.md](../MODEL_SETUP.md)** in the project root for the full guide.

## Required for VC-Net quality

```text
models/net_params_best.pkl
```

This is the main checkpoint used by the live predictor (~30 MB for VCNetLite).

`.pkl` files are gitignored. They will not appear when someone clones the repository.

## Optional

| File | Created by |
|------|------------|
| `av_pixel_model.pkl` | `python -m backend.train_drive` |
| `train_metrics.json` | sklearn training log (on GitHub; not the model) |
| `vcnet_train_metrics.json` | VCNetLite training log (on GitHub; not the model) |

## Train (from project root)

```bash
python -m backend.train_vcnet --arch lite --epochs 60 --batch-size 2 --patch-size 384
```

Without a `.pkl` file the app starts in classical **demo** mode so the UI still works.
