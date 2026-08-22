# Optional training data

Put DRIVE-AV (or your own paired images) here. Contents are gitignored.

Expected layout for VCNetLite training:

```text
data/DRIVE_AV/training/images/
data/DRIVE_AV/training/label/
data/DRIVE_AV/training/mask/
data/DRIVE_AV/training/vessel/
```

Sklearn fallback (`python -m backend.train_drive`) can also use:

```text
data/images/
data/labels/
```
