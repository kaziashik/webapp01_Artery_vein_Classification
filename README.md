# VCNetLite: retinal artery–vein classification and optic-disc-referenced vascular geometry

Research software for the PeerJ Computer Science manuscript *VCNetLite: An Interactive Lightweight AI System for Retinal Artery–Vein Classification and Optic-Disc-Referenced Vascular Geometry*.

This is a research and teaching prototype. It is not a medical device and must not be used for diagnosis or clinical decisions.

## Description

VCNetLite is a lightweight dual-head vessel-constrained U-Net (7.80 million parameters; 29.83 MB checkpoint) wrapped in a browser application. For one colour fundus photograph the program:

1. Classifies each pixel as background, uncertain/crossing, vein, or artery.
2. Projects the label map into class-specific artery and vein masks.
3. Skeletonizes those masks.
4. Estimates an optic-disc circle from image brightness and computes an implementation-specific path-length ratio for each class.
5. Shows the maps, skeletons, and numbers in a local web page.

The stack is Python, PyTorch, FastAPI, and a static HTML/JavaScript page. Reported experiments were run on CPU only.

## Dataset information

Training and evaluation use four public third-party resources. This repository does not redistribute the photographs or expert labels. Download each set from its authors and keep their licences.

| Name | What it is | Role in this study | Access |
| --- | --- | --- | --- |
| DRIVE | Digital Retinal Images for Vessel Extraction (Staal et al., 2004): 40 colour fundus photographs and binary vessel maps | 20 training images and 20 evaluation images; official train/test split | https://drive.grand-challenge.org |
| RITE | Retinal Images vessel Tree Extraction (Hu, Abràmoff, and Garvin, 2013): artery–vein labels for the DRIVE photographs | Artery–vein reference standard paired with DRIVE | https://medicine.uiowa.edu/eye/rite-dataset |
| HRF-AV | High-Resolution Fundus photographs (Odstrčilík et al., 2013; Budai et al., 2013) with artery–vein annotations (Hemelings et al., 2019) | 15 training images and 30 evaluation images; study-defined partition, not an official split | https://www5.cs.fau.de/research/data/fundus-images/ |
| LES-AV | 22 optic-disc-centred fundus photographs with expert artery–vein labels (Orlando et al., 2018) | 11 training images and 11 evaluation images; study-defined partition | https://doi.org/10.6084/m9.figshare.11857698.v1 |

No photograph is in both the training set and an evaluation set. The 46-image training set is DRIVE 20 + HRF-AV 15 + LES-AV 11. Checkpoint selection used nine evaluation images (file stems 0, 1, and 10 in each dataset). The primary reported scores use the other 52 evaluation images. The file `split_manifest.csv` lists every image stem, partition, and study role (`training`, `selection_probe`, or `primary_evaluation`).

Expected training layout after you download and convert the labels:

```text
data/DRIVE_AV/training/images/
data/DRIVE_AV/training/label/
data/DRIVE_AV/training/mask/
data/DRIVE_AV/training/vessel/
data/DRIVE_AV/test/images/
data/HRF_AV/...
data/LES_AV/...
```

Label colours used by the code: blue = vein (class 2), red = artery (class 3), green or near-white = uncertain, crossing, or optic-disc core (class 1), other non-white = background (class 0).

## Code information

```text
backend/app.py            FastAPI server; receives the uploaded photograph
backend/predict.py        Loads the checkpoint and runs one image
backend/vcnet_lite.py     Network definition (weights are not in this file)
backend/preprocess.py     Resize and optional intensity handling
backend/refine.py         Small-component cleanup after inference
backend/colorize.py       Class map to red/blue/green images
backend/tortuosity.py     Masks, skeletons, optic-disc estimate, path-length ratio
backend/train_vcnet.py    Training script that writes models/net_params_best.pkl
backend/predict_cli.py    One-image prediction without the browser
backend/batch_predict.py  Folder prediction
frontend/                 Upload page (HTML, CSS, JavaScript)
run.py                    Starts the local server
requirements.txt          Python dependencies
split_manifest.csv        Image-level train / selection / evaluation assignments
models/net_params_best.pkl   Epoch-25 checkpoint (29.83 MB); not stored in Git; uploaded as a separate supplemental file
```

GitHub does not contain the photographs or the weight file. Place the checkpoint at `models/net_params_best.pkl`, or set the environment variable `VC_NET_WEIGHTS` to its path. If the file is missing and demo fallback is left on, the site still opens but uses a classical vessel heuristic. That mode was not used for the reported experiments. Set `ALLOW_DEMO_FALLBACK=0` to refuse to start without the real checkpoint.

## Requirements

- Python 3.10 or newer (3.11 was used on the reported host)
- pip
- Packages in `requirements.txt`: FastAPI, Uvicorn, python-multipart, Pillow, NumPy, OpenCV (headless), scikit-image, scikit-learn, PyTorch, and torchvision
- A trained `net_params_best.pkl` checkpoint (supplemental file supplied with the manuscript; not in this Git repository)
- Optional: Docker, if you prefer a container

The reported host was an HP EliteBook 830 G5, Intel Core i7-8650U (4 cores, 8 threads, 1.90 GHz), 16 GB RAM, Microsoft Windows 11 Pro (64-bit), CPU-only PyTorch 2.13. No GPU is required. A GPU build of PyTorch can be installed from https://pytorch.org if you want faster informal runs; it is not part of the reported protocol.

## Usage instructions

### Run the web application

```powershell
git clone https://github.com/kaziashik/webapp01_Artery_vein_Classification.git
cd webapp01_Artery_vein_Classification
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Copy `net_params_best.pkl` into `models/`. Then:

```powershell
$env:ALLOW_DEMO_FALLBACK="0"
python run.py
```

Open http://127.0.0.1:8000 . Choose a JPG or PNG fundus photograph (maximum 20 MB) and run prediction. The page returns the label map, overlay, artery and vein masks, skeletons, and the path-length ratios. Confirm that the status chip (or http://127.0.0.1:8000/api/health ) reports mode `vcnet`, not `demo`.

On Linux or macOS, create the environment with `python3 -m venv .venv` and `source .venv/bin/activate`, and export variables with `export ALLOW_DEMO_FALLBACK=0`.

Command-line prediction without the browser:

```powershell
python -m backend.predict_cli --image path\to\fundus.png --out av_label.png
```

### Train the reported checkpoint

Put the converted training folders under `data/` as shown above, then from the project root:

```powershell
python -m backend.train_vcnet --arch lite --epochs 45 --batch-size 1 --patch-size 384
```

The script keeps the checkpoint with the highest mean artery–vein Dice on the nine-image selection probe and writes `models/net_params_best.pkl`. The manuscript checkpoint is epoch 25 of the 45-epoch CPU run. Re-training will not bit-match that file unless the same data order, software build, and hardware are used. For exact reproduction of the tables, evaluate the released epoch-25 file rather than a new training run.

## Methodology

1. Decode expert colour labels to four classes and build a field-of-view mask.
2. Resize HRF and LES-AV images so the long side is at most 896 pixels for training and 1024 pixels for inference. Use bilinear interpolation for photographs and nearest-neighbour interpolation for labels. Leave DRIVE at native size when it is already smaller.
3. Sample 384×384 training patches, keeping the window with the most balanced artery and vein pixel counts. Augment with rotation (±35°), flips (probability 0.5), and colour jitter. Do not apply contrast-limited adaptive histogram equalisation.
4. Train VCNetLite (U-Net width 32) with Adam (learning rate 7×10^−5, weight decay 10^−5, polynomial decay of power 0.9) for 45 epochs, batch size 1. The loss is 0.55 × class-weighted artery–vein cross-entropy + 0.30 × vessel binary cross-entropy + 0.40 × soft Dice.
5. Every five epochs, score nine held-out selection images by the mean of artery Dice and vein Dice. Keep epoch 25, the maximum of that score in the reported run.
6. At inference, average the four flip orientations, refine small components, project classes {1, 3} to the artery mask and {1, 2} to the vein mask, skeletonize, and compute the optic-disc-referenced path-length ratio.
7. Report artery, vein, and vessel Dice on the 52 images that did not enter checkpoint selection. Also report vessel specificity, vessel accuracy, and artery–vein pixel accuracy. Treat published VC-Net, U-Net, and RRWNet numbers as context only; they were not re-run on this protocol.

## Citations

If you use this code or the trained checkpoint, cite the manuscript and the datasets you actually download:

- Staal J, Abràmoff MD, Niemeijer M, Viergever MA, van Ginneken B. 2004. Ridge-based vessel segmentation in color images of the retina. *IEEE Transactions on Medical Imaging* 23:501–509. https://doi.org/10.1109/TMI.2004.825627
- Hu Q, Abràmoff MD, Garvin MK. 2013. Automated separation of binary overlapping trees in low-contrast color retinal images. *MICCAI 2013*, LNCS 8150:436–443. https://doi.org/10.1007/978-3-642-40763-5_54
- Odstrčilík J, et al. 2013. Retinal vessel segmentation by improved matched filtering: evaluation on a new high-resolution fundus image database. *IET Image Processing* 7:373–383. https://doi.org/10.1049/iet-ipr.2012.0455
- Budai A, Bock R, Maier A, Hornegger J, Michelson G. 2013. Robust vessel segmentation in fundus images. *International Journal of Biomedical Imaging* 2013:154860. https://doi.org/10.1155/2013/154860
- Hemelings R, et al. 2019. Artery–vein segmentation in fundus images using a fully convolutional network. *Computerized Medical Imaging and Graphics* 76:101636. https://doi.org/10.1016/j.compmedimag.2019.05.004
- Orlando JI, et al. 2018. Towards a glaucoma risk index based on simulated hemodynamics from fundus images. *MICCAI 2018*, LNCS 11071:65–73. https://doi.org/10.1007/978-3-030-00934-2_8

Code archive: https://github.com/kaziashik/webapp01_Artery_vein_Classification  
The epoch-25 checkpoint (`net_params_best.pkl`), `split_manifest.csv`, and a snapshot of this code are supplemental files of the manuscript. The checkpoint is uploaded separately because it is 29.83 MB.

## License and contribution guidelines

Application code in this repository is released for research reproduction of the accompanying manuscript. The fundus photographs and expert labels are not included; they remain under the licences of DRIVE, RITE, HRF, and LES-AV, and must be obtained from those sources.

To report a defect or propose a change, open an issue or a pull request on https://github.com/kaziashik/webapp01_Artery_vein_Classification . Please describe the operating system, Python version, whether `net_params_best.pkl` was loaded (`vcnet` versus `demo`), and the image size you used. Do not upload clinical images or identifiable patient data.
