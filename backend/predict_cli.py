"""
CLI inference:

  python -m backend.predict_cli --image path/to/fundus.jpg --out result.png

Run from the webapp/ directory (or python webapp/backend/predict_cli.py ...).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as script from webapp/backend or webapp/
_THIS = Path(__file__).resolve()
_WEBAPP = _THIS.parent.parent
if str(_WEBAPP) not in sys.path:
    sys.path.insert(0, str(_WEBAPP))

from backend.predict import AVPredictor  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Fundus A/V labeling (VC-Net or demo)")
    parser.add_argument("--image", "-i", required=True, help="Input fundus image")
    parser.add_argument("--out", "-o", default="av_label.png", help="Output label PNG")
    parser.add_argument("--overlay", default=None, help="Optional overlay PNG path")
    parser.add_argument("--weights", default=None, help="Path to net_params_best.pkl")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--no-demo",
        action="store_true",
        help="Fail if weights missing instead of demo fallback",
    )
    args = parser.parse_args()

    image = Path(args.image)
    if not image.is_file():
        print(f"Image not found: {image}", file=sys.stderr)
        return 1

    pred = AVPredictor(
        weights_path=Path(args.weights) if args.weights else None,
        device=args.device,
        allow_demo=not args.no_demo,
    )
    original, label, overlay, meta, *_rest = pred.predict_label_images(image)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    label.save(out)
    print(f"Saved label: {out}")
    print(f"Meta: {meta}")
    if args.overlay:
        overlay.save(args.overlay)
        print(f"Saved overlay: {args.overlay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
