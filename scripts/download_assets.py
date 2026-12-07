"""Download pretrained weights (EAST, CRAFT, CRNN ONNX, Tesseract eng/vie)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import TESSDATA_DIR, WEIGHTS_DIR  # noqa: E402

ASSETS: dict[str, tuple[str, Path]] = {
    "east": (
        "https://huggingface.co/HHousen/lecture2notes/resolve/main/frozen_east_text_detection.pb",
        WEIGHTS_DIR / "frozen_east_text_detection.pb",
    ),
    "craft_mlt": (
        "https://huggingface.co/amitesh863/craft/resolve/main/craft_mlt_25k.pth",
        WEIGHTS_DIR / "craft_mlt_25k.pth",
    ),
    "craft_ic15": (
        "https://huggingface.co/amitesh863/craft/resolve/main/craft_ic15_20k.pth",
        WEIGHTS_DIR / "craft_ic15_20k.pth",
    ),
    "crnn_onnx": (
        "https://huggingface.co/opencv/text_recognition_crnn/resolve/main/text_recognition_CRNN_EN_2021sep.onnx",
        WEIGHTS_DIR / "text_recognition_CRNN_EN_2021sep.onnx",
    ),
    "tess_eng": (
        "https://github.com/tesseract-ocr/tessdata_fast/raw/main/eng.traineddata",
        TESSDATA_DIR / "eng.traineddata",
    ),
    "tess_vie": (
        "https://github.com/tesseract-ocr/tessdata_fast/raw/main/vie.traineddata",
        TESSDATA_DIR / "vie.traineddata",
    ),
}


def download_file(url: str, dest: Path, force: bool = False) -> None:
    """Stream-download a file with progress bar."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 and not force:
        print(f"[SKIP] {dest.name} already exists ({dest.stat().st_size / 1e6:.2f} MB)")
        return

    print(f"[GET]  {dest.name} <- {url}")
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with (
            open(tmp_path, "wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
    tmp_path.replace(dest)
    print(f"[OK]   Saved to {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained OCR weights & tessdata.")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(ASSETS.keys()),
        default=["east", "craft_mlt", "crnn_onnx", "tess_eng", "tess_vie"],
        help="Subset of assets to download (add 'craft_ic15' if evaluating specifically on ICDAR 2015).",
    )
    parser.add_argument("--all", action="store_true", help="Download all available assets.")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    keys = list(ASSETS.keys()) if args.all else args.only
    for key in keys:
        url, dest = ASSETS[key]
        try:
            download_file(url, dest, force=args.force)
        except Exception as exc:
            print(f"[ERR]  Failed to download {key}: {exc}")

    print("\nDataset note (ICDAR 2015):")
    print("  Official portal (free account): https://rrc.cvc.uab.es/?ch=4")
    print("  Hugging Face mirror:            https://huggingface.co/datasets/MiXaiLL76/ICDAR2015_OCR")
    print("  Place extracted files into:     data/icdar2015/train_images, train_gt, test_images, test_gt")


if __name__ == "__main__":
    main()
