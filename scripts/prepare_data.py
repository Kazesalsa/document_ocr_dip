from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import CRNN_CROPS_DIR, FUNSD_DIR, ICDAR15_DIR, SROIE_DIR
from src.data_utils import (
    load_funsd_json_gt,
    load_icdar_style_gt,
    save_standard_gt,
    warp_word_crop,
)


def _find_subdir_with_files(base: Path, suffix: str) -> Path:
    if not base.exists():
        raise FileNotFoundError(f"Expected folder not found: {base}")
    if any(p.suffix.lower() == suffix for p in base.iterdir() if p.is_file()):
        return base
    for child in sorted(base.iterdir()):
        if child.is_dir() and any(p.suffix.lower() == suffix for p in child.iterdir() if p.is_file()):
            return child
    raise FileNotFoundError(f"No `{suffix}` files found under {base}")


def prepare_icdar2015(
    raw_archive_dir: Path,
    out_root: Path,
    crops_root: Path,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, int]:
    raw_imgs_dir = _find_subdir_with_files(raw_archive_dir / "ch4_training_images", ".jpg")
    raw_gt_dir = _find_subdir_with_files(raw_archive_dir / "ch4_training_localization_transcription_gt", ".txt")

    paired: list[tuple[str, Path, Path]] = []
    for img_path in sorted(raw_imgs_dir.glob("*.jpg")):
        gt_path = raw_gt_dir / f"gt_{img_path.stem}.txt"
        if gt_path.exists():
            paired.append((img_path.stem, img_path, gt_path))

    rng = random.Random(seed)
    rng.shuffle(paired)

    n_total = len(paired)
    n_train = int(round(n_total * train_ratio))
    n_val = int(round(n_total * val_ratio))

    splits = {
        "train": paired[:n_train],
        "val": paired[n_train : n_train + n_val],
        "test": paired[n_train + n_val :],
    }

    if out_root.exists():
        shutil.rmtree(out_root)
    if crops_root.exists():
        shutil.rmtree(crops_root)

    split_manifest: dict[str, list[str]] = {}
    crop_counts: dict[str, int] = {}

    for split_name, records in splits.items():
        img_out = out_root / split_name / "images"
        gt_out = out_root / split_name / "gt"
        crop_img_dir = crops_root / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        gt_out.mkdir(parents=True, exist_ok=True)
        crop_img_dir.mkdir(parents=True, exist_ok=True)

        split_manifest[split_name] = [stem for stem, _, _ in records]
        tsv_path = crops_root / f"{split_name}_labels.tsv"
        n_crops = 0

        with open(tsv_path, "w", encoding="utf-8") as tsv:
            for stem, src_img, src_gt in tqdm(records, desc=f"ICDAR15 {split_name}"):
                shutil.copy2(src_img, img_out / src_img.name)
                boxes = load_icdar_style_gt(src_gt)
                save_standard_gt(gt_out / f"gt_{stem}.txt", boxes)

                img = cv2.imread(str(src_img))
                if img is None:
                    continue
                for bi, box in enumerate(boxes):
                    if box.dont_care or not box.text.strip():
                        continue
                    crop = warp_word_crop(img, box.quad, padding_ratio=0.05, min_height=32)
                    if crop.shape[0] < 8 or crop.shape[1] < 8:
                        continue
                    rel = f"{split_name}/{stem}_{bi:03d}.png"
                    cv2.imwrite(str(crops_root / rel), crop)
                    tsv.write(f"{rel}\t{box.text.strip()}\n")
                    n_crops += 1

        crop_counts[split_name] = n_crops

    out_root.mkdir(parents=True, exist_ok=True)
    with open(out_root / "splits.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "seed": seed,
                "counts": {k: len(v) for k, v in split_manifest.items()},
                "crnn_crop_counts": crop_counts,
                "splits": split_manifest,
            },
            f,
            indent=2,
        )
    print(
        f"[ICDAR 2015] Done! Images: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])} | "
        f"CRNN crops: {crop_counts}"
    )
    return crop_counts


def prepare_funsd(raw_funsd_dir: Path, out_root: Path) -> int:
    src_imgs = raw_funsd_dir / "testing_data" / "images"
    src_ann = raw_funsd_dir / "testing_data" / "annotations"
    if not src_imgs.exists() or not src_ann.exists():
        print(f"[SKIP] FUNSD folder not found at {raw_funsd_dir}")
        return 0

    if out_root.exists():
        shutil.rmtree(out_root)
    img_out = out_root / "test" / "images"
    gt_out = out_root / "test" / "gt"
    img_out.mkdir(parents=True, exist_ok=True)
    gt_out.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_path in tqdm(sorted(src_imgs.glob("*.png")), desc="FUNSD test"):
        ann_path = src_ann / f"{img_path.stem}.json"
        if not ann_path.exists():
            continue
        boxes = load_funsd_json_gt(ann_path, word_level=True)
        shutil.copy2(img_path, img_out / img_path.name)
        save_standard_gt(gt_out / f"gt_{img_path.stem}.txt", boxes)
        count += 1
    print(f"[FUNSD] Exported {count} standardized scanned-form test images -> {out_root / 'test'}")
    return count


def prepare_sroie(raw_sroie_dir: Path, out_root: Path, max_samples: int = 50, seed: int = 42) -> int:
    src_imgs = raw_sroie_dir / "test" / "img"
    src_box = raw_sroie_dir / "test" / "box"
    if not src_imgs.exists() or not src_box.exists():
        print(f"[SKIP] SROIE 2019 folder not found at {raw_sroie_dir}")
        return 0

    paired = [
        (p, src_box / f"{p.stem}.txt")
        for p in sorted(src_imgs.glob("*.jpg"))
        if (src_box / f"{p.stem}.txt").exists()
    ]
    rng = random.Random(seed)
    rng.shuffle(paired)
    selected = sorted(paired[:max_samples], key=lambda item: item[0].name)

    if out_root.exists():
        shutil.rmtree(out_root)
    img_out = out_root / "test" / "images"
    gt_out = out_root / "test" / "gt"
    img_out.mkdir(parents=True, exist_ok=True)
    gt_out.mkdir(parents=True, exist_ok=True)

    for img_path, box_path in tqdm(selected, desc="SROIE 2019 test"):
        boxes = load_icdar_style_gt(box_path)
        shutil.copy2(img_path, img_out / img_path.name)
        save_standard_gt(gt_out / f"gt_{img_path.stem}.txt", boxes)

    print(f"[SROIE 2019] Exported {len(selected)} standardized receipt test images -> {out_root / 'test'}")
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT.parent / "data")
    parser.add_argument("--sroie-samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"[Phase 1] Reading raw datasets from: {args.raw_root}")
    prepare_icdar2015(args.raw_root / "archive", ICDAR15_DIR, CRNN_CROPS_DIR, seed=args.seed)
    prepare_funsd(args.raw_root / "dataset", FUNSD_DIR)
    prepare_sroie(args.raw_root / "SROIE2019", SROIE_DIR, max_samples=args.sroie_samples, seed=args.seed)


if __name__ == "__main__":
    main()
