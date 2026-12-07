from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from configs import CRNN_CROPS_DIR, FUNSD_DIR, ICDAR15_DIR, SROIE_DIR
from src.data_utils import (
    compute_quad_angle_deg,
    load_funsd_json_gt,
    load_icdar_style_gt,
    order_quad_points,
    save_standard_gt,
    warp_word_crop,
)


def test_order_quad_and_angle() -> None:
    shuffled = np.array([[100, 40], [10, 10], [10, 40], [100, 10]], dtype=np.float32)
    ordered = order_quad_points(shuffled)
    assert ordered[0].tolist() == [10.0, 10.0]
    assert ordered[1].tolist() == [100.0, 10.0]
    assert ordered[2].tolist() == [100.0, 40.0]
    assert ordered[3].tolist() == [10.0, 40.0]
    assert abs(compute_quad_angle_deg(ordered)) < 1e-4


def test_icdar_sroie_and_funsd_parsers(tmp_path: Path) -> None:
    gt_file = tmp_path / "gt_sample.txt"
    gt_file.write_text(
        "\ufeff10,10,100,10,100,40,10,40,NO 2, JALAN BAYU\n"
        "10,50,80,50,80,70,10,70,###\n",
        encoding="utf-8",
    )
    boxes = load_icdar_style_gt(gt_file)
    assert len(boxes) == 2
    assert boxes[0].text == "NO 2, JALAN BAYU" and not boxes[0].dont_care
    assert boxes[1].dont_care and boxes[1].text == ""

    out_gt = tmp_path / "roundtrip.txt"
    save_standard_gt(out_gt, boxes)
    reloaded = load_icdar_style_gt(out_gt)
    assert len(reloaded) == 2 and reloaded[0].text == "NO 2, JALAN BAYU" and reloaded[1].dont_care

    funsd_json = tmp_path / "funsd.json"
    funsd_json.write_text(
        json.dumps(
            {
                "form": [
                    {
                        "box": [10, 20, 90, 40],
                        "text": "DATE: 2026",
                        "words": [
                            {"box": [10, 20, 45, 40], "text": "DATE:"},
                            {"box": [50, 20, 90, 40], "text": "2026"},
                            {"box": [0, 0, 10, 10], "text": ""},
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    funsd_boxes = load_funsd_json_gt(funsd_json, word_level=True)
    assert [b.text for b in funsd_boxes] == ["DATE:", "2026"]


def test_warp_word_crop() -> None:
    img = np.full((200, 300, 3), 255, dtype=np.uint8)
    quad = np.array([[40, 60], [160, 70], [156, 100], [36, 90]], dtype=np.float32)
    crop = warp_word_crop(img, quad, padding_ratio=0.05, min_height=32)
    assert crop.shape[0] >= 32 and crop.shape[1] > crop.shape[0]


def test_prepared_splits_integrity() -> None:
    manifest_path = ICDAR15_DIR / "splits.json"
    if not manifest_path.exists():
        return
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tr = set(manifest["splits"]["train"])
    va = set(manifest["splits"]["val"])
    te = set(manifest["splits"]["test"])
    assert len(tr) == 700 and len(va) == 150 and len(te) == 150
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert (CRNN_CROPS_DIR / "train_labels.tsv").exists()
    assert (FUNSD_DIR / "test/images").exists()
    assert (SROIE_DIR / "test/images").exists()
