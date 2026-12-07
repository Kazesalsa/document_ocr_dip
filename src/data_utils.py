from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from src.detectors.base import TextBox


def order_quad_points(pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    rect = np.zeros((4, 2), dtype=np.float32)

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]

    diff = np.diff(pts, axis=1).reshape(-1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def compute_quad_angle_deg(quad: np.ndarray) -> float:
    pts = order_quad_points(quad)
    dx = float(pts[1, 0] - pts[0, 0])
    dy = float(pts[1, 1] - pts[0, 1])
    return math.degrees(math.atan2(dy, dx))


def load_icdar_style_gt(gt_path: Path) -> list[TextBox]:
    boxes: list[TextBox] = []
    with open(gt_path, encoding="utf-8-sig", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",", maxsplit=8)
            if len(parts) < 8:
                continue
            try:
                coords = np.array([float(v) for v in parts[:8]], dtype=np.float32).reshape(4, 2)
            except ValueError:
                continue
            transcription = parts[8].strip() if len(parts) > 8 else ""
            dont_care = transcription == "###" or transcription == ""
            boxes.append(
                TextBox(
                    quad=order_quad_points(coords),
                    det_score=1.0,
                    text="" if dont_care else transcription,
                    dont_care=dont_care,
                )
            )
    return boxes


def load_funsd_json_gt(json_path: Path, word_level: bool = True) -> list[TextBox]:
    with open(json_path, encoding="utf-8") as f:
        payload = json.load(f)

    boxes: list[TextBox] = []
    for entity in payload.get("form", []):
        items = entity.get("words", []) if word_level else [entity]
        for item in items:
            raw_box = item.get("box", [])
            text = str(item.get("text", "")).strip()
            if len(raw_box) != 4 or not text:
                continue
            x1, y1, x2, y2 = [float(v) for v in raw_box]
            if x2 <= x1 or y2 <= y1:
                continue
            quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            boxes.append(TextBox(quad=quad, det_score=1.0, text=text, dont_care=False))
    return boxes


def save_standard_gt(gt_path: Path, boxes: list[TextBox]) -> None:
    gt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(gt_path, "w", encoding="utf-8") as f:
        for box in boxes:
            coords = box.quad.reshape(-1)
            coord_str = ",".join(str(int(round(v))) for v in coords)
            label = "###" if box.dont_care else box.text.replace("\n", " ").strip()
            f.write(f"{coord_str},{label}\n")


def load_standard_split(images_dir: Path, gt_dir: Path) -> list[tuple[str, Path, list[TextBox]]]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    img_files = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in exts)
    records: list[tuple[str, Path, list[TextBox]]] = []
    for img_path in img_files:
        stem = img_path.stem
        gt_candidates = [Path(gt_dir) / f"gt_{stem}.txt", Path(gt_dir) / f"{stem}.txt"]
        gt_path = next((p for p in gt_candidates if p.exists()), None)
        if gt_path is None:
            continue
        records.append((stem, img_path, load_icdar_style_gt(gt_path)))
    return records


def warp_word_crop(
    image: np.ndarray,
    quad: np.ndarray,
    padding_ratio: float = 0.05,
    min_height: int = 32,
) -> np.ndarray:
    pts = order_quad_points(quad)
    tl, tr, br, bl = pts

    if padding_ratio > 0:
        w_vec = tr - tl
        h_vec = bl - tl
        w_len = max(float(np.linalg.norm(w_vec)), 1.0)
        h_len = max(float(np.linalg.norm(h_vec)), 1.0)
        pad_x = padding_ratio * min(h_len * 0.6, w_len * 0.2)
        pad_y = padding_ratio * h_len
        u_w = w_vec / w_len
        u_h = h_vec / h_len
        pts = np.array(
            [
                tl - u_w * pad_x - u_h * pad_y,
                tr + u_w * pad_x - u_h * pad_y,
                br + u_w * pad_x + u_h * pad_y,
                bl - u_w * pad_x + u_h * pad_y,
            ],
            dtype=np.float32,
        )

    w_out = max(int(round(max(np.linalg.norm(pts[1] - pts[0]), np.linalg.norm(pts[2] - pts[3])))), 4)
    h_out = max(int(round(max(np.linalg.norm(pts[1] - pts[2]), np.linalg.norm(pts[0] - pts[3])))), 4)
    dst = np.array([[0, 0], [w_out - 1, 0], [w_out - 1, h_out - 1], [0, h_out - 1]], dtype=np.float32)

    hom = cv2.getPerspectiveTransform(pts, dst)
    crop = cv2.warpPerspective(image, hom, (w_out, h_out), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    if crop.shape[0] > crop.shape[1] * 1.5:
        crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if min_height > 0 and crop.shape[0] < min_height:
        scale = float(min_height) / float(crop.shape[0])
        crop = cv2.resize(crop, (max(4, int(round(crop.shape[1] * scale))), min_height), interpolation=cv2.INTER_CUBIC)
    return crop
