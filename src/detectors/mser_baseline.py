from __future__ import annotations

import time

import cv2
import numpy as np

from configs.default_config import DetectorConfig
from src.data_utils import order_quad_points
from src.detectors.base import BaseDetector, DetectionResult, TextBox


class MSERDetector(BaseDetector):
    name = "mser"

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.cfg = config or DetectorConfig(name="mser")
        self.mser = cv2.MSER_create(
            delta=self.cfg.mser_delta,
            min_area=self.cfg.mser_min_area,
            max_area=self.cfg.mser_max_area,
        )

    def detect(self, image: np.ndarray) -> DetectionResult:
        t0 = time.perf_counter()
        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image

        regions, bboxes = self.mser.detectRegions(gray)
        mask = np.zeros((h, w), dtype=np.uint8)

        for pts, (bx, by, bw, bh) in zip(regions, bboxes):
            if bw < 3 or bh < 6:
                continue
            aspect = bw / float(bh)
            if aspect > 4.0 or aspect < 0.08:
                continue
            extent = len(pts) / float(bw * bh)
            if extent < 0.12 or extent > 0.95:
                continue
            cv2.rectangle(mask, (bx, by), (bx + bw, by + bh), 255, thickness=-1)

        kw, kh = self.cfg.mser_merge_dilation
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
        merged = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        merged = cv2.dilate(merged, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 3)), iterations=1)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(merged, connectivity=8)
        boxes: list[TextBox] = []
        for lbl in range(1, num_labels):
            x, y, bw, bh, area = stats[lbl]
            if bw < 12 or bh < 8 or area < 96:
                continue
            if bw > w * 0.95 and bh > h * 0.95:
                continue
            if (bw / float(bh)) < 0.3:
                continue

            sub_mask = merged[y : y + bh, x : x + bw]
            cnts, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                continue
            cnt = max(cnts, key=cv2.contourArea)
            cnt[:, 0, 0] += x
            cnt[:, 0, 1] += y
            rect = cv2.minAreaRect(cnt)
            quad = order_quad_points(cv2.boxPoints(rect))
            quad[:, 0] = np.clip(quad[:, 0], 0, w - 1)
            quad[:, 1] = np.clip(quad[:, 1], 0, h - 1)
            boxes.append(TextBox(quad=quad, det_score=0.75))

        heatmap = cv2.applyColorMap(merged, cv2.COLORMAP_JET)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(boxes=boxes, heatmap=heatmap, inference_ms=elapsed_ms)
