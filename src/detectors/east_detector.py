"""EAST (Efficient and Accurate Scene Text Detector) wrapper using OpenCV DNN."""

from __future__ import annotations

import math
import time
from pathlib import Path

import cv2
import numpy as np

from configs.default_config import DetectorConfig
from src.data_utils import order_quad_points
from src.detectors.base import BaseDetector, DetectionResult, TextBox


class EASTDetector(BaseDetector):
    """Text detector backed by OpenCV DNN frozen EAST model."""

    name = "east"
    _OUTPUT_LAYERS = [
        "feature_fusion/Conv_7/Sigmoid",
        "feature_fusion/concat_3",
    ]
    _MEAN_BGR = (123.68, 116.78, 103.94)

    def __init__(self, config: DetectorConfig | None = None) -> None:
        self.cfg = config or DetectorConfig(name="east")
        weights_path = Path(self.cfg.east_weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay weights EAST tai '{weights_path}'. "
                "Hay chay: python scripts/download_assets.py --only east"
            )
        self.net = cv2.dnn.readNet(str(weights_path))

    @staticmethod
    def _decode_predictions(
        scores: np.ndarray,
        geometry: np.ndarray,
        conf_threshold: float,
    ) -> tuple[list[tuple[tuple[float, float], tuple[float, float], float]], list[float]]:
        """Decode EAST score map & geometry map into RotatedRect tuples and confidences."""
        num_rows, num_cols = scores.shape[2:4]
        rotated_rects: list[tuple[tuple[float, float], tuple[float, float], float]] = []
        confidences: list[float] = []

        for y in range(num_rows):
            scores_data = scores[0, 0, y]
            x_data0 = geometry[0, 0, y]
            x_data1 = geometry[0, 1, y]
            x_data2 = geometry[0, 2, y]
            x_data3 = geometry[0, 3, y]
            angles_data = geometry[0, 4, y]

            for x in range(num_cols):
                score = float(scores_data[x])
                if score < conf_threshold:
                    continue

                offset_x = x * 4.0
                offset_y = y * 4.0
                angle = float(angles_data[x])
                cos_a = math.cos(angle)
                sin_a = math.sin(angle)

                top = float(x_data0[x])
                right = float(x_data1[x])
                bottom = float(x_data2[x])
                left = float(x_data3[x])

                h = top + bottom
                w = right + left
                if w <= 1.0 or h <= 1.0:
                    continue

                # Compute rotated box center in resized image coordinates
                p_x = offset_x + cos_a * right + sin_a * bottom
                p_y = offset_y - sin_a * right + cos_a * bottom
                center_x = p_x - 0.5 * (cos_a * w + sin_a * h)
                center_y = p_y - 0.5 * (-sin_a * w + cos_a * h)

                angle_deg = -math.degrees(angle)
                rotated_rects.append(((center_x, center_y), (w, h), angle_deg))
                confidences.append(score)

        return rotated_rects, confidences

    def detect(self, image: np.ndarray) -> DetectionResult:
        if image is None or image.size == 0:
            return DetectionResult(boxes=[], heatmap=None, inference_ms=0.0)

        t0 = time.perf_counter()
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        orig_h, orig_w = bgr.shape[:2]

        inp_w = max(32, (int(self.cfg.east_input_width) // 32) * 32)
        inp_h = max(32, (int(self.cfg.east_input_height) // 32) * 32)
        ratio_w = orig_w / float(inp_w)
        ratio_h = orig_h / float(inp_h)

        resized = cv2.resize(bgr, (inp_w, inp_h), interpolation=cv2.INTER_AREA)
        blob = cv2.dnn.blobFromImage(
            resized,
            scalefactor=1.0,
            size=(inp_w, inp_h),
            mean=self._MEAN_BGR,
            swapRB=True,
            crop=False,
        )
        self.net.setInput(blob)
        scores, geometry = self.net.forward(self._OUTPUT_LAYERS)

        rotated_rects, confidences = self._decode_predictions(
            scores,
            geometry,
            self.cfg.east_conf_threshold,
        )

        boxes: list[TextBox] = []
        if rotated_rects:
            indices = cv2.dnn.NMSBoxesRotated(
                rotated_rects,
                confidences,
                self.cfg.east_conf_threshold,
                self.cfg.east_nms_threshold,
            )
            if len(indices) > 0:
                for idx in np.asarray(indices).flatten():
                    rect = rotated_rects[int(idx)]
                    pts = cv2.boxPoints(rect).astype(np.float32)
                    pts[:, 0] = np.clip(pts[:, 0] * ratio_w, 0.0, float(orig_w - 1))
                    pts[:, 1] = np.clip(pts[:, 1] * ratio_h, 0.0, float(orig_h - 1))
                    quad = order_quad_points(pts)
                    boxes.append(TextBox(quad=quad, det_score=float(confidences[int(idx)])))

        score_map = np.clip(scores[0, 0], 0.0, 1.0)
        score_u8 = (cv2.resize(score_map, (orig_w, orig_h)) * 255.0).astype(np.uint8)
        heatmap = cv2.applyColorMap(score_u8, cv2.COLORMAP_JET)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(boxes=boxes, heatmap=heatmap, inference_ms=elapsed_ms)
