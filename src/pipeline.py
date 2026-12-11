"""End-to-end Document & Scene Text Detection + OCR Pipeline (SV 2 — Phase 2).

Connects:
    1. DIP preprocessing (SV 1: `src.dip.preprocess.preprocess_document_image`)
    2. Text detection (MSER / EAST / CRAFT)
    3. ROI extraction & 4-point rectification (`src.dip.roi_rectify` with safe fallback)
    4. Text recognition (Tesseract 5 / CRNN ONNX / CRNN PyTorch)
    5. Natural reading-order line grouping, visualization, and FPS timing
"""

from __future__ import annotations

import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from configs.default_config import DetectorConfig, PipelineConfig, RecognizerConfig
from src.data_utils import order_quad_points, warp_word_crop
from src.detectors.base import BaseDetector, TextBox
from src.recognizers.base import BaseRecognizer


def _ensure_roi_rectify_available() -> None:
    """Provide an in-memory fallback if SV1's `src/dip/roi_rectify.py` is not merged yet.

    `src/dip/__init__.py` on `develop` imports `src.dip.roi_rectify`, while the actual
    file currently lives on SV1's `feat/roi-rectify` branch. Registering a fallback
    only when the file is absent on disk avoids modifying any SV1-owned file and
    automatically uses SV1's real implementation as soon as it is merged.
    """
    roi_file = Path(__file__).resolve().parent / "dip" / "roi_rectify.py"
    if roi_file.exists() or "src.dip.roi_rectify" in sys.modules:
        return

    mod = types.ModuleType("src.dip.roi_rectify")

    def crop_axis_aligned_roi(
        image: np.ndarray,
        quad: np.ndarray,
        padding_ratio: float = 0.0,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        pts = np.asarray(quad, dtype=np.float32).reshape(4, 2)
        x_min, y_min = pts.min(axis=0)
        x_max, y_max = pts.max(axis=0)
        pad_x = (x_max - x_min) * padding_ratio
        pad_y = (y_max - y_min) * padding_ratio
        x1 = max(0, int(np.floor(x_min - pad_x)))
        y1 = max(0, int(np.floor(y_min - pad_y)))
        x2 = min(w, int(np.ceil(x_max + pad_x)))
        y2 = min(h, int(np.ceil(y_max + pad_y)))
        if x2 <= x1 or y2 <= y1:
            return (
                np.zeros((32, 32, 3), dtype=np.uint8)
                if image.ndim == 3
                else np.zeros((32, 32), dtype=np.uint8)
            )
        return image[y1:y2, x1:x2].copy()

    def rectify_text_roi(
        image: np.ndarray,
        quad: np.ndarray,
        padding_ratio: float = 0.08,
        min_height: int = 32,
        auto_rotate_vertical: bool = True,
    ) -> np.ndarray:
        warped = warp_word_crop(
            image,
            quad,
            padding_ratio=padding_ratio,
            min_height=min_height,
        )
        if not auto_rotate_vertical:
            return warped
        return warped

    def is_blurry_roi(roi: np.ndarray, threshold: float = 80.0) -> bool:
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
        return float(cv2.Laplacian(gray, cv2.CV_64F).var()) < threshold

    def prepare_roi_for_ocr(
        roi: np.ndarray,
        mode: str = "tesseract",
        binarize: str = "sauvola",
        auto_invert: bool = True,
        adaptive_sharpen: bool = True,
        border_px: int = 8,
    ) -> np.ndarray:
        from src.dip.spatial_filters import (
            image_negative,
            morphological_op,
            threshold_image,
            to_grayscale,
            unsharp_mask_spatial,
        )

        gray = to_grayscale(roi)
        if adaptive_sharpen and is_blurry_roi(gray):
            gray = unsharp_mask_spatial(gray, amount=0.7, sigma=1.0)
        if mode.lower() == "crnn":
            return gray

        if binarize != "none":
            block_size = max(11, min(31, (min(gray.shape[:2]) // 2) | 1))
            proc = threshold_image(gray, method=binarize, block_size=block_size)
        else:
            proc = gray

        if auto_invert:
            border = np.concatenate([proc[0, :], proc[-1, :], proc[:, 0], proc[:, -1]])
            if float(np.mean(border)) < 127.0:
                proc = image_negative(proc)

        if binarize != "none" and min(proc.shape[:2]) >= 28:
            proc = morphological_op(proc, op="close", kernel_size=(2, 2), iterations=1)

        if border_px > 0:
            proc = cv2.copyMakeBorder(
                proc,
                border_px,
                border_px,
                border_px,
                border_px,
                cv2.BORDER_CONSTANT,
                value=255,
            )
        return proc

    mod.crop_axis_aligned_roi = crop_axis_aligned_roi  # type: ignore[attr-defined]
    mod.rectify_text_roi = rectify_text_roi  # type: ignore[attr-defined]
    mod.is_blurry_roi = is_blurry_roi  # type: ignore[attr-defined]
    mod.prepare_roi_for_ocr = prepare_roi_for_ocr  # type: ignore[attr-defined]
    sys.modules["src.dip.roi_rectify"] = mod


_ensure_roi_rectify_available()

from src.dip.preprocess import preprocess_document_image  # noqa: E402
from src.dip.roi_rectify import (  # noqa: E402
    crop_axis_aligned_roi,
    prepare_roi_for_ocr,
    rectify_text_roi,
)


@dataclass
class ROISample:
    """Stores intermediate ROI views for inspection in Streamlit Demo & error analysis."""

    raw_roi: np.ndarray
    ocr_roi: np.ndarray
    text: str
    confidence: float
    quad: np.ndarray


@dataclass
class PipelineResult:
    """Structured output returned by `OCRPipeline.run`."""

    boxes: list[TextBox] = field(default_factory=list)
    lines: list[list[TextBox]] = field(default_factory=list)
    full_text: str = ""
    annotated_image: np.ndarray | None = None
    preprocessed_image: np.ndarray | None = None
    intermediates: dict[str, np.ndarray] = field(default_factory=dict)
    roi_samples: list[ROISample] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    fps: float = 0.0


def build_detector(config: DetectorConfig, device: str = "auto") -> BaseDetector:
    """Instantiate a text detector by config name (`mser`, `east`, `craft`)."""
    name = config.name.strip().lower()
    if name == "mser":
        from src.detectors.mser_baseline import MSERDetector

        return MSERDetector(config)
    if name == "east":
        from src.detectors.east_detector import EASTDetector

        return EASTDetector(config)
    if name == "craft":
        from src.detectors.craft_detector import CRAFTDetector

        return CRAFTDetector(config, device=device)
    raise ValueError(f"Detector khong duoc ho tro: '{config.name}'. Chon: mser | east | craft.")


def build_recognizer(config: RecognizerConfig, device: str = "auto") -> BaseRecognizer:
    """Instantiate an OCR recognizer by config name (`tesseract`, `crnn_onnx`, `crnn_pytorch`)."""
    name = config.name.strip().lower()
    if name == "tesseract":
        from src.recognizers.tesseract_recognizer import TesseractRecognizer

        return TesseractRecognizer(config)
    if name == "crnn_onnx":
        from src.recognizers.crnn_onnx_recognizer import CRNNOnnxRecognizer

        return CRNNOnnxRecognizer(config)
    if name == "crnn_pytorch":
        from src.recognizers.crnn_pytorch import CRNNPyTorchRecognizer

        return CRNNPyTorchRecognizer(config, device=device)
    raise ValueError(
        f"Recognizer khong duoc ho tro: '{config.name}'. Chon: tesseract | crnn_onnx | crnn_pytorch."
    )


def sort_boxes_reading_order(
    boxes: Sequence[TextBox],
    line_y_threshold_ratio: float = 0.6,
) -> list[list[TextBox]]:
    """Group detected TextBoxes into reading lines (top-to-bottom, left-to-right)."""
    if not boxes:
        return []

    def _metrics(box: TextBox) -> tuple[float, float, float]:
        cx, cy = box.center
        _, y_min, _, y_max = box.bbox
        bh = float(max(y_max - y_min, 1))
        return cx, cy, bh

    ordered_by_y = sorted(boxes, key=lambda b: (_metrics(b)[1], _metrics(b)[0]))

    line_clusters: list[dict[str, object]] = []
    for box in ordered_by_y:
        _, cy, bh = _metrics(box)
        placed = False
        best_cluster = None
        best_dist = float("inf")

        for cluster in line_clusters:
            mean_cy = float(cluster["mean_cy"])  # type: ignore[arg-type]
            mean_bh = float(cluster["mean_bh"])  # type: ignore[arg-type]
            dist = abs(cy - mean_cy)
            tolerance = line_y_threshold_ratio * max(bh, mean_bh)
            if dist <= tolerance and dist < best_dist:
                best_dist = dist
                best_cluster = cluster

        if best_cluster is not None:
            items = best_cluster["boxes"]  # type: ignore[assignment]
            items.append(box)  # type: ignore[union-attr]
            best_cluster["mean_cy"] = float(np.mean([_metrics(b)[1] for b in items]))  # type: ignore[arg-type]
            best_cluster["mean_bh"] = float(np.mean([_metrics(b)[2] for b in items]))  # type: ignore[arg-type]
            placed = True

        if not placed:
            line_clusters.append({"boxes": [box], "mean_cy": cy, "mean_bh": bh})

    line_clusters.sort(key=lambda c: float(c["mean_cy"]))  # type: ignore[arg-type]
    lines: list[list[TextBox]] = []
    for cluster in line_clusters:
        line_boxes: list[TextBox] = cluster["boxes"]  # type: ignore[assignment]
        line_boxes.sort(key=lambda b: b.center[0])
        lines.append(line_boxes)
    return lines


def draw_ocr_results(
    image: np.ndarray,
    boxes: Sequence[TextBox],
    box_color: tuple[int, int, int] = (0, 220, 60),
    text_color: tuple[int, int, int] = (255, 255, 255),
    bg_color: tuple[int, int, int] = (20, 120, 40),
) -> np.ndarray:
    """Render detected quads and recognized text labels onto a copy of the image."""
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    h, w = canvas.shape[:2]

    for box in boxes:
        quad = order_quad_points(box.quad).astype(np.int32).reshape((-1, 1, 2))
        cv2.polylines(canvas, [quad], isClosed=True, color=box_color, thickness=2, lineType=cv2.LINE_AA)

        label = box.text.strip()
        if not label:
            continue

        x1, y1, _, _ = box.bbox
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

        pad = 3
        tx = max(0, min(x1, w - tw - 2 * pad))
        ty_bottom = y1 - 2
        if ty_bottom - th - 2 * pad < 0:
            ty_bottom = min(h - 1, y1 + th + 2 * pad)

        cv2.rectangle(
            canvas,
            (tx, max(0, ty_bottom - th - baseline - pad)),
            (min(w - 1, tx + tw + 2 * pad), min(h - 1, ty_bottom)),
            bg_color,
            thickness=-1,
        )
        cv2.putText(
            canvas,
            label,
            (tx + pad, max(th, ty_bottom - baseline)),
            font,
            font_scale,
            text_color,
            thickness,
            cv2.LINE_AA,
        )

    return canvas


class OCRPipeline:
    """Two-stage Document & Scene Text Detection + OCR pipeline."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        detector: BaseDetector | None = None,
        recognizer: BaseRecognizer | None = None,
    ) -> None:
        self.cfg = config or PipelineConfig()
        self.detector = detector or build_detector(self.cfg.detector, device=self.cfg.device)
        self.recognizer = recognizer or build_recognizer(self.cfg.recognizer, device=self.cfg.device)

    def _extract_roi(self, image: np.ndarray, quad: np.ndarray) -> np.ndarray:
        if self.cfg.dip.use_perspective_roi:
            return rectify_text_roi(
                image,
                quad,
                padding_ratio=self.cfg.dip.roi_padding_ratio,
                min_height=self.cfg.dip.roi_min_height,
                auto_rotate_vertical=self.cfg.dip.auto_rotate_vertical_roi,
            )
        return crop_axis_aligned_roi(
            image,
            quad,
            padding_ratio=self.cfg.dip.roi_padding_ratio,
        )

    def run(self, image: np.ndarray, collect_rois: bool = True) -> PipelineResult:
        """Execute DIP preprocessing -> Detection -> ROI Rectify -> OCR -> Reading Order."""
        if image is None or image.size == 0:
            return PipelineResult()

        t_start = time.perf_counter()
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image

        # Stage 1: Digital Image Processing (SV 1)
        t0 = time.perf_counter()
        preprocessed, intermediates = preprocess_document_image(bgr, self.cfg.dip)
        dip_ms = (time.perf_counter() - t0) * 1000.0

        # Stage 2: Text Detection
        t1 = time.perf_counter()
        det_result = self.detector.detect(preprocessed)
        detect_ms = (time.perf_counter() - t1) * 1000.0
        if det_result.heatmap is not None:
            intermediates["detector_heatmap"] = det_result.heatmap

        # Stage 3: ROI Rectification + OCR Recognition
        t2 = time.perf_counter()
        ocr_mode = "tesseract" if self.recognizer.name == "tesseract" else "crnn"
        recognized_boxes: list[TextBox] = []
        roi_samples: list[ROISample] = []

        for box in det_result.boxes:
            if box.area < float(self.cfg.min_box_area):
                continue

            raw_roi = self._extract_roi(preprocessed, box.quad)
            ocr_roi = prepare_roi_for_ocr(
                raw_roi,
                mode=ocr_mode,
                binarize=self.cfg.dip.tesseract_binarize,
                auto_invert=self.cfg.dip.auto_invert_dark_bg,
            )
            rec = self.recognizer.recognize(ocr_roi)

            out_box = TextBox(
                quad=box.quad.copy(),
                det_score=box.det_score,
                text=rec.text.strip(),
                rec_score=rec.confidence,
                dont_care=box.dont_care,
            )
            recognized_boxes.append(out_box)

            if collect_rois:
                roi_samples.append(
                    ROISample(
                        raw_roi=raw_roi,
                        ocr_roi=rec.processed_roi if rec.processed_roi is not None else ocr_roi,
                        text=out_box.text,
                        confidence=out_box.rec_score,
                        quad=out_box.quad.copy(),
                    )
                )

        recognize_ms = (time.perf_counter() - t2) * 1000.0

        # Stage 4: Reading-order sorting & line merging
        if self.cfg.merge_lines:
            lines = sort_boxes_reading_order(recognized_boxes)
        else:
            sorted_single = sorted(recognized_boxes, key=lambda b: (b.center[1], b.center[0]))
            lines = [[b] for b in sorted_single]

        ordered_boxes = [box for line in lines for box in line]
        line_texts = [
            " ".join(box.text for box in line if box.text)
            for line in lines
        ]
        full_text = "\n".join(txt for txt in line_texts if txt)

        annotated = draw_ocr_results(preprocessed, ordered_boxes)
        intermediates["annotated_result"] = annotated

        total_ms = (time.perf_counter() - t_start) * 1000.0
        fps = 1000.0 / total_ms if total_ms > 0.0 else 0.0

        return PipelineResult(
            boxes=ordered_boxes,
            lines=lines,
            full_text=full_text,
            annotated_image=annotated,
            preprocessed_image=preprocessed,
            intermediates=intermediates,
            roi_samples=roi_samples,
            timings_ms={
                "dip_ms": dip_ms,
                "detect_ms": detect_ms,
                "recognize_ms": recognize_ms,
                "total_ms": total_ms,
            },
            fps=fps,
        )
