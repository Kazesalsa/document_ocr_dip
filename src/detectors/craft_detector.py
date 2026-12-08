"""CRAFT (Character Region Awareness for Text Detection) wrapper using PyTorch."""

from __future__ import annotations

import math
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

from configs.default_config import DetectorConfig
from src.data_utils import order_quad_points
from src.detectors.base import BaseDetector, DetectionResult, TextBox


class _DoubleConv(nn.Module):
    def __init__(self, in_ch: int, mid_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + mid_ch, mid_ch, kernel_size=1),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class _VGG16BNBackbone(nn.Module):
    """VGG16-BN feature extractor matching official CRAFT state_dict keys."""

    def __init__(self) -> None:
        super().__init__()
        vgg = models.vgg16_bn(weights=None)
        features = vgg.features
        self.slice1 = nn.Sequential()
        self.slice2 = nn.Sequential()
        self.slice3 = nn.Sequential()
        self.slice4 = nn.Sequential()
        self.slice5 = nn.Sequential()
        for i in range(0, 12):
            self.slice1.add_module(str(i), features[i])
        for i in range(12, 19):
            self.slice2.add_module(str(i), features[i])
        for i in range(19, 29):
            self.slice3.add_module(str(i), features[i])
        for i in range(29, 39):
            self.slice4.add_module(str(i), features[i])
        self.slice5.add_module("0", nn.MaxPool2d(kernel_size=3, stride=1, padding=1))
        self.slice5.add_module("1", nn.Conv2d(512, 1024, kernel_size=3, padding=6, dilation=6))
        self.slice5.add_module("2", nn.Conv2d(1024, 1024, kernel_size=1))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        h = self.slice1(x)
        h_relu2_2 = h
        h = self.slice2(h)
        h_relu3_2 = h
        h = self.slice3(h)
        h_relu4_3 = h
        h = self.slice4(h)
        h_relu5_3 = h
        h = self.slice5(h)
        h_fc7 = h
        return h_fc7, h_relu5_3, h_relu4_3, h_relu3_2, h_relu2_2


class _CRAFTNet(nn.Module):
    """CRAFT U-Net architecture outputting 2-channel [region, affinity] maps."""

    def __init__(self) -> None:
        super().__init__()
        self.basenet = _VGG16BNBackbone()
        self.upconv1 = _DoubleConv(1024, 512, 256)
        self.upconv2 = _DoubleConv(512, 256, 128)
        self.upconv3 = _DoubleConv(256, 128, 64)
        self.upconv4 = _DoubleConv(128, 64, 32)
        self.conv_cls = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 2, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sources = self.basenet(x)

        y = torch.cat([sources[0], sources[1]], dim=1)
        y = self.upconv1(y)

        y = F.interpolate(y, size=sources[2].size()[2:], mode="bilinear", align_corners=False)
        y = torch.cat([y, sources[2]], dim=1)
        y = self.upconv2(y)

        y = F.interpolate(y, size=sources[3].size()[2:], mode="bilinear", align_corners=False)
        y = torch.cat([y, sources[3]], dim=1)
        y = self.upconv3(y)

        y = F.interpolate(y, size=sources[4].size()[2:], mode="bilinear", align_corners=False)
        y = torch.cat([y, sources[4]], dim=1)
        feature = self.upconv4(y)

        out = self.conv_cls(feature)
        return out.permute(0, 2, 3, 1), feature


class CRAFTDetector(BaseDetector):
    """Text detector backed by PyTorch CRAFT pretrained weights."""

    name = "craft"
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, config: DetectorConfig | None = None, device: str = "auto") -> None:
        self.cfg = config or DetectorConfig(name="craft")
        weights_path = Path(self.cfg.craft_weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay weights CRAFT tai '{weights_path}'. "
                "Hay chay: python scripts/download_assets.py --only craft_mlt"
            )

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = _CRAFTNet()
        state = torch.load(weights_path, map_location=self.device, weights_only=True)
        cleaned_state = OrderedDict(
            (k[7:] if k.startswith("module.") else k, v) for k, v in state.items()
        )
        self.model.load_state_dict(cleaned_state, strict=True)
        self.model.to(self.device)
        self.model.eval()

    def _preprocess(self, bgr: np.ndarray) -> tuple[torch.Tensor, float]:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        target_size = min(max(h, w) * float(self.cfg.craft_mag_ratio), float(self.cfg.craft_canvas_size))
        ratio = target_size / float(max(h, w))
        target_h = int(math.ceil(h * ratio / 32.0) * 32)
        target_w = int(math.ceil(w * ratio / 32.0) * 32)

        resized = cv2.resize(rgb, (int(round(w * ratio)), int(round(h * ratio))), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((target_h, target_w, 3), dtype=np.float32)
        canvas[: resized.shape[0], : resized.shape[1], :] = resized.astype(np.float32) / 255.0
        canvas = (canvas - self._MEAN) / self._STD

        tensor = torch.from_numpy(canvas.transpose(2, 0, 1)).unsqueeze(0).to(self.device)
        return tensor, ratio

    def _extract_boxes(
        self,
        text_map: np.ndarray,
        link_map: np.ndarray,
        ratio: float,
        orig_w: int,
        orig_h: int,
    ) -> list[TextBox]:
        _, text_score = cv2.threshold(text_map, self.cfg.craft_low_text, 1.0, cv2.THRESH_BINARY)
        _, link_score = cv2.threshold(link_map, self.cfg.craft_link_threshold, 1.0, cv2.THRESH_BINARY)

        combined = np.clip(text_score + link_score, 0.0, 1.0).astype(np.uint8)
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(combined, connectivity=4)

        boxes: list[TextBox] = []
        scale = 2.0 / max(ratio, 1e-6)  # CRAFT output stride = 2

        for k in range(1, n_labels):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < 10:
                continue

            component_mask = labels == k
            max_text_score = float(np.max(text_map[component_mask]))
            if max_text_score < self.cfg.craft_text_threshold:
                continue

            x, y, bw, bh = (
                int(stats[k, cv2.CC_STAT_LEFT]),
                int(stats[k, cv2.CC_STAT_TOP]),
                int(stats[k, cv2.CC_STAT_WIDTH]),
                int(stats[k, cv2.CC_STAT_HEIGHT]),
            )

            segmap = np.zeros_like(text_map, dtype=np.uint8)
            segmap[component_mask] = 255
            segmap[np.logical_and(link_score == 1, text_score == 0)] = 0

            niter = int(math.sqrt(area * min(bw, bh) / float(bw * bh)) * 2)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1 + niter, 1 + niter))
            segmap = cv2.dilate(segmap, kernel)

            np_contours = np.roll(np.array(np.where(segmap != 0)), 1, axis=0).T.reshape(-1, 2).astype(np.float32)
            if len(np_contours) < 4:
                continue

            rect = cv2.minAreaRect(np_contours)
            quad = cv2.boxPoints(rect).astype(np.float32) * scale
            quad[:, 0] = np.clip(quad[:, 0], 0.0, float(orig_w - 1))
            quad[:, 1] = np.clip(quad[:, 1], 0.0, float(orig_h - 1))
            quad = order_quad_points(quad)
            boxes.append(TextBox(quad=quad, det_score=max_text_score))

        return boxes

    def detect(self, image: np.ndarray) -> DetectionResult:
        if image is None or image.size == 0:
            return DetectionResult(boxes=[], heatmap=None, inference_ms=0.0)

        t0 = time.perf_counter()
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        orig_h, orig_w = bgr.shape[:2]

        tensor, ratio = self._preprocess(bgr)
        with torch.no_grad():
            y, _ = self.model(tensor)

        score_text = np.clip(y[0, :, :, 0].detach().cpu().numpy(), 0.0, 1.0)
        score_link = np.clip(y[0, :, :, 1].detach().cpu().numpy(), 0.0, 1.0)

        # Crop valid region before padding to avoid edge artifacts
        valid_h = min(score_text.shape[0], int(math.ceil(orig_h * ratio / 2.0)))
        valid_w = min(score_text.shape[1], int(math.ceil(orig_w * ratio / 2.0)))
        score_text = score_text[:valid_h, :valid_w]
        score_link = score_link[:valid_h, :valid_w]

        boxes = self._extract_boxes(score_text, score_link, ratio, orig_w, orig_h)

        heatmap_u8 = (cv2.resize(score_text, (orig_w, orig_h)) * 255.0).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return DetectionResult(boxes=boxes, heatmap=heatmap, inference_ms=elapsed_ms)
