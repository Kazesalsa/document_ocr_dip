"""Lightweight CPU unit & integration tests for SV 2 Phase 2 (Pipeline + PyTorch CRNN).

No heavy model training runs on the user's laptop — the training smoke test runs
a single tiny batch (4 synthetic crops, 1 epoch, hidden_size=32) in < 1 second on CPU
purely to verify end-to-end tensor shapes, CTC loss, checkpoint I/O, and plotting.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch

from configs.default_config import DetectorConfig, DIPConfig, PipelineConfig, RecognizerConfig
from scripts.train_crnn import train_crnn
from src.detectors.base import TextBox
from src.pipeline import OCRPipeline, draw_ocr_results, sort_boxes_reading_order
from src.recognizers.crnn_pytorch import CRNNNet, CRNNPyTorchRecognizer, CTCLabelConverter


def _make_multiline_scene_image() -> np.ndarray:
    img = np.full((340, 680, 3), 245, dtype=np.uint8)
    cv2.putText(img, "OPEN", (70, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 5, cv2.LINE_AA)
    cv2.putText(img, "NOW", (360, 120), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 5, cv2.LINE_AA)
    cv2.putText(img, "HOTEL", (120, 260), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (20, 20, 20), 5, cv2.LINE_AA)
    return img


def _make_word_crop(word: str) -> np.ndarray:
    img = np.full((48, 160, 3), 255, dtype=np.uint8)
    cv2.putText(img, word, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 2, cv2.LINE_AA)
    return img


def test_ctc_label_converter_encode_and_decode() -> None:
    converter = CTCLabelConverter()
    assert converter.clean_text("  HeLLo-2026! ") == "hello2026"

    targets, lengths = converter.encode_batch(["ab", "24h"])
    assert lengths.tolist() == [2, 3]
    assert targets.tolist() == [
        converter.char_to_idx["a"],
        converter.char_to_idx["b"],
        converter.char_to_idx["2"],
        converter.char_to_idx["4"],
        converter.char_to_idx["h"],
    ]

    # Craft logits (T=7, B=1, C=37) spelling: h, h, blank, i, i, blank, i -> "hii"
    c = converter.num_classes
    logits = torch.full((7, 1, c), -10.0)
    seq = [
        converter.char_to_idx["h"],
        converter.char_to_idx["h"],
        0,
        converter.char_to_idx["i"],
        converter.char_to_idx["i"],
        0,
        converter.char_to_idx["i"],
    ]
    for t, idx in enumerate(seq):
        logits[t, 0, idx] = 10.0

    text, conf = converter.decode_greedy(logits)[0]
    assert text == "hii"
    assert conf > 0.99


def test_sort_boxes_reading_order_multiline() -> None:
    def _box(x1: int, y1: int, x2: int, y2: int, text: str) -> TextBox:
        quad = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        return TextBox(quad=quad, text=text)

    # Shuffled order across 2 lines (with slight vertical jitter on line 1)
    boxes = [
        _box(200, 150, 320, 190, "WORLD"),
        _box(300, 26, 420, 66, "LINE1_B"),
        _box(40, 155, 160, 195, "HELLO"),
        _box(50, 20, 180, 60, "LINE1_A"),
    ]
    lines = sort_boxes_reading_order(boxes)
    assert len(lines) == 2
    assert [b.text for b in lines[0]] == ["LINE1_A", "LINE1_B"]
    assert [b.text for b in lines[1]] == ["HELLO", "WORLD"]


def test_crnn_net_output_shape() -> None:
    model = CRNNNet(num_classes=37, hidden_size=64)
    x = torch.randn(2, 1, 32, 100)
    logits = model(x)
    assert logits.shape == (CRNNNet.sequence_length_for_width(100), 2, 37)


def test_pipeline_end_to_end_east_tesseract() -> None:
    cfg = PipelineConfig(
        dip=DIPConfig(enable_clahe=True, use_perspective_roi=True),
        detector=DetectorConfig(name="east", east_conf_threshold=0.3),
        recognizer=RecognizerConfig(name="tesseract", tesseract_lang="eng", tesseract_psm=7),
        device="cpu",
    )
    pipeline = OCRPipeline(cfg)
    result = pipeline.run(_make_multiline_scene_image())

    assert len(result.boxes) >= 2
    assert len(result.lines) >= 2
    assert result.annotated_image is not None
    assert "detector_heatmap" in result.intermediates
    assert "preprocessed_final" in result.intermediates
    assert result.fps > 0.0
    assert "OPEN" in result.full_text.upper() or "HOTEL" in result.full_text.upper()

    drawn = draw_ocr_results(result.preprocessed_image, result.boxes)
    assert drawn.shape == result.preprocessed_image.shape


def test_pipeline_end_to_end_east_crnn_onnx() -> None:
    cfg = PipelineConfig(
        dip=DIPConfig(enable_clahe=True, use_perspective_roi=True),
        detector=DetectorConfig(name="east", east_conf_threshold=0.3),
        recognizer=RecognizerConfig(name="crnn_onnx"),
        device="cpu",
    )
    pipeline = OCRPipeline(cfg)
    result = pipeline.run(_make_multiline_scene_image())

    assert len(result.boxes) >= 2
    assert len(result.roi_samples) == len(result.boxes)
    joined = result.full_text.lower()
    assert "open" in joined or "hotel" in joined


def test_train_crnn_tiny_cpu_smoke_and_load_checkpoint(tmp_path: Path) -> None:
    """Verify training loop, checkpoint saving, plotting, and CRNNPyTorchRecognizer loading."""
    crops_dir = tmp_path / "crnn_crops"
    (crops_dir / "train").mkdir(parents=True)
    (crops_dir / "val").mkdir(parents=True)

    train_words = ["open", "exit", "sale", "cafe"]
    val_words = ["open", "sale"]

    with open(crops_dir / "train_labels.tsv", "w", encoding="utf-8") as f:
        for i, word in enumerate(train_words):
            rel = f"train/w_{i}.png"
            cv2.imwrite(str(crops_dir / rel), _make_word_crop(word))
            f.write(f"{rel}\t{word}\n")

    with open(crops_dir / "val_labels.tsv", "w", encoding="utf-8") as f:
        for i, word in enumerate(val_words):
            rel = f"val/v_{i}.png"
            cv2.imwrite(str(crops_dir / rel), _make_word_crop(word))
            f.write(f"{rel}\t{word}\n")

    weights_out = tmp_path / "crnn_finetuned.pth"
    history_csv = tmp_path / "history.csv"
    plot_png = tmp_path / "curves.png"

    history = train_crnn(
        crops_dir=crops_dir,
        output_weights=weights_out,
        history_csv=history_csv,
        plot_path=plot_png,
        epochs=1,
        batch_size=2,
        hidden_size=32,
        pretrain_synthetic=2,
        pretrain_epochs=1,
        device_name="cpu",
        num_workers=0,
        augment=False,
    )

    assert len(history) == 2  # 1 pretrain + 1 finetune
    assert weights_out.exists()
    assert history_csv.exists()
    assert plot_png.exists()

    rec = CRNNPyTorchRecognizer(
        RecognizerConfig(name="crnn_pytorch", crnn_pytorch_weights=weights_out),
        device="cpu",
    )
    out = rec.recognize(_make_word_crop("open"))
    assert isinstance(out.text, str)
    assert 0.0 <= out.confidence <= 1.0
    assert out.processed_roi is not None and out.processed_roi.shape == (32, 100)
