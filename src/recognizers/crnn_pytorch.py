"""PyTorch CRNN (+ CTC) architecture, label codec, and OCR recognizer wrapper.

Reference architecture:
    Shi et al., "An End-to-End Trainable Neural Network for Image-based Sequence
    Recognition and Its Application to Scene Text Recognition", IEEE TPAMI 2017.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from configs.default_config import RecognizerConfig
from src.recognizers.base import BaseRecognizer, RecognitionResult

DEFAULT_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"


def preprocess_crnn_roi(
    roi: np.ndarray,
    img_height: int = 32,
    img_width: int = 100,
) -> tuple[torch.Tensor, np.ndarray]:
    """Convert a BGR/Gray ROI into normalized CRNN tensor (1, H, W) in [-1, 1].

    Shared by both training (`scripts/train_crnn.py`) and inference (`CRNNPyTorchRecognizer`)
    to guarantee identical preprocessing.
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY) if roi.ndim == 3 else roi
    h, w = gray.shape[:2]
    interp = cv2.INTER_CUBIC if (h < img_height or w < img_width) else cv2.INTER_AREA
    resized = cv2.resize(gray, (int(img_width), int(img_height)), interpolation=interp)

    norm = (resized.astype(np.float32) / 127.5) - 1.0
    tensor = torch.from_numpy(norm).unsqueeze(0)  # (1, H, W)
    return tensor, resized


class CTCLabelConverter:
    """Maps text strings to CTC integer targets and decodes CTC logits greedily.

    Index 0 is reserved for the CTC <blank> token.
    Indices 1..len(alphabet) correspond to characters in `alphabet`.
    """

    def __init__(self, alphabet: str = DEFAULT_ALPHABET) -> None:
        self.alphabet = alphabet
        self.blank_idx = 0
        self.char_to_idx: dict[str, int] = {ch: i + 1 for i, ch in enumerate(alphabet)}
        self.idx_to_char: dict[int, str] = {i + 1: ch for i, ch in enumerate(alphabet)}

    @property
    def num_classes(self) -> int:
        return len(self.alphabet) + 1

    def clean_text(self, text: str) -> str:
        """Normalize text to lowercase and retain only characters in `alphabet`."""
        return "".join(ch for ch in text.strip().lower() if ch in self.char_to_idx)

    def encode_single(self, text: str) -> list[int]:
        cleaned = self.clean_text(text)
        return [self.char_to_idx[ch] for ch in cleaned]

    def encode_batch(self, texts: Sequence[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode a batch of strings into concatenated 1D targets and target lengths."""
        encoded_list: list[int] = []
        lengths: list[int] = []
        for text in texts:
            ids = self.encode_single(text)
            encoded_list.extend(ids)
            lengths.append(len(ids))
        targets = torch.tensor(encoded_list, dtype=torch.long)
        target_lengths = torch.tensor(lengths, dtype=torch.long)
        return targets, target_lengths

    def decode_greedy(self, logits: torch.Tensor) -> list[tuple[str, float]]:
        """Greedy CTC decoding for logits of shape (T, B, C).

        Returns a list of (decoded_text, mean_char_confidence) of length B.
        """
        if logits.ndim != 3:
            raise ValueError(f"Expected logits shape (T, B, C), got {tuple(logits.shape)}")

        probs = F.softmax(logits.detach(), dim=2)
        max_probs, pred_indices = probs.max(dim=2)  # (T, B)
        pred_indices_np = pred_indices.cpu().numpy()
        max_probs_np = max_probs.cpu().numpy()

        time_steps, batch_size = pred_indices_np.shape
        results: list[tuple[str, float]] = []

        for b in range(batch_size):
            chars: list[str] = []
            confs: list[float] = []
            prev_idx = self.blank_idx
            for t in range(time_steps):
                idx = int(pred_indices_np[t, b])
                if idx != self.blank_idx and idx != prev_idx:
                    ch = self.idx_to_char.get(idx)
                    if ch is not None:
                        chars.append(ch)
                        confs.append(float(max_probs_np[t, b]))
                prev_idx = idx
            text = "".join(chars)
            conf = float(sum(confs) / len(confs)) if confs else 0.0
            results.append((text, conf))

        return results


class _BidirectionalLSTM(nn.Module):
    def __init__(self, in_features: int, hidden_size: int, out_features: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.rnn = nn.LSTM(in_features, hidden_size, bidirectional=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.linear = nn.Linear(hidden_size * 2, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        recurrent, _ = self.rnn(x)  # (T, B, 2*H)
        recurrent = self.dropout(recurrent)
        return self.linear(recurrent)  # (T, B, out_features)


class CRNNNet(nn.Module):
    """Standard 7-layer VGG-style CNN + 2-layer BiLSTM network for CTC text recognition.

    For input shape (B, 1, 32, W), output shape is (T, B, num_classes) where T = W // 4 + 1.
    For W = 100, T = 26.
    """

    def __init__(self, num_classes: int, hidden_size: int = 256, in_channels: int = 1) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.hidden_size = hidden_size

        self.cnn = nn.Sequential(
            # Block 1: (1, 32, W) -> (64, 16, W/2)
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 2: (64, 16, W/2) -> (128, 8, W/4)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Block 3: (128, 8, W/4) -> (256, 4, W/4)
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 1), padding=(0, 1)),
            # Block 4: (256, 4, W/4+1) -> (512, 2, W/4+2)
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 1), padding=(0, 1)),
            # Block 5: (512, 2, W/4+2) -> (512, 1, W/4+1)
            nn.Conv2d(512, 512, kernel_size=2, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )

        self.rnn = nn.Sequential(
            _BidirectionalLSTM(512, hidden_size, hidden_size, dropout=0.1),
            _BidirectionalLSTM(hidden_size, hidden_size, num_classes, dropout=0.0),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.cnn(x)  # (B, 512, 1, T)
        if conv.size(2) != 1:
            conv = F.adaptive_avg_pool2d(conv, (1, conv.size(3)))
        seq = conv.squeeze(2).permute(2, 0, 1)  # (T, B, 512)
        logits = self.rnn(seq)  # (T, B, num_classes)
        return logits

    @staticmethod
    def sequence_length_for_width(img_width: int) -> int:
        """Compute CTC time-step length T produced for a given input width."""
        return (img_width // 4) + 1


class CRNNPyTorchRecognizer(BaseRecognizer):
    """OCR recognizer backed by fine-tuned PyTorch CRNN (+ CTC) weights."""

    name = "crnn_pytorch"

    def __init__(self, config: RecognizerConfig | None = None, device: str = "auto") -> None:
        self.cfg = config or RecognizerConfig(name="crnn_pytorch")
        weights_path = Path(self.cfg.crnn_pytorch_weights)
        if not weights_path.exists():
            raise FileNotFoundError(
                f"Khong tim thay weights CRNN PyTorch tai '{weights_path}'. "
                "Hay chay fine-tune tren Google Colab bang 'notebooks/02_train_crnn_colab.ipynb' "
                "hoac 'python scripts/train_crnn.py' roi dat file .pth vao thu muc weights/."
            )

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        checkpoint = torch.load(weights_path, map_location=self.device, weights_only=True)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            alphabet = str(checkpoint.get("alphabet", self.cfg.crnn_alphabet))
            hidden_size = int(checkpoint.get("hidden_size", 256))
            self.img_height = int(checkpoint.get("img_height", self.cfg.crnn_img_height))
            self.img_width = int(checkpoint.get("img_width", self.cfg.crnn_img_width))
        else:
            state_dict = checkpoint
            alphabet = self.cfg.crnn_alphabet
            hidden_size = 256
            self.img_height = int(self.cfg.crnn_img_height)
            self.img_width = int(self.cfg.crnn_img_width)

        self.converter = CTCLabelConverter(alphabet=alphabet)
        self.model = CRNNNet(num_classes=self.converter.num_classes, hidden_size=hidden_size)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def recognize(self, roi: np.ndarray) -> RecognitionResult:
        if roi is None or roi.size == 0 or roi.shape[0] < 2 or roi.shape[1] < 2:
            return RecognitionResult(text="", confidence=0.0, processed_roi=roi)

        tensor, resized = preprocess_crnn_roi(roi, self.img_height, self.img_width)
        batch = tensor.unsqueeze(0).to(self.device)  # (1, 1, H, W)
        logits = self.model(batch)  # (T, 1, C)
        text, confidence = self.converter.decode_greedy(logits)[0]
        return RecognitionResult(text=text, confidence=confidence, processed_roi=resized)
