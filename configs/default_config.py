"""Central configuration for the Document & Scene Text Detection + OCR project."""

from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ICDAR15_DIR = DATA_DIR / "icdar2015"
FUNSD_DIR = DATA_DIR / "funsd"
SROIE_DIR = DATA_DIR / "sroie2019"
CRNN_CROPS_DIR = DATA_DIR / "crnn_crops"
WEIGHTS_DIR = PROJECT_ROOT / "weights"
TESSDATA_DIR = WEIGHTS_DIR / "tessdata"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


@dataclass
class DIPConfig:
    """Parameters for Digital Image Processing (spatial, frequency, geometry)."""

    # Document-level geometric correction (useful for photographed receipts/papers)
    enable_doc_warp: bool = False
    enable_deskew: bool = False

    # Spatial / illumination enhancement (Lecture 3)
    denoise_method: str = "none"  # none | bilateral | median | gaussian | nlmeans
    denoise_strength: int = 5
    gamma: float = 1.0  # < 1 brightens dark images, > 1 darkens overexposed images
    enable_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_size: int = 8

    # Frequency-domain enhancement (Lecture 4)
    enable_homomorphic: bool = False
    homomorphic_gamma_l: float = 0.5
    homomorphic_gamma_h: float = 1.6
    homomorphic_d0: float = 30.0
    enable_sharpen: bool = False
    sharpen_amount: float = 0.8

    # ROI-level rectification before OCR (Improvement - Rubric 1.4)
    use_perspective_roi: bool = True
    roi_padding_ratio: float = 0.08
    roi_min_height: int = 32
    auto_rotate_vertical_roi: bool = True

    # Binarization specifically before Tesseract
    tesseract_binarize: str = "sauvola"  # none | otsu | adaptive_gaussian | sauvola
    auto_invert_dark_bg: bool = True


@dataclass
class DetectorConfig:
    """Parameters for text detectors (MSER, EAST, CRAFT)."""

    name: str = "east"  # mser | east | craft

    # EAST parameters (OpenCV DNN)
    east_weights: Path = field(default_factory=lambda: WEIGHTS_DIR / "frozen_east_text_detection.pb")
    east_input_width: int = 640
    east_input_height: int = 640
    east_conf_threshold: float = 0.5
    east_nms_threshold: float = 0.4

    # CRAFT parameters (PyTorch)
    craft_weights: Path = field(default_factory=lambda: WEIGHTS_DIR / "craft_mlt_25k.pth")
    craft_text_threshold: float = 0.7
    craft_link_threshold: float = 0.4
    craft_low_text: float = 0.4
    craft_canvas_size: int = 1280
    craft_mag_ratio: float = 1.5
    craft_poly: bool = False

    # MSER baseline parameters (Classical DIP)
    mser_delta: int = 5
    mser_min_area: int = 30
    mser_max_area: int = 12000
    mser_merge_dilation: tuple[int, int] = (15, 5)


@dataclass
class RecognizerConfig:
    """Parameters for OCR recognizers (Tesseract, CRNN ONNX, CRNN PyTorch)."""

    name: str = "tesseract"  # tesseract | crnn_onnx | crnn_pytorch

    # Tesseract 5 parameters
    tesseract_lang: str = "eng"  # eng | vie | eng+vie
    tesseract_psm: int = 7  # 7 = single text line, 8 = single word
    tesseract_oem: int = 3
    tessdata_dir: Path = field(default_factory=lambda: TESSDATA_DIR)

    # CRNN parameters
    crnn_onnx_weights: Path = field(
        default_factory=lambda: WEIGHTS_DIR / "text_recognition_CRNN_EN_2021sep.onnx"
    )
    crnn_pytorch_weights: Path = field(default_factory=lambda: WEIGHTS_DIR / "crnn_finetuned.pth")
    crnn_img_height: int = 32
    crnn_img_width: int = 100
    crnn_alphabet: str = "0123456789abcdefghijklmnopqrstuvwxyz"


@dataclass
class PipelineConfig:
    """End-to-end configuration combining DIP, Detector, and Recognizer."""

    dip: DIPConfig = field(default_factory=DIPConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    recognizer: RecognizerConfig = field(default_factory=RecognizerConfig)
    device: str = "auto"  # auto | cpu | cuda
    min_box_area: int = 64
    merge_lines: bool = True
