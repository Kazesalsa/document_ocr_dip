"""Streamlit Web Demo for Document & Scene Text Detection + OCR (SV 2 — Phase 3, Rubric 1.5).

Features:
- 3 input modes: Static Image (Upload / Sample), Camera (`st.camera_input`), and Video Upload
- Full toggleable DIP preprocessing controls (Spatial, Frequency, Geometry, 4-point ROI Rectification)
- Switchable Detectors (EAST / CRAFT / MSER) & Recognizers (Tesseract 5 / CRNN ONNX / CRNN PyTorch)
- Intermediate DIP images, Detector Heatmap, per-word ROI before/after inspection, FPS & latency KPIs
- Optional Ground-Truth `.txt`/`.json` upload for live ICDAR 2015 evaluation (Det F1, E2E F1, CER, 1-NED)

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.default_config import (  # noqa: E402
    DetectorConfig,
    DIPConfig,
    PipelineConfig,
    RecognizerConfig,
    WEIGHTS_DIR,
)
from src.evaluation.icdar_io import load_ground_truth  # noqa: E402
from src.evaluation.metrics import aggregate_evaluation, evaluate_sample  # noqa: E402
from src.pipeline import (  # noqa: E402
    OCRPipeline,
    PipelineResult,
    build_detector,
    build_recognizer,
)


# ---------------------------------------------------------------------------
# Pure Helper Functions (Testable without Streamlit runtime)
# ---------------------------------------------------------------------------
def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert BGR or grayscale OpenCV image to RGB for Streamlit display."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def decode_uploaded_image(raw_bytes: bytes) -> np.ndarray | None:
    """Decode uploaded image bytes into a BGR uint8 numpy array."""
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    if arr.size == 0:
        return None
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return img


def generate_demo_sample_image(kind: str = "signboard") -> np.ndarray:
    """Generate a clean synthetic BGR test image so Demo works even without local dataset files."""
    if kind == "receipt":
        img = np.full((520, 420, 3), 240, dtype=np.uint8)
        lines = [
            ("FRESH MART RECEIPT", (48, 65), 0.9, 2),
            ("DATE: 2026-12-14", (48, 125), 0.72, 2),
            ("COFFEE LATTE   45000", (48, 195), 0.72, 2),
            ("BREAD ROLL     22000", (48, 250), 0.72, 2),
            ("TOTAL          67000", (48, 330), 0.85, 2),
            ("THANK YOU", (115, 420), 0.95, 2),
        ]
        for text, org, scale, thick in lines:
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), thick, cv2.LINE_AA)
        return img

    # Default: Natural signboard with uneven lighting + slight contrast challenge
    img = np.full((420, 760, 3), (35, 55, 85), dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (700, 350), (230, 235, 240), thickness=-1)
    cv2.rectangle(img, (60, 60), (700, 350), (20, 40, 70), thickness=6)
    cv2.putText(img, "OPEN 24 HOURS", (125, 165), cv2.FONT_HERSHEY_SIMPLEX, 1.8, (20, 30, 60), 4, cv2.LINE_AA)
    cv2.putText(img, "COFFEE & BAKERY", (135, 255), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (30, 70, 120), 3, cv2.LINE_AA)
    cv2.putText(img, "EXIT 120M", (260, 320), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (25, 100, 45), 2, cv2.LINE_AA)
    return img


def build_preset_dip(preset: str) -> dict:
    """Return recommended DIP parameters for each of the 3 input domains."""
    if preset == "Giấy tờ / Biểu mẫu (FUNSD)":
        return {
            "enable_doc_warp": True,
            "enable_deskew": True,
            "denoise_method": "bilateral",
            "gamma": 1.0,
            "enable_clahe": True,
            "enable_homomorphic": False,
            "enable_sharpen": False,
            "use_perspective_roi": True,
            "tesseract_binarize": "sauvola",
            "auto_invert_dark_bg": True,
        }
    if preset == "Hóa đơn bán lẻ (SROIE)":
        return {
            "enable_doc_warp": True,
            "enable_deskew": True,
            "denoise_method": "median",
            "gamma": 0.9,
            "enable_clahe": True,
            "enable_homomorphic": True,
            "enable_sharpen": True,
            "use_perspective_roi": True,
            "tesseract_binarize": "sauvola",
            "auto_invert_dark_bg": True,
        }
    if preset == "Tắt DIP (Baseline gốc)":
        return {
            "enable_doc_warp": False,
            "enable_deskew": False,
            "denoise_method": "none",
            "gamma": 1.0,
            "enable_clahe": False,
            "enable_homomorphic": False,
            "enable_sharpen": False,
            "use_perspective_roi": False,
            "tesseract_binarize": "none",
            "auto_invert_dark_bg": False,
        }
    # Default: Biển hiệu / Cảnh tự nhiên (ICDAR 2015)
    return {
        "enable_doc_warp": False,
        "enable_deskew": False,
        "denoise_method": "bilateral",
        "gamma": 1.0,
        "enable_clahe": True,
        "enable_homomorphic": False,
        "enable_sharpen": False,
        "use_perspective_roi": True,
        "tesseract_binarize": "sauvola",
        "auto_invert_dark_bg": True,
    }


def serialize_pipeline_result(result: PipelineResult) -> str:
    """Serialize OCR detections and timings to UTF-8 JSON for download."""
    payload = {
        "full_text": result.full_text,
        "fps": round(result.fps, 2),
        "timings_ms": {k: round(v, 2) for k, v in result.timings_ms.items()},
        "boxes": [
            {
                "text": b.text,
                "det_score": round(float(b.det_score), 4),
                "rec_score": round(float(b.rec_score), 4),
                "quad": [[round(float(x), 1), round(float(y), 1)] for x, y in b.quad],
            }
            for b in result.boxes
        ],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Cached Model Loaders (Avoid reloading heavy weights on DIP slider tweaks)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang tải mô hình Text Detector...")
def get_cached_detector(
    name: str,
    east_conf: float,
    craft_text_thr: float,
    craft_link_thr: float,
    device: str,
):
    cfg = DetectorConfig(
        name=name,
        east_conf_threshold=east_conf,
        craft_text_threshold=craft_text_thr,
        craft_link_threshold=craft_link_thr,
    )
    return build_detector(cfg, device=device)


@st.cache_resource(show_spinner="Đang tải mô hình OCR Recognizer...")
def get_cached_recognizer(name: str, tess_lang: str, device: str):
    cfg = RecognizerConfig(name=name, tesseract_lang=tess_lang)
    return build_recognizer(cfg, device=device)


# ---------------------------------------------------------------------------
# Rendering Helpers
# ---------------------------------------------------------------------------
def render_result_dashboard(
    original_bgr: np.ndarray,
    result: PipelineResult,
    key_prefix: str = "img",
    gt_boxes=None,
) -> None:
    """Display KPI metrics, side-by-side results, DIP intermediates, ROI crops, and text export."""
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Số vùng chữ", len(result.boxes))
    k2.metric("DIP (ms)", f"{result.timings_ms.get('dip_ms', 0.0):.1f}")
    k3.metric("Detect (ms)", f"{result.timings_ms.get('detect_ms', 0.0):.1f}")
    k4.metric("OCR (ms)", f"{result.timings_ms.get('recognize_ms', 0.0):.1f}")
    k5.metric("Tốc độ (FPS)", f"{result.fps:.2f}")

    # Optional live ICDAR evaluation when Ground Truth is uploaded
    if gt_boxes:
        sample_eval = evaluate_sample(
            result.boxes,
            gt_boxes,
            latency_ms=result.timings_ms.get("total_ms", 0.0),
        )
        summary = aggregate_evaluation([sample_eval])
        st.info(
            f"**Đánh giá chuẩn ICDAR 2015:** "
            f"Det F1 = `{summary.det_f1:.3f}` (P={summary.det_precision:.3f}, R={summary.det_recall:.3f}) | "
            f"E2E F1 = `{summary.e2e_f1:.3f}` | "
            f"Word Acc = `{summary.word_accuracy:.3f}` | "
            f"CER = `{summary.cer:.3f}` | "
            f"1-NED = `{summary.one_minus_ned:.3f}`"
        )

    c_orig, c_ann = st.columns(2)
    with c_orig:
        st.subheader("Ảnh gốc")
        st.image(bgr_to_rgb(original_bgr), use_container_width=True)
    with c_ann:
        st.subheader("Kết quả Phát hiện & Nhận diện")
        ann = result.annotated_image if result.annotated_image is not None else original_bgr
        st.image(bgr_to_rgb(ann), use_container_width=True)

    # Full extracted text + download buttons
    st.subheader("Văn bản trích xuất (Theo thứ tự đọc tự nhiên)")
    st.text_area(
        "Nội dung OCR",
        value=result.full_text if result.full_text else "(Không phát hiện được văn bản)",
        height=140,
        key=f"{key_prefix}_full_text",
    )
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Tải văn bản (.txt)",
            data=result.full_text.encode("utf-8"),
            file_name=f"{key_prefix}_ocr_result.txt",
            mime="text/plain",
            key=f"{key_prefix}_dl_txt",
        )
    with d2:
        st.download_button(
            "Tải kết quả chi tiết (.json)",
            data=serialize_pipeline_result(result).encode("utf-8"),
            file_name=f"{key_prefix}_ocr_result.json",
            mime="application/json",
            key=f"{key_prefix}_dl_json",
        )

    # Intermediate DIP & Detector Heatmap visualization (Rubric 1.5)
    inter_items = [
        (k, v)
        for k, v in result.intermediates.items()
        if k != "annotated_result" and isinstance(v, np.ndarray) and v.size > 0
    ]
    if inter_items:
        with st.expander(f"Ảnh trung gian Tiền xử lý DIP & Heatmap ({len(inter_items)} bước)", expanded=True):
            cols_per_row = 3
            for i in range(0, len(inter_items), cols_per_row):
                cols = st.columns(cols_per_row)
                for col, (step_name, step_img) in zip(cols, inter_items[i : i + cols_per_row]):
                    with col:
                        st.caption(f"**{step_name}**")
                        st.image(bgr_to_rgb(step_img), use_container_width=True)

    # Per-word ROI inspection (Raw vs Rectified/Binarized OCR input)
    if result.roi_samples:
        with st.expander(f"Chi tiết từng vùng chữ ROI ({len(result.roi_samples)} vùng)", expanded=False):
            rows = [
                {
                    "STT": idx + 1,
                    "Văn bản": s.text,
                    "Độ tin cậy OCR": round(float(s.confidence), 3),
                    "Kích thước ROI": f"{s.raw_roi.shape[1]}×{s.raw_roi.shape[0]}",
                }
                for idx, s in enumerate(result.roi_samples)
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            max_show = min(12, len(result.roi_samples))
            st.caption(f"Hiển thị tối đa {max_show} ROI đầu tiên (Trái: ROI cắt/nắn phối cảnh | Phải: Đầu vào OCR):")
            for idx in range(max_show):
                s = result.roi_samples[idx]
                r1, r2, r3 = st.columns([2, 2, 3])
                with r1:
                    st.image(bgr_to_rgb(s.raw_roi), caption=f"#{idx + 1} Raw/Rectified")
                with r2:
                    st.image(bgr_to_rgb(s.ocr_roi), caption=f"#{idx + 1} OCR Input")
                with r3:
                    st.markdown(f"**`{s.text or '(trống)'}`**  \nConfidence: `{s.confidence:.3f}`")


def run_video_ocr(
    video_bytes: bytes,
    pipeline: OCRPipeline,
    frame_stride: int = 5,
    max_frames: int = 120,
) -> tuple[bytes | None, list[dict], float]:
    """Process an uploaded video frame-by-frame and return annotated MP4 bytes + log."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp_in:
        tmp_in.write(video_bytes)
        in_path = Path(tmp_in.name)

    out_path = in_path.with_name(in_path.stem + "_annotated.mp4")
    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        in_path.unlink(missing_ok=True)
        return None, [], 0.0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or max_frames

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_fps = max(1.0, src_fps / float(frame_stride))
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (width, height))

    progress = st.progress(0.0, text="Đang xử lý video...")
    records: list[dict] = []
    fps_list: list[float] = []
    frame_idx = 0
    processed = 0

    try:
        while processed < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % frame_stride == 0:
                res = pipeline.run(frame, collect_rois=False)
                ann = res.annotated_image if res.annotated_image is not None else frame
                writer.write(ann)
                fps_list.append(res.fps)
                records.append(
                    {
                        "Frame": frame_idx,
                        "Số vùng chữ": len(res.boxes),
                        "FPS": round(res.fps, 2),
                        "Văn bản": res.full_text.replace("\n", " | "),
                    }
                )
                processed += 1
                est_total = min(max_frames, max(1, total_src_frames // frame_stride))
                progress.progress(min(1.0, processed / float(est_total)), text=f"Đã xử lý {processed} frame...")
            frame_idx += 1
    finally:
        cap.release()
        writer.release()
        progress.empty()

    out_bytes = out_path.read_bytes() if out_path.exists() else None
    in_path.unlink(missing_ok=True)
    out_path.unlink(missing_ok=True)
    mean_fps = float(np.mean(fps_list)) if fps_list else 0.0
    return out_bytes, records, mean_fps


# ---------------------------------------------------------------------------
# Main Streamlit Application
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Document & Scene Text Detection + OCR (DIP + Deep Learning)",
        page_icon="🔍",
        layout="wide",
    )
    st.title("Hệ thống Phát hiện & Nhận diện Văn bản (DIP + EAST/CRAFT + CRNN/Tesseract)")
    st.caption(
        "Đồ án Xử lý ảnh số — Hỗ trợ 3 chế độ **Ảnh / Camera / Video**, bật-tắt từng bước Tiền xử lý DIP "
        "và quan sát đầy đủ ảnh trung gian."
    )

    # ---------------- Sidebar Controls ----------------
    with st.sidebar:
        st.header("1. Chọn Mô hình AI")
        det_name = st.selectbox("Text Detector", ["east", "craft", "mser"], index=0)
        rec_name = st.selectbox("OCR Recognizer", ["tesseract", "crnn_onnx", "crnn_pytorch"], index=1)
        device = st.selectbox("Thiết bị chạy (Device)", ["auto", "cpu", "cuda"], index=0)

        east_conf = 0.5
        craft_text_thr = 0.7
        craft_link_thr = 0.4
        if det_name == "east":
            east_conf = st.slider("EAST Confidence", 0.1, 0.95, 0.5, 0.05)
        elif det_name == "craft":
            craft_text_thr = st.slider("CRAFT Text Threshold", 0.2, 0.95, 0.7, 0.05)
            craft_link_thr = st.slider("CRAFT Link Threshold", 0.1, 0.9, 0.4, 0.05)

        tess_lang = "eng"
        if rec_name == "tesseract":
            tess_lang = st.selectbox("Ngôn ngữ Tesseract", ["eng", "vie", "eng+vie"], index=0)
        elif rec_name == "crnn_pytorch":
            ckpt = WEIGHTS_DIR / "crnn_finetuned.pth"
            if not ckpt.exists():
                st.warning("Chưa thấy `weights/crnn_finetuned.pth` — hãy chạy train Colab trước khi chọn `crnn_pytorch`.")

        st.divider()
        st.header("2. Tiền xử lý DIP (SV 1)")
        preset = st.selectbox(
            "Cấu hình nhanh theo loại ảnh",
            [
                "Biển hiệu / Cảnh tự nhiên (ICDAR 2015)",
                "Giấy tờ / Biểu mẫu (FUNSD)",
                "Hóa đơn bán lẻ (SROIE)",
                "Tắt DIP (Baseline gốc)",
            ],
            index=0,
        )
        p_def = build_preset_dip(preset)

        enable_doc_warp = st.checkbox("Nắn phẳng tài liệu (Document Warp)", value=p_def["enable_doc_warp"])
        enable_deskew = st.checkbox("Chỉnh nghiêng (Hough Deskew)", value=p_def["enable_deskew"])
        denoise_opts = ["none", "bilateral", "median", "gaussian", "nlmeans"]
        denoise_method = st.selectbox("Khử nhiễu (Denoise)", denoise_opts, index=denoise_opts.index(p_def["denoise_method"]))
        gamma = st.slider("Gamma Correction", 0.3, 2.5, float(p_def["gamma"]), 0.05)
        enable_clahe = st.checkbox("Tăng tương phản LAB-CLAHE", value=p_def["enable_clahe"])
        enable_homomorphic = st.checkbox("Lọc Homomorphic (Miền tần số FFT)", value=p_def["enable_homomorphic"])
        enable_sharpen = st.checkbox("Làm nét (Unsharp Mask)", value=p_def["enable_sharpen"])

        st.divider()
        st.header("3. Cải tiến ROI (Mục 1.4)")
        use_perspective_roi = st.checkbox("Nắn phối cảnh 4 đỉnh (4-point ROI Rectify)", value=p_def["use_perspective_roi"])
        bin_opts = ["sauvola", "otsu", "adaptive_gaussian", "none"]
        tesseract_binarize = st.selectbox("Nhị phân hóa ROI (Tesseract)", bin_opts, index=bin_opts.index(p_def["tesseract_binarize"]))
        auto_invert = st.checkbox("Tự đảo màu chữ sáng nền tối", value=p_def["auto_invert_dark_bg"])

    dip_cfg = DIPConfig(
        enable_doc_warp=enable_doc_warp,
        enable_deskew=enable_deskew,
        denoise_method=denoise_method,
        gamma=gamma,
        enable_clahe=enable_clahe,
        enable_homomorphic=enable_homomorphic,
        enable_sharpen=enable_sharpen,
        use_perspective_roi=use_perspective_roi,
        tesseract_binarize=tesseract_binarize,
        auto_invert_dark_bg=auto_invert,
    )
    pipe_cfg = PipelineConfig(
        dip=dip_cfg,
        detector=DetectorConfig(
            name=det_name,
            east_conf_threshold=east_conf,
            craft_text_threshold=craft_text_thr,
            craft_link_threshold=craft_link_thr,
        ),
        recognizer=RecognizerConfig(name=rec_name, tesseract_lang=tess_lang),
        device=device,
    )

    try:
        detector = get_cached_detector(det_name, east_conf, craft_text_thr, craft_link_thr, device)
        recognizer = get_cached_recognizer(rec_name, tess_lang, device)
        pipeline = OCRPipeline(config=pipe_cfg, detector=detector, recognizer=recognizer)
    except Exception as exc:
        st.error(f"Không thể khởi tạo mô hình `{det_name}` / `{rec_name}`: {exc}")
        return

    # ---------------- 3 Input Mode Tabs (Rubric 1.5) ----------------
    tab_img, tab_cam, tab_vid = st.tabs(["🖼️ Ảnh tĩnh", "📷 Camera trực tiếp", "🎬 Video"])

    with tab_img:
        u1, u2 = st.columns([2, 1])
        with u1:
            uploaded_img = st.file_uploader(
                "Tải ảnh đầu vào (.jpg, .png, .bmp)",
                type=["jpg", "jpeg", "png", "bmp"],
                key="upload_image",
            )
        with u2:
            sample_choice = st.selectbox(
                "Hoặc dùng ảnh mẫu dựng sẵn",
                ["(Không dùng)", "Biển hiệu mẫu (Signboard)", "Hóa đơn mẫu (Receipt)"],
                index=0,
            )

        uploaded_gt = st.file_uploader(
            "Tùy chọn: Tải kèm file Ground Truth (.txt ICDAR hoặc .json FUNSD) để chấm điểm trực tiếp",
            type=["txt", "json"],
            key="upload_gt",
        )

        img_bgr = None
        if uploaded_img is not None:
            img_bgr = decode_uploaded_image(uploaded_img.read())
        elif sample_choice == "Biển hiệu mẫu (Signboard)":
            img_bgr = generate_demo_sample_image("signboard")
        elif sample_choice == "Hóa đơn mẫu (Receipt)":
            img_bgr = generate_demo_sample_image("receipt")

        gt_boxes = None
        if uploaded_gt is not None:
            suffix = Path(uploaded_gt.name).suffix
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
                tf.write(uploaded_gt.read())
                tmp_gt = Path(tf.name)
            try:
                gt_boxes = load_ground_truth(tmp_gt)
            finally:
                tmp_gt.unlink(missing_ok=True)

        if img_bgr is not None:
            with st.spinner("Đang chạy Pipeline DIP → Detection → OCR..."):
                res = pipeline.run(img_bgr, collect_rois=True)
            render_result_dashboard(img_bgr, res, key_prefix="img", gt_boxes=gt_boxes)
        else:
            st.info("Hãy tải 1 ảnh lên hoặc chọn **Ảnh mẫu dựng sẵn** ở trên để chạy thử ngay.")

    with tab_cam:
        cam_file = st.camera_input("Chụp trực tiếp giấy tờ, hóa đơn hoặc biển hiệu từ webcam")
        if cam_file is not None:
            cam_bgr = decode_uploaded_image(cam_file.read())
            if cam_bgr is not None:
                with st.spinner("Đang xử lý ảnh từ Camera..."):
                    res_cam = pipeline.run(cam_bgr, collect_rois=True)
                render_result_dashboard(cam_bgr, res_cam, key_prefix="cam")

    with tab_vid:
        vid_file = st.file_uploader("Tải video (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])
        vc1, vc2 = st.columns(2)
        with vc1:
            frame_stride = st.slider("Xử lý mỗi N frame (Stride)", 1, 30, 5)
        with vc2:
            max_frames = st.slider("Số frame xử lý tối đa", 10, 300, 60, 10)

        if vid_file is not None and st.button("Chạy OCR trên Video", type="primary"):
            out_bytes, records, mean_fps = run_video_ocr(
                vid_file.read(),
                pipeline=pipeline,
                frame_stride=frame_stride,
                max_frames=max_frames,
            )
            if out_bytes:
                st.success(f"Hoàn tất! Đã xử lý **{len(records)} frame** | Tốc độ trung bình: **{mean_fps:.2f} FPS**")
                st.video(out_bytes)
                st.download_button(
                    "Tải video kết quả (.mp4)",
                    data=out_bytes,
                    file_name="ocr_video_annotated.mp4",
                    mime="video/mp4",
                )
                if records:
                    st.dataframe(pd.DataFrame(records), use_container_width=True, hide_index=True)
            else:
                st.error("Không thể đọc file video đầu vào.")


if __name__ == "__main__":
    main()
