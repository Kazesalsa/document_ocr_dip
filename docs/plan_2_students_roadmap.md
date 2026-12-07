# Kế hoạch Phân công Nhóm 2 Sinh viên & Lộ trình 5 Giai đoạn

Áp dụng cho phiếu điểm 330đ (`Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx`):
- **Tối đa 100 điểm/SV**, **tối đa 40 điểm/SV ở mỗi mục** (Mục 1, 2, 3).
- **Mỗi ý con (`1.1` → `3.5`) chỉ đúng 1 SV trình bày vấn đáp.**
- Bộ dữ liệu thực tế đã có sẵn tại `/home/tan_tai/Documents/XLAS/data/`:
  - **ICDAR 2015** (`archive/` — 1.000 ảnh biển hiệu/cảnh tự nhiên): **Dataset chính** (chia **700 Train / 150 Val / 150 Test**).
  - **FUNSD** (`dataset/` — 199 ảnh giấy tờ/biểu mẫu) & **SROIE 2019** (`SROIE2019/` — hóa đơn bán lẻ): **Dataset mở rộng** cho Mục 2.5 & Demo (đủ cả 3 nhóm *giấy tờ – hóa đơn – biển quảng cáo*).

---

## 1. Bảng phân công nhiệm vụ & điểm vấn đáp (50 / 50)

| Hạng mục | **SV 1 — Xử lý ảnh số (DIP), Dữ liệu & Cải tiến** | **SV 2 — Mô hình AI (EAST/CRAFT/CRNN), Đánh giá & Demo** |
| :--- | :--- | :--- |
| **Mục 1** *(Trần 40đ/SV)* | `1.1` (20) Phân tích 3 loại ảnh đầu vào & Sơ đồ pipeline<br>`1.2` (20) Tiền xử lý DIP (Spatial/Frequency/Geometry + ảnh Trước/Sau)<br>`1.4` (20) Cải tiến 4-point ROI Rectification & Hybrid DIP<br>*Đăng ký 60đ → **Trần 40đ*** | `1.3` (30) Cài EAST, CRAFT, Tesseract, CRNN + Fine-tune CRNN<br>`1.5` (20) Web Demo Streamlit (Ảnh / Camera / Video + ảnh trung gian)<br>*Đăng ký 50đ → **Trần 40đ*** |
| **Mục 2** *(Trần 40đ/SV)* | `2.1` (20) Chuẩn hóa dữ liệu ICDAR 2015 (700/150/150), FUNSD, SROIE & EDA<br>`2.4` (20) Baseline cổ điển MSER & So sánh Baseline<br>`2.5` (25) Ablation Study, Stress Test & Đánh giá chéo trên FUNSD/SROIE<br>*Đăng ký 65đ → **Trần 40đ*** | `2.2` (25) Độ đo chuẩn ICDAR (Polygon IoU, P/R/F1, CER, Word Acc, FPS)<br>`2.3` (20) Character Confusion Matrix & Phân tích ảnh đúng/sai<br>*Đăng ký 45đ → **Trần 40đ*** |
| **Mục 3** *(Trần 40đ/SV)* | `3.1` (25) Viết khung báo cáo: Ch. 1, 2 (Lý thuyết DIP), 3 (Dataset), 7 (Kết luận)<br>`3.4` (20) Trích dẫn & Tài liệu tham khảo chuẩn IEEE (Ch. 8)<br>*Đăng ký 45đ → **Trần 40đ*** | `3.2` (20) Viết Ch. 2 (Lý thuyết AI), 4 (Mô hình & Pseudo-code), 5 (Thực nghiệm), 6 (Demo)<br>`3.3` (25) Toàn bộ hình ảnh, sơ đồ, bảng biểu 300-DPI có đánh số<br>`3.5` (20) Chuẩn hóa định dạng học thuật toàn báo cáo ($\ge 40$ trang)<br>*Đăng ký 65đ → **Trần 40đ*** |
| **Tổng điểm tối đa** | **40 + 40 + 40 → 100 / 100đ** | **40 + 40 + 40 → 100 / 100đ** |
| **File code phụ trách** | `src/dip/*`, `src/detectors/mser_baseline.py`, `scripts/prepare_data.py`, `scripts/generate_report_figures.py`, `src/evaluation/{perturbations,run_ablation}.py` | `src/detectors/{east,craft}_detector.py`, `src/recognizers/*`, `src/pipeline.py`, `src/evaluation/{icdar_io,metrics,run_benchmark}.py`, `app.py` |

---

## 2. Lộ trình thực hiện 5 giai đoạn (Làm xong từng giai đoạn mới Merge vào `main`)

### Giai đoạn 0 — Khởi tạo Repo (Ngày 1 — Làm chung)
- Tạo **1 commit gốc duy nhất** trên `main` gồm bộ khung (`configs/`, `base.py`, `requirements.txt`, `docs/`, `.gitignore`) và push lên GitHub.
- Cả 2 cùng cài `.venv` và chạy `python scripts/download_assets.py` để có weights trên máy.

### Giai đoạn 1 — Dữ liệu & Cài đặt mô hình độc lập (Tuần 1)
- **SV 1 (`feat/sv1-data-eda`):**
  - Viết script chuẩn hóa **ICDAR 2015** (`700 Train / 150 Val / 150 Test`), cắt vùng chữ cho CRNN, trích mẫu kiểm thử từ **FUNSD** (giấy tờ) và **SROIE 2019** (hóa đơn).
  - Vẽ biểu đồ phân bố EDA (`2.1`), viết phân tích đặc điểm ảnh & vẽ sơ đồ pipeline (`1.1`).
- **SV 2 (`feat/sv2-models`):**
  - Cài đặt và test chạy độc lập 4 mô hình theo interface `base.py`: **EAST** (`cv2.dnn`), **CRAFT** (PyTorch), **Tesseract 5** (`eng`/`vie`) và **CRNN ONNX** (`1.3`).
- **Chốt GĐ 1 (PR & Merge #1 vào `main`):** Có dữ liệu đã chia sạch + EDA + 4 model chạy độc lập không lỗi.

### Giai đoạn 2 — Tiền xử lý DIP, Baseline & Train CRNN (Tuần 2)
- **SV 1 (`feat/sv1-dip-baseline`):**
  - Code bộ tiền xử lý **Lecture 3–4**: `Gamma`, `Negative`, `LAB-CLAHE`, `Bilateral/Median`, `Sauvola`, `2D FFT / GLPF / Highboost / Homomorphic`, `Canny Document Warp`, `Hough Deskew` (`1.2`).
  - Xuất hình Trước/Sau 300-DPI & code baseline cổ điển **MSER** (`2.4`).
- **SV 2 (`feat/sv2-pipeline-train`):**
  - Code `src/pipeline.py` ghép 2 giai đoạn + sắp xếp dòng đọc tự nhiên.
  - Code & chạy **fine-tune PyTorch CRNN (+ CTC)** trên tập crop 700/150 của ICDAR 2015 bằng Google Colab GPU $\rightarrow$ xuất `crnn_finetuned.pth` và biểu đồ **Loss & Accuracy** *(bắt buộc theo `YeuCau_DoAn_XuLyAnh.pdf`)*.
- **Chốt GĐ 2 (PR & Merge #2 vào `main`):** Pipeline chạy End-to-End hoàn chỉnh + có đủ biểu đồ Loss/Accuracy.

### Giai đoạn 3 — Cải tiến & Xây dựng App Demo (Tuần 3)
- **SV 1 (`feat/sv1-improvements`):**
  - Cài đặt cải tiến **4-point Perspective ROI Rectification** (`warpPerspective` 4 đỉnh + padding 8% + auto-rotate chữ dọc + Bicubic upscale) và nhánh Sauvola + tự đảo Negative cho Tesseract (`1.4`).
- **SV 2 (`feat/sv2-metrics-demo`):**
  - Code bộ đánh giá chuẩn ICDAR (`Polygon IoU`, Det/E2E F1, Word Acc, CER, $1-\text{NED}$, Character Confusion Matrix) (`2.2`).
  - Code Web Demo **Streamlit (`app.py`)** hỗ trợ **Ảnh / Camera / Video**, bật-tắt các bước DIP và hiển thị đầy đủ ảnh trung gian (`1.5`).
- **Chốt GĐ 3 (PR & Merge #3 vào `main`):** App Demo chạy mượt đủ 3 chế độ + cải tiến hoạt động rõ rệt.

### Giai đoạn 4 — Thực nghiệm, Benchmark, Ablation & Stress Test (Tuần 4)
- **SV 1 (`feat/sv1-ablation-stress`):**
  - Chạy **Ablation Study** (A0 gốc → +Warp 4 đỉnh → +CLAHE → +Bilateral/Homomorphic).
  - Chạy **Stress Test** (Gamma sáng/tối, nhiễu Gaussian, Motion Blur, xoay góc, giảm phân giải) và kiểm thử mở rộng trên ảnh **FUNSD** (giấy tờ) & **SROIE 2019** (hóa đơn) (`2.4`, `2.5`).
- **SV 2 (`feat/sv2-benchmark-error`):**
  - Chạy **Benchmark 5 cấu hình** (`MSER+Tesseract`, `EAST+Tesseract`, `EAST+CRNN`, `CRAFT+Tesseract`, `CRAFT+CRNN+HybridDIP`) trên 150 ảnh Test ICDAR 2015 (`2.2`).
  - Xuất **Character Confusion Matrix**, tổng hợp ảnh Đúng/Sai và phân tích nguyên nhân lỗi (`2.3`).
- **Chốt GĐ 4 (PR & Merge #4 vào `main`):** Đủ toàn bộ bảng CSV & biểu đồ 300-DPI trong `outputs/`.

### Giai đoạn 5 — Viết Báo cáo 8 chương (≥ 40 trang), Slide & Tập vấn đáp (Tuần 5)
- **SV 1:** Viết Ch. 1, 2 (phần DIP), 3 (Dataset), 7 (Kết luận), 8 (Tài liệu tham khảo **IEEE**).
- **SV 2:** Viết Ch. 2 (phần EAST/CRAFT/CRNN/Tesseract), 4 (Mô hình & Pseudo-code), 5 (Thực nghiệm), 6 (Demo); chuẩn hóa Hình/Bảng và format học thuật toàn báo cáo.
- **Chốt GĐ 5:** Gộp báo cáo đủ $\ge 40$ trang, làm slide, test demo live với ảnh từ cả 3 bộ (*ICDAR 2015, FUNSD, SROIE 2019*) và tập vấn đáp đúng mục đã đăng ký.
