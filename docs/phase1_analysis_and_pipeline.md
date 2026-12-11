# Giai đoạn 1 (SV 1) — Phân tích Bài toán, Đặc điểm Ảnh đầu vào & Sơ đồ Pipeline (Mục 1.1 & 2.1)

## 1. Phân tích bài toán (Đề tài 30: Text Detection & OCR)

Bài toán yêu cầu xây dựng hệ thống xử lý ảnh số tự động thực hiện **2 nhiệm vụ nối tiếp** trên ảnh chụp thực tế:
1. **Text Detection (Phát hiện vùng chữ):** Định vị chính xác các vùng chứa chữ dưới dạng **tứ giác 4 đỉnh** $(x_1, y_1, x_2, y_2, x_3, y_3, x_4, y_4)$ nhằm bao sát cả chữ nằm ngang, chữ nghiêng lẫn chữ bị biến dạng phối cảnh.
2. **Text Recognition / OCR (Nhận dạng chữ):** Chuyển đổi từng vùng chữ đã định vị thành chuỗi văn bản có cấu trúc theo đúng thứ tự đọc (trên-dưới, trái-phải).

---

## 2. Đặc điểm kỹ thuật của 3 nguồn ảnh đầu vào

Hệ thống được khảo sát và kiểm thử trên **3 tập dữ liệu thực tế** đại diện đầy đủ 3 nhóm trong mô tả đề tài (*biển quảng cáo, giấy tờ, hóa đơn*):

| Tiêu chí | **ICDAR 2015** *(Dataset chính)* | **FUNSD** *(Mở rộng — Giấy tờ)* | **SROIE 2019** *(Mở rộng — Hóa đơn)* |
| :--- | :--- | :--- | :--- |
| **Loại ảnh** | Biển quảng cáo, bảng chỉ dẫn ngoài trời (*Incidental Scene Text*) | Giấy tờ, biểu mẫu văn phòng scan (*Noisy Scanned Forms*) | Hóa đơn bán lẻ in nhiệt/giấy (*Scanned Receipts*) |
| **Định dạng & Kênh màu** | `.jpg`, 3 kênh màu RGB ($1280 \times 720$) | `.png`, 3 kênh RGB / xám (độ phân giải ~760×1000) | `.jpg`, 3 kênh RGB (nhiều kích thước khác nhau) |
| **Định dạng nhãn gốc** | Tứ giác 4 đỉnh + text / `###` (`gt_img_*.txt`) | Hộp chữ nhật `[x1,y1,x2,y2]` trong JSON (`words`) | Tứ giác 4 đỉnh + text (`box/*.txt`, có dấu phẩy) |
| **Thách thức chính** | Nền cực rối, nhiều chữ nghiêng/phối cảnh, mờ chuyển động, lóa sáng, nhiều vùng `###` không đọc được | Mật độ chữ rất dày, chữ nhỏ, nhiễu chấm hạt từ máy scan, bảng biểu và khung kẻ | Chữ in nhiệt mờ, ánh sáng không đều/bóng đổ, giấy nhăn, nhiều con số dễ nhầm (`0/O`, `5/S`, `1/I`) |
| **Vai trò trong dự án** | Chia **700 Train / 150 Val / 150 Test** (train CRNN + benchmark chính) | 50 ảnh Test đánh giá mở rộng (Mục 2.5) & Demo | 50 ảnh Test đánh giá mở rộng (Mục 2.5) & Demo |

### Thống kê định lượng thực tế (từ `scripts/run_eda.py`)

| Tập dữ liệu | Số ảnh | Định dạng | Độ phân giải | Tổng Box | Hợp lệ (Valid) | Bỏ qua (`###`) | Box/Ảnh | Từ nghiêng $>5^\circ$ |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **ICDAR 2015 — Train (70%)** | 700 | `.jpg` | $1280\times 720$ | 8,385 | 3,108 | 5,277 | 11.98 | 55.4% |
| **ICDAR 2015 — Val (15%)** | 150 | `.jpg` | $1280\times 720$ | 1,587 | 602 | 985 | 10.58 | 49.0% |
| **ICDAR 2015 — Test (15%)** | 150 | `.jpg` | $1280\times 720$ | 1,914 | 758 | 1,156 | 12.76 | 54.1% |
| **ICDAR 2015 — Tổng** | **1,000** | `.jpg` | $1280\times 720$ | **11,886** | **4,468** | **7,418** | **11.89** | **54.3%** |
| **FUNSD — Test (Giấy tờ)** | 50 | `.png` | ~754×1000 | 8,707 | 8,707 | 0 | **174.14** | 0.0% |
| **SROIE 2019 — Test (Hóa đơn)** | 50 | `.jpg` | ~854×1731 | 2,764 | 2,764 | 0 | 55.28 | 0.0% |

**Nhận xét định hướng giải pháp (ăn điểm Mục 1.1 & 2.1):**
- Trên **ICDAR 2015**, có tới **54.3% vùng chữ bị nghiêng $> 5^\circ$** và **62.4% là vùng `###` quá mờ/nhỏ** $\rightarrow$ khẳng định cần dùng detector đa hướng (**EAST / CRAFT**) kèm bước **4-point Perspective ROI Rectification** ở GĐ 3.
- **FUNSD** có mật độ chữ dày đặc (**174.14 từ/ảnh**), chữ nhỏ $\rightarrow$ cần độ phân giải đầu vào cao (CRAFT) và phóng đại Bicubic trước OCR.
- **SROIE 2019** có kích thước ảnh rất lớn và biến thiên rộng ($593\times 1008$ đến $4961\times 7016$), nền hóa đơn dễ bị bóng/mờ mực $\rightarrow$ rất phù hợp kiểm chứng **LAB-CLAHE**, **Homomorphic Filtering** và **Sauvola** ở GĐ 2.

*(Biểu đồ 300-DPI được lưu tại `outputs/eda/`: `fig_icdar2015_distributions.png`, `fig_dataset_comparison.png`, `fig_dataset_samples_gt.png`.)*

---

## 3. Sơ đồ Pipeline tổng thể (5 Giai đoạn)

```mermaid
flowchart LR
    A["1. Ảnh đầu vào\n(Ảnh / Camera / Video)\nRGB / Gray"] --> B["2. Tiền xử lý DIP\n(SV 1 — Lecture 2–4)\nCanny Doc-Warp, Hough Deskew,\nBilateral Denoise, Gamma,\nHomomorphic FFT, LAB-CLAHE"]
    B --> C["3. Text Detection\n(SV 1: MSER | SV 2: EAST, CRAFT)\nXuất tọa độ tứ giác 4 đỉnh\n+ Heatmap Score"]
    C --> D["4. Cắt & Nắn phẳng ROI\n(SV 1 — Cải tiến Mục 1.4)\n4-point warpPerspective,\nPadding 8%, Auto-Rotate,\nBicubic Upscale (+ Sauvola/Negative)"]
    D --> E["5. Text Recognition (OCR)\n(SV 2)\nTesseract 5 LSTM\nhoặc CRNN + CTC"]
    E --> F["6. Hậu xử lý & Đầu ra\nSắp xếp thứ tự đọc, ghép dòng,\nẢnh Annotated + TXT/JSON + FPS"]
```

### Quy ước Input / Output giữa SV 1 và SV 2

| Khối | Phụ trách | Input | Output chuẩn hóa |
| :--- | :---: | :--- | :--- |
| **Chuẩn hóa dữ liệu** | SV 1 | Raw `archive/`, `dataset/`, `SROIE2019/` | `data/icdar2015/{train,val,test}`, `data/crnn_crops/*.tsv`, `data/{funsd,sroie2019}/test` |
| **Tiền xử lý DIP** | SV 1 | Ảnh BGR `np.ndarray (H, W, 3)` + `DIPConfig` | `(preprocessed_bgr, intermediates_dict)` |
| **Detection** | SV 1 (MSER) / SV 2 (EAST, CRAFT) | Ảnh BGR đã tiền xử lý | `DetectionResult(boxes: list[TextBox], heatmap, inference_ms)` |
| **ROI Rectification** | SV 1 | Ảnh BGR + `TextBox.quad (4, 2)` | Ảnh ROI chữ nhật phẳng ngang (chiều cao $\ge 32\text{px}$) |
| **Recognition (OCR)** | SV 2 | Ảnh ROI đã nắn thẳng | `RecognitionResult(text, confidence, processed_roi)` |
