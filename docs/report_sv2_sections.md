# BÁO CÁO ĐỒ ÁN CUỐI KỲ — PHẦN PHỤ TRÁCH CỦA SINH VIÊN 2 (SV 2)

**Đề tài 30:** Nhận dạng chữ trong ảnh tài liệu (*Text Detection & Optical Character Recognition — OCR*)  
**Giảng viên hướng dẫn:** ThS. Phù Khắc Anh — Khoa Công nghệ Thông tin, Trường Đại học Sư phạm Kỹ thuật TP.HCM (HCMUTE)  
**Phạm vi tài liệu này:** Toàn bộ các chương/mục do **SV 2** phụ trách theo [plan_2_students_roadmap.md](plan_2_students_roadmap.md) và [report_outline_8_chapters.md](report_outline_8_chapters.md) (Rubric `1.3`, `1.5`, `2.2`, `2.3`, `3.2`, `3.3`, `3.5`), đã điền đầy đủ số liệu thực nghiệm chính thức trên tập **150 ảnh Test ICDAR 2015**, kết quả huấn luyện **CRNN (+ CTC)** trên Colab T4 GPU và toàn bộ hình ảnh/biểu đồ chuẩn **300 DPI**.

> **Hướng dẫn gộp báo cáo với SV 1:** Khi hoàn thiện bản Word/LaTeX chung $\ge 40$ trang, giữ nguyên đánh số chương, mục, bảng và hình trong tài liệu này; chèn các phần `[PHẦN SV 1]` (Ch. 1, Ch. 2.1–2.3, Ch. 3, Ch. 4.1–4.2, Ch. 4.4 Cải tiến 1–2, Ch. 5.6–5.7, Ch. 7, Ch. 8) vào đúng vị trí tương ứng.

---

# CHƯƠNG 2. TỔNG QUAN LÝ THUYẾT XỬ LÝ ẢNH SỐ & OCR *(Phần SV 2: Mục 2.4 & 2.5)*

> *[Chèn Mục 2.1, 2.2, 2.3 — Lý thuyết Xử lý ảnh số miền Không gian & miền Tần số do SV 1 phụ trách]*

## 2.4. Tổng quan bài toán Phát hiện chữ (Scene & Document Text Detection)

Bài toán phát hiện văn bản (*Text Detection*) có nhiệm vụ xác định tọa độ các vùng chứa chữ dưới dạng hộp bao tứ giác 4 đỉnh $Q = \{(x_1, y_1), (x_2, y_2), (x_3, y_3), (x_4, y_4)\}$ trong ảnh đầu vào $I \in \mathbb{R}^{H \times W \times 3}$. Khác với phát hiện đối tượng tổng quát (*Generic Object Detection*) vốn sử dụng hộp bao trục ngang (*axis-aligned bounding box*), văn bản trong ảnh tự nhiên (biển quảng cáo, hóa đơn chụp nghiêng) có tỷ lệ khung hình cực rộng (*extreme aspect ratio*), xoay góc tự do và đôi khi uốn cong. Đồ án triển khai và đối chiếu 3 thế hệ phương pháp đại diện:

### 2.4.1. Phương pháp cổ điển MSER *(Baseline — SV 1 cài đặt, đối chiếu chung)*
*Maximally Stable Extremal Regions* (MSER) [9] phát hiện các vùng liên thông có diện tích biến thiên cực tiểu khi quét ngưỡng cường độ sáng $t \in [0, 255]$. MSER chạy nhanh trên CPU và hoạt động tốt trên tài liệu nền trắng chữ đen tương phản cao, nhưng dễ phát sinh rất nhiều vùng nhiễu (*False Positives*) trên ảnh cảnh tự nhiên có họa tiết phức tạp hoặc ánh sáng không đều.

### 2.4.2. Mô hình EAST (*Efficient and Accurate Scene Text Detector*)
EAST [3] là kiến trúc mạng tích chập hoàn toàn (*Fully Convolutional Network — FCN*) loại bỏ hoàn toàn các bước trung gian phức tạp như sinh ứng viên vùng (*region proposal*) hay gom nhóm ký tự thủ công. Kiến trúc EAST gồm 3 nhánh chính:

1. **Feature Extractor Stem (PVANet / ResNet-50):** Trích xuất các bản đồ đặc trưng đa tỷ lệ ở các bước giảm mẫu $1/4, 1/8, 1/16, 1/32$ nhằm bắt được cả chữ kích thước lớn và chữ nhỏ.
2. **Feature-Merging Branch (kiểu U-Net):** Hợp nhất dần các bản đồ đặc trưng từ tầng sâu ($1/32$) lên tầng nông ($1/4$) thông qua phép nội suy $\text{Unpool}(\times 2)$, ghép kênh (*concatenation*) và tích chập $1\times 1$, $3\times 3$ nhằm giữ nguyên độ phân giải không gian cần thiết cho định vị chính xác.
3. **Output Layer (Score Map & RBOX Geometry):** Tại mỗi điểm ảnh $(x, y)$ trên lưới đầu ra kích thước $(H/4) \times (W/4)$, mạng dự đoán đồng thời:
   - **Score map** $\hat{Y} \in [0, 1]$: xác suất điểm ảnh thuộc vùng chữ.
   - **RBOX geometry** gồm 5 kênh $(d_t, d_r, d_b, d_l, \theta)$: khoảng cách từ điểm $(x, y)$ tới 4 cạnh Trên–Phải–Dưới–Trái của hộp chữ nhật xoay và góc xoay $\theta \in [-\pi/4, \pi/4]$.

Hàm mất mát huấn luyện EAST kết hợp giữa *Class-balanced Cross-Entropy* (hoặc Dice Loss) cho bản đồ điểm số $\mathcal{L}_s$ và tổng của *IoU Loss* với *Rotation Angle Loss* cho hình học RBOX:
$$\mathcal{L}_{\text{EAST}} = \mathcal{L}_s + \lambda_g \left( -\ln \frac{|R \cap \hat{R}|}{|R \cup \hat{R}|} + \lambda_\theta (1 - \cos(\hat{\theta} - \theta)) \right)$$
Sau khi giải mã các hộp RBOX có $\hat{Y} \ge \tau_{\text{conf}}$, EAST áp dụng **Locality-Aware Non-Maximum Suppression (NMS)** để loại bỏ các hộp trùng lặp. Ưu điểm lớn của EAST là tốc độ suy luận nhanh, gọn nhẹ (chạy trực tiếp qua `cv2.dnn`), tuy nhiên bị giới hạn ở trường tiếp nhận (*receptive field*) với các từ rất dài hoặc chữ uốn cong.

### 2.4.3. Mô hình CRAFT (*Character Region Awareness for Text Detection*)
Khác với EAST dự đoán trực tiếp ở mức từ (*word-level*), CRAFT [4] phân rã bài toán phát hiện chữ xuống **mức ký tự đơn lẻ** (*character-level*) để giải quyết triệt để chữ xoay góc bất kỳ, chữ rất dài và chữ cong. Kiến trúc sử dụng backbone **VGG16-BN** kết hợp nhánh giải mã U-Net cho ra 2 bản đồ nhiệt ở độ phân giải $1/2$:

- **Region Score Map ($S_r$):** Biểu diễn xác suất mỗi pixel nằm gần tâm của một ký tự đơn lẻ (phân bố chuẩn 2D Gauss đẳng hướng được biến đổi phối cảnh vào từng hộp ký tự).
- **Affinity Score Map ($S_a$):** Biểu diễn xác suất không gian nằm giữa hai ký tự liền kề thuộc cùng một từ (tạo bằng cách nối trọng tâm hai nửa tam giác của cặp ký tự kề nhau).

Từ cặp bản đồ $(S_r, S_a)$, các từ hoàn chỉnh được tái tạo bằng phép lấy ngưỡng nhị phân kết hợp **Connected Component Labeling (CCL)** (`cv2.connectedComponentsWithStats`):
$$M(x, y) = \mathbb{I}\left( S_r(x, y) > \tau_{\text{low}} \;\lor\; S_a(x, y) > \tau_{\text{link}} \right)$$
Chỉ những thành phần liên thông có cực đại $\max S_r > \tau_{\text{text}}$ mới được giữ lại và tính hình chữ nhật bao cực tiểu `cv2.minAreaRect` để tạo tứ giác 4 đỉnh. Nhờ dự đoán ở mức ký tự, CRAFT đạt độ phủ (*Recall*) và độ chính xác định vị (*Mean IoU*) vượt trội rõ rệt so với EAST trên ICDAR 2015.

---

## 2.5. Tổng quan bài toán Nhận dạng chữ (Text Recognition / OCR)

Sau khi giai đoạn phát hiện cắt ra từng vùng chứa chữ (*word ROI*) đã được nắn phẳng phối cảnh, giai đoạn nhận dạng có nhiệm vụ ánh xạ ảnh chữ $X \in \mathbb{R}^{H_r \times W_r \times C}$ thành chuỗi ký tự $y = (y_1, y_2, \dots, y_L)$ trên bảng chữ cái $\mathcal{A}$.

### 2.5.1. Tesseract 5 LSTM
Tesseract 5 [6] là bộ máy OCR mã nguồn mở phổ biến sử dụng kiến trúc mạng hồi quy **Bi-directional LSTM** kết hợp tầng đầu ra CTC thay thế hoàn toàn bộ phân loại đặc trưng hình học cổ điển của Tesseract 3. Tesseract 5 hỗ trợ đa ngôn ngữ (bao gồm tiếng Anh `eng` và tiếng Việt có dấu `vie`) thông qua gói mô hình `tessdata`, rất mạnh trên ảnh tài liệu in phẳng, sắc nét (giấy tờ, hóa đơn sau nhị phân hóa Sauvola). Tuy nhiên, Tesseract khá nhạy cảm với ảnh cảnh tự nhiên có nền phức tạp, chữ nghệ thuật hoặc độ phân giải thấp, đồng thời phát sinh chi phí gọi tiến trình con (*subprocess overhead*) khi chạy rời rạc trên nhiều ROI nhỏ.

### 2.5.2. Kiến trúc CRNN (*Convolutional Recurrent Neural Network*) & CTC Loss
CRNN [5] là kiến trúc chuẩn mực cho nhận dạng chuỗi chữ trong ảnh tự nhiên (*Scene Text Recognition*) nhờ khả năng huấn luyện End-to-End không cần phân đoạn ký tự thủ công (*segmentation-free*). Kiến trúc gồm 3 khối nối tiếp:

1. **Convolutional Layers (Backbone CNN):** Nhận ảnh xám chuẩn hóa chiều cao cố định $H_r = 32$ (chiều rộng $W_r = 100$ hoặc động), đi qua 7 tầng tích chập và các tầng gộp cực đại (*MaxPooling*) có bước nhảy bất đối xứng $(2\times 1)$ ở các tầng sâu để nén chiều cao từ $32 \rightarrow 1$ trong khi bảo toàn chuỗi đặc trưng theo chiều ngang $T = W_r / 4$ (với $W_r = 100 \Rightarrow T = 25$ hoặc $26$ bước thời gian).
2. **Recurrent Layers (2-layer BiLSTM):** Chuỗi vector đặc trưng $\mathbf{f} = (f_1, \dots, f_T) \in \mathbb{R}^{T \times 512}$ được đưa qua hai tầng **Bidirectional LSTM** (mỗi chiều 256 ẩn) để nắm bắt ngữ cảnh hai chiều trái–phải giữa các ký tự kế cận.
3. **Transcription Layer (CTC — Connectionist Temporal Classification):** Ánh xạ chuỗi xác suất đầu ra $\mathbf{y} = (y_1, \dots, y_T)$ trên bảng chữ cái mở rộng $\mathcal{A}' = \mathcal{A} \cup \{\epsilon\}$ (với $\epsilon$ là ký tự trống *blank*) thành chuỗi đích $l$ thông qua toán tử rút gọn $\mathcal{B}$ (gộp các ký tự trùng liên tiếp rồi xóa $\epsilon$, ví dụ $\mathcal{B}(\text{"--c-cc-aa-t"}) = \text{"cat"}$):
$$p(l \mid \mathbf{y}) = \sum_{\pi \in \mathcal{B}^{-1}(l)} \prod_{t=1}^{T} y_{\pi_t}^t, \qquad \mathcal{L}_{\text{CTC}} = -\ln p(l \mid \mathbf{y})$$
Hàm mất mát $\mathcal{L}_{\text{CTC}}$ được tính hiệu quả bằng thuật toán quy hoạch động *Forward-Backward*. Ở pha suy luận, giải mã tham lam (*Greedy Decoding*) chọn $\hat{\pi}_t = \arg\max_c y_c^t$ tại mỗi bước thời gian $t$ rồi áp dụng $\hat{l} = \mathcal{B}(\hat{\pi})$, cho tốc độ thực thi rất nhanh (hàng trăm từ/giây trên GPU).

---

# CHƯƠNG 4. PHƯƠNG PHÁP ĐỀ XUẤT & CÀI ĐẶT HỆ THỐNG *(Phần SV 2: Mục 4.3, 4.4 Cải tiến 3 & 4.5)*

> *[Chèn Mục 4.1 — Sơ đồ Pipeline tổng thể và Mục 4.2 — Cài đặt tiền xử lý DIP do SV 1 phụ trách]*

## 4.3. Cài đặt các mô hình Detection & OCR trong hệ thống

Hệ thống được thiết kế theo kiến trúc hướng mô-đun (*Strategy Pattern*) xoay quanh hai lớp giao diện trừu tượng `BaseTextDetector` (`src/detectors/base.py`) và `BaseTextRecognizer` (`src/recognizers/base.py`), giúp thay nóng bất kỳ cặp Detector–Recognizer nào thông qua `PipelineConfig` (`configs/default_config.py`) mà không phải sửa mã nguồn pipeline. Cấu trúc dữ liệu thống nhất `TextBox` lưu trữ tứ giác 4 đỉnh `quad` $(4 \times 2)$, điểm tin cậy phát hiện `det_score`, chuỗi nhận dạng `text`, điểm tin cậy nhận dạng `rec_score` và cờ `dont_care` (phục vụ đánh giá chuẩn ICDAR).

**Bảng 4.1.** *Tổng hợp cấu hình, Input/Output và siêu tham số các mô hình Detection & Recognition cài đặt trong hệ thống.*

| Mô hình | File cài đặt | Trọng số / Động cơ | Input chuẩn hóa | Output | Siêu tham số chính |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **MSER** *(Baseline)* | `src/detectors/mser_baseline.py` | OpenCV MSER | Grayscale $H \times W$ | `list[TextBox]` | `delta=5`, `min_area=60`, `max_area=14400`, lọc tỷ lệ khung hình & NMS |
| **EAST** | `src/detectors/east_detector.py` | `frozen_east_text_detection.pb` (`cv2.dnn`) | RGB resize bội 32 ($736 \times 736$), trừ mean $(123.68, 116.78, 103.94)$ | Score map + RBOX $\rightarrow$ `list[TextBox]` | `conf_threshold=0.5`, `nms_threshold=0.4`, `input_size=736` |
| **CRAFT** | `src/detectors/craft_detector.py` | `craft_mlt_25k.pth` (PyTorch VGG16-BN + U-Net) | RGB resize `canvas_size=1280`, chuẩn hóa ImageNet | Region + Affinity Heatmap $\rightarrow$ `list[TextBox]` | `text_threshold=0.7`, `link_threshold=0.4`, `low_text=0.4`, `mag_ratio=1.5` |
| **Tesseract 5** | `src/recognizers/tesseract_recognizer.py` | `tesseract` CLI + `weights/tessdata/{eng,vie}` | ROI sau Sauvola / Negative tự động | `RecognitionResult(text, conf)` | `--oem 1 --psm 7` (single word/line), ngôn ngữ `eng` / `vie` |
| **CRNN (ONNX)** | `src/recognizers/crnn_onnx_recognizer.py` | `text_recognition_CRNN_EN_2021sep.onnx` (`cv2.dnn`) | Grayscale $32 \times 100$, scale $[-1, 1]$ | Logits $(26, 1, 37) \rightarrow$ CTC Greedy | Bảng chữ cái 36 ký tự `[0-9a-z]` + blank, không cần GPU vẫn nhanh |
| **CRNN (PyTorch Fine-tuned)** | `src/recognizers/crnn_pytorch.py` | `weights/crnn_finetuned.pth` (PyTorch) | Grayscale $32 \times 100$, chuẩn hóa $(\frac{x}{255}-0.5)/0.5$ | Log-probs $(T, B, 37) \rightarrow$ CTC Greedy | 7-layer CNN + 2-layer BiLSTM (hidden=256), fine-tune trên ICDAR 2015 |

## 4.4. Các cải tiến đề xuất so với phương pháp gốc

> *[Chèn Cải tiến 1 (4-point Perspective ROI Rectification) và Cải tiến 2 (Nhánh Sauvola + Auto-Invert Negative) do SV 1 phụ trách]*

### Cải tiến 3: Huấn luyện 2 giai đoạn (*Synthetic Warm-start + ICDAR 2015 Fine-tuning*) cho CRNN & Sắp xếp thứ tự đọc tự nhiên
Do tập huấn luyện ICDAR 2015 sau khi cắt theo từ chỉ có **3.108 ảnh crop** (khá nhỏ so với hàng triệu mẫu cần thiết để mạng CRNN hội tụ từ đầu), nếu huấn luyện trực tiếp từ trọng số ngẫu nhiên (*random initialization*), mạng rất dễ bị quá khớp (*overfitting*) và sụp đổ về ký tự trống $\epsilon$ (*CTC blank collapse*). Để khắc phục, đồ án thiết kế quy trình huấn luyện 2 giai đoạn trong `scripts/train_crnn.py` (kèm notebook Google Colab GPU `notebooks/02_train_crnn_colab.ipynb`):

1. **Giai đoạn 1 — Synthetic Warm-start:** Sinh động **15.000 mẫu chữ tổng hợp** đa phông chữ, đa tỷ lệ, kết hợp biến dạng nghiêng nhẹ, nhiễu Gaussian và thay đổi tương phản; huấn luyện trước 6 epoch giúp phần CNN học nhanh các nét đặc trưng ký tự cơ bản (`0–9`, `a–z`) và giúp tầng BiLSTM+CTC vượt qua pha sụp đổ blank.
2. **Giai đoạn 2 — Domain Fine-tuning trên ICDAR 2015:** Fine-tune 35 epoch trên **3.108 mẫu Train** và đánh giá liên tục trên **602 mẫu Validation** bằng bộ tối ưu **AdamW** (`lr = 1e-3`, `weight_decay = 1e-4`), lịch trình giảm tốc độ học **CosineAnnealingLR**, cắt gradient (`clip_grad_norm = 5.0`) để ổn định CTC Loss, và lưu checkpoint tốt nhất theo `Val Word Accuracy` (ưu tiên phá hòa theo `Val CER`).
3. **Hậu xử lý ghép dòng theo thứ tự đọc tự nhiên (`sort_boxes_reading_order` trong `src/pipeline.py`):** Các hộp văn bản từ detector thường trả về thứ tự lộn xộn. Hệ thống tính tâm dọc $y_c$ và chiều cao $h$ của từng hộp, gom các hộp cùng dòng khi $|y_c^{(i)} - y_c^{(j)}| \le 0.55 \cdot \min(h_i, h_j)$, sau đó sắp xếp các dòng từ trên xuống dưới và các từ trong cùng dòng từ trái sang phải để tái tạo đoạn văn bản mạch lạc.

## 4.5. Pseudo-code các thuật toán trọng tâm

### Thuật toán 4.1. Pipeline End-to-End Hybrid DIP + Text Detection + OCR (`OCRPipeline.run`)
```text
Algorithm 1: Hybrid DIP-DL Document & Scene Text OCR Pipeline
Input : Raw BGR image I, PipelineConfig cfg (DIP, Detector, Recognizer)
Output: PipelineResult (boxes, reading-order lines, full_text, intermediates, timings)

1:  t0 ← PerfCounter()
2:  I_pre, intermediates ← ApplyGlobalDIP(I, cfg.dip)      // DocWarp, Deskew, Denoise, CLAHE/Homomorphic
3:  t_dip ← ElapsedMs(t0)

4:  raw_boxes, heatmap ← Detector.detect(I_pre)            // MSER / EAST / CRAFT
5:  valid_boxes ← FilterByArea(raw_boxes, cfg.min_box_area)
6:  t_det ← ElapsedMs()

7:  for each box b in valid_boxes do
8:      if cfg.dip.use_perspective_roi then
9:          roi ← WarpQuadROI(I_pre, b.quad, pad=0.08, auto_rotate=True, upscale=Bicubic)
10:     else
11:         roi ← AxisAlignedCrop(I_pre, b.quad)
12:     end if
13:     if cfg.recognizer.name == "tesseract" then
14:         roi ← PreprocessForTesseract(roi, binarize=cfg.dip.tesseract_binarize,
15:                                      auto_invert=cfg.dip.auto_invert_dark_bg)
16:     end if
17:     (b.text, b.rec_score) ← Recognizer.recognize(roi)
18: end for
19: t_rec ← ElapsedMs()

20: ordered_boxes, lines ← SortBoxesReadingOrder(valid_boxes)
21: full_text ← Join(lines, "\n")
22: return PipelineResult(ordered_boxes, lines, full_text, intermediates, heatmap, timings)
```

### Thuật toán 4.2. Giải mã RBOX Geometry trong EAST (`EASTDetector._decode`)
```text
Algorithm 2: EAST RBOX Decoding with Locality-Aware NMS
Input : Score map S (1×1×H'×W'), Geometry G (1×5×H'×W'), threshold τ_conf, τ_nms, scale (r_x, r_y)
Output: List of oriented 4-point TextBoxes

1:  candidates ← [], scores ← []
2:  for y ← 0 to H' - 1 do
3:      for x ← 0 to W' - 1 do
4:          if S[0, 0, y, x] < τ_conf then continue
5:          (d_t, d_r, d_b, d_l, θ) ← G[0, 0:5, y, x]
6:          (o_x, o_y) ← (4·x, 4·y)
7:          w ← d_r + d_l;   h ← d_t + d_b
8:          // Tính góc phải-dưới từ tâm xoay θ và suy ngược 4 đỉnh hộp xoay
9:          c ← cos(θ);  s ← sin(θ)
10:         p_x ← o_x + c·d_r + s·d_b;   p_y ← o_y - s·d_r + c·d_b
11:         quad ← ComputeRotatedRectCorners(p_x, p_y, w, h, θ)
12:         candidates.append(ScaleQuad(quad, r_x, r_y))
13:         scores.append(S[0, 0, y, x])
14:     end for
15: end for
16: kept_idx ← NMSBoxesRotated(candidates, scores, τ_conf, τ_nms)
17: return [TextBox(quad=OrderQuadPoints(candidates[i]), det_score=scores[i]) for i in kept_idx]
```

### Thuật toán 4.3. Giải mã CTC Greedy Decoding cho CRNN (`CTCLabelConverter.decode_greedy`)
```text
Algorithm 3: CTC Greedy Decoding with Confidence Estimation
Input : Log-probabilities P of shape (T, C) where index 0 is blank ε, alphabet A
Output: Decoded string text, mean character confidence conf

1:  probs ← exp(P)                                         // Chuyển về xác suất [0, 1]
2:  indices ← argmax(probs, axis=1)                        // Chuỗi chỉ số độ dài T
3:  max_probs ← max(probs, axis=1)
4:  chars ← [], char_confs ← [], prev_idx ← 0
5:  for t ← 0 to T - 1 do
6:      idx ← indices[t]
7:      if idx ≠ 0 and idx ≠ prev_idx then                 // Bỏ blank (0) và ký tự lặp liên tiếp
8:          chars.append(A[idx - 1])
9:          char_confs.append(max_probs[t])
10:     end if
11:     prev_idx ← idx
12: end for
13: conf ← Mean(char_confs) if len(char_confs) > 0 else 0.0
14: return (Join(chars, ""), conf)
```

---

# CHƯƠNG 5. THÍ NGHIỆM, KẾT QUẢ & SO SÁNH *(Phần SV 2: Mục 5.1 – 5.5)*

## 5.1. Môi trường thực nghiệm & Cấu hình huấn luyện CRNN

Toàn bộ quá trình huấn luyện mô hình CRNN (+ CTC) và đánh giá Benchmark 6 cấu hình trên tập **150 ảnh Test ICDAR 2015** được thực hiện đồng nhất trên môi trường **Google Colab GPU NVIDIA Tesla T4 (16 GB VRAM)** (Python 3.12, PyTorch CUDA, OpenCV 4.x, Tesseract 5, Shapely, RapidFuzz). Các siêu tham số huấn luyện CRNN cố định như sau:
- **Giai đoạn Warm-start tổng hợp:** `15.000` ảnh từ tổng hợp, `6` epoch, `batch_size = 64`, `AdamW(lr = 1e-3)`.
- **Giai đoạn Fine-tune ICDAR 2015:** `3.108` mẫu Train / `602` mẫu Val (trích xuất từ tỷ lệ chia `700 Train / 150 Val / 150 Test`, `seed = 42`), `35` epoch, `batch_size = 64`, `AdamW(lr = 1e-3, weight_decay = 1e-4)`, `CosineAnnealingLR`, `grad_clip = 5.0`.

## 5.2. Hệ thống độ đo đánh giá chuẩn ICDAR 2015

Cài đặt trong `src/evaluation/metrics.py` và `src/evaluation/icdar_io.py` tuân thủ đúng giao thức đánh giá **ICDAR 2015 Challenge 4** [2]:

1. **Polygon IoU & Lọc vùng `###` (*Don't-care*):** Diện tích giao và hợp của hai tứ giác 4 đỉnh bất kỳ $Q_p, Q_g$ được tính chính xác bằng đa giác Shapely:
   $$\text{IoU}(Q_p, Q_g) = \frac{\text{Area}(Q_p \cap Q_g)}{\text{Area}(Q_p \cup Q_g)}$$
   Một dự đoán $Q_p$ được ghép 1-1 tham lam (*greedy matching* theo thứ tự IoU giảm dần) là **Detection TP** nếu khớp với một hộp Ground Truth hợp lệ (*care*) có $\text{IoU} \ge 0.5$. Các dự đoán chưa ghép nhưng phủ vào vùng mờ/không đọc được `###` với tỷ lệ $\frac{\text{Area}(Q_p \cap Q_{\text{dc}})}{\text{Area}(Q_p)} > 0.5$ được **bỏ qua** (không tính là False Positive).
2. **Detection Precision, Recall & H-mean ($F_1$):**
   $$P_{\text{det}} = \frac{\text{TP}_{\text{det}}}{\text{TP}_{\text{det}} + \text{FP}_{\text{det}}}, \qquad R_{\text{det}} = \frac{\text{TP}_{\text{det}}}{\text{TP}_{\text{det}} + \text{FN}_{\text{det}}}, \qquad F_{1,\text{det}} = \frac{2 P_{\text{det}} R_{\text{det}}}{P_{\text{det}} + R_{\text{det}}}$$
3. **End-to-End $F_1$:** Một cặp đã ghép Detection TP chỉ được tính là **E2E TP** khi chuỗi nhận dạng trùng khớp chính xác với Ground Truth sau chuẩn hóa chữ thường và lọc ký tự alphanumeric.
4. **Word Accuracy, Micro-CER và $1 - \text{NED}$:** Trên tập các từ đã phát hiện đúng ($\text{TP}_{\text{det}}$):
   $$\text{CER} = \frac{\sum_i \text{EditDist}(\hat{w}_i, w_i)}{\sum_i |w_i|}, \qquad 1 - \text{NED} = \frac{1}{N} \sum_{i=1}^{N} \left(1 - \frac{\text{EditDist}(\hat{w}_i, w_i)}{\max(|\hat{w}_i|, |w_i|)}\right)$$
5. **Tốc độ suy luận:** Thời gian xử lý trung bình mỗi ảnh (*Latency*, ms) và thông lượng $\text{FPS} = 1000 / \text{Latency}_{\text{ms}}$.

## 5.3. Kết quả huấn luyện mô hình CRNN (+ CTC)

Quá trình fine-tune PyTorch CRNN trên GPU T4 hội tụ ổn định, không xuất hiện hiện tượng *CTC blank collapse*:
- **Train CTC Loss** giảm mượt từ **2.75** (Epoch 1) xuống còn **0.1827** (Epoch 35).
- **Validation CTC Loss** giảm mạnh từ **1.81** xuống vùng ổn định **1.06 – 1.09** từ Epoch 12 trở đi.
- **Validation Word Accuracy** tăng đều từ **13.6%** lên **48.84%**, trong khi **Validation Character Accuracy ($1 - \text{CER}$)** đạt **74.23%** (`Val CER = 0.2577`) trên các mẫu từ cắt thực tế của ICDAR 2015 (vốn nhiều nhiễu, mờ và nghiêng mạnh).

![Hình 5.1: Đường cong CTC Loss và độ chính xác Validation theo 35 epoch của mô hình CRNN trên tập ICDAR 2015](../outputs/crnn_training_curves.png)
*Hình 5.1. Biểu đồ quá trình huấn luyện CRNN (+ CTC) trên tập crop ICDAR 2015 (3.108 train / 602 val): (Trái) Train & Validation CTC Loss; (Phải) Validation Word Accuracy và Character Accuracy ($1-\text{CER}$) qua 35 epoch.*

## 5.4. So sánh Benchmark 6 cấu hình trên tập Test ICDAR 2015 (150 ảnh)

Để đánh giá khách quan từng thành phần (Detector cổ điển vs. Học sâu, Recognizer Tesseract vs. CRNN ONNX vs. CRNN Fine-tuned), hệ thống chạy thực nghiệm đồng nhất cả 6 cấu hình trên toàn bộ **150 ảnh Test ICDAR 2015** (`src/evaluation/run_benchmark.py --device cuda`).

**Bảng 5.1.** *Kết quả đánh giá định lượng 6 cấu hình Pipeline trên 150 ảnh Test ICDAR 2015 (ngưỡng $\text{IoU} \ge 0.5$, GPU T4).*

| STT | Cấu hình Pipeline | Det P (%) | Det R (%) | **Det F1 (%)** | Mean IoU (%) | E2E P (%) | E2E R (%) | **E2E F1 (%)** | **Word Acc (%)** | **CER (%)** | **1 - NED (%)** | Latency (ms) | **FPS** |
| :-: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `MSER + Tesseract` *(Baseline cổ điển)* | 1.54 | 9.23 | **2.63** | 73.14 | 0.35 | 2.11 | **0.60** | 22.86 | 51.05 | 52.41 | 4685.09 | 0.21 |
| 2 | `EAST + Tesseract + DIP` | 69.24 | 66.23 | **67.70** | 72.67 | 14.76 | 14.12 | **14.43** | 21.31 | 55.69 | 48.05 | 1995.87 | 0.50 |
| 3 | `EAST + CRNN (ONNX) + DIP` | 69.24 | 66.23 | **67.70** | 72.67 | 29.24 | 27.97 | **28.59** | 42.23 | 22.30 | 79.60 | 1460.73 | 0.68 |
| 4 | `CRAFT + Tesseract + DIP` | 86.62 | 79.42 | **82.86** | 77.06 | 27.48 | 25.20 | **26.29** | 31.73 | 46.95 | 54.29 | 1162.62 | 0.86 |
| 5 | `CRAFT + CRNN (Fine-tuned) + HybridDIP` | 86.62 | 79.42 | **82.86** | 77.06 | 34.96 | 32.06 | **33.45** | 40.37 | 31.61 | 72.28 | **368.56** | **2.71** |
| 6 | **`CRAFT + CRNN (ONNX) + HybridDIP`** *(Đề xuất)* | **86.62** | **79.42** | **82.86** | **77.06** | **56.12** | **51.45** | **53.68** | **64.78** | **13.79** | **87.45** | 631.53 | 1.58 |

![Hình 5.2: Biểu đồ so sánh 6 cấu hình trên tập Test ICDAR 2015](../outputs/figures/fig_benchmark_comparison.png)
*Hình 5.2. So sánh hiệu năng 6 cấu hình trên 150 ảnh Test ICDAR 2015: (Trái) Detection F1, End-to-End F1 và Word Accuracy; (Phải) Tốc độ suy luận (FPS) kèm tỷ lệ lỗi ký tự CER.*

### Nhận xét và phân tích đối chiếu:
1. **Bước nhảy vượt trội từ cổ điển lên học sâu (MSER $\rightarrow$ EAST $\rightarrow$ CRAFT):** Baseline cổ điển `MSER` chỉ đạt `Det F1 = 2.63%` (Precision cực thấp `1.54%`) do ảnh cảnh tự nhiên ICDAR 2015 chứa rất nhiều chi tiết nền (cửa kính, lá cây, gạch lát) bị MSER nhận nhầm thành chữ — đồng thời kéo theo độ trễ khổng lồ (`4.685 ms/ảnh`) vì Tesseract phải chạy OCR trên hàng trăm vùng nhiễu. Khi chuyển sang **EAST**, `Det F1` tăng vọt lên **67.70%**, và đạt đỉnh **82.86%** (`Precision = 86.62%`, `Recall = 79.42%`, `Mean IoU = 77.06%`) với **CRAFT** — tương đương mức tiệm cận bài báo gốc CRAFT trên ICDAR 2015 (~84–86% ở độ phân giải gốc).
2. **Hiệu quả của CRNN so với Tesseract 5 trên ảnh cảnh tự nhiên:** Trên cùng đầu ra detector CRAFT, thay Tesseract 5 bằng **CRNN (ONNX)** giúp **End-to-End F1 tăng hơn gấp đôi** (từ `26.29%` lên **`53.68%`**), **Word Accuracy tăng từ `31.73%` lên `64.78%`**, và **CER giảm mạnh hơn 3,4 lần** (từ `46.95%` xuống chỉ còn **`13.79%`**, tương ứng $1 - \text{NED} = 87.45\%$).
3. **So sánh CRNN (Fine-tuned PyTorch) vs. CRNN (Pre-trained ONNX):** Cấu hình `CRAFT + CRNN (Fine-tuned)` tự huấn luyện trên 3.108 mẫu ICDAR 2015 đạt **End-to-End F1 = 33.45%**, **Word Acc = 40.37%**, vượt trội `CRAFT + Tesseract` (`26.29%`) và đồng thời đạt **tốc độ nhanh nhất hệ thống (`2.71 FPS`, `368.56 ms/ảnh`)** nhờ chạy hoàn toàn trên GPU PyTorch không qua chi phí khởi tạo tiến trình con. Khoảng cách so với bản `CRNN (ONNX)` (`53.68%` E2E F1) phản ánh quy mô dữ liệu tiền huấn luyện (hàng triệu mẫu MJSynth/SynthText của bản ONNX so với 15.000 mẫu tổng hợp + 3.108 mẫu thật của bản fine-tune).

## 5.5. Phân tích định lượng & định tính (Character Confusion Matrix & Ảnh Đúng/Sai)

### 5.5.1. Ma trận nhầm lẫn ký tự (*Character-level Confusion Matrix*)
Từ toàn bộ các cặp từ khớp không gian `(GT, Pred)` của cấu hình đề xuất `CRAFT + CRNN (ONNX) + HybridDIP` trên 150 ảnh Test, hệ thống căn gióng chuỗi bằng thuật toán *Levenshtein Edit Operations* để thống kê chi tiết 3 loại lỗi: thay thế (*Substitution*), xóa sót (*Deletion* — `<DEL>`) và chèn thừa (*Insertion* — `<INS>`).

![Hình 5.3: Ma trận nhầm lẫn ký tự của cấu hình đề xuất trên 150 ảnh Test ICDAR 2015](../outputs/figures/fig_confusion_matrix.png)
*Hình 5.3. Character Confusion Matrix (Top 20 ký tự có tần suất lỗi cao nhất) của cấu hình đề xuất `CRAFT + CRNN (ONNX) + HybridDIP` trên 150 ảnh Test ICDAR 2015.*

Phân tích từ Hình 5.3 và tệp `outputs/error_analysis_cases.json` chỉ ra **3 nhóm nguyên nhân lỗi ký tự điển hình**:
- **Nhóm 1 — Nhầm lẫn ký tự có hình học tương đồng (*Visual Similarity*):** Cặp thay thế nhiều nhất là **`t → l`** (8 lần), **`t → i`** (6 lần), **`a → e`** (6 lần), **`a → o`** (6 lần), **`e → s`** (4 lần), **`g → c`** (4 lần), **`1 → i`** (3 lần) và **`l → i / t`** (3 lần). Nguyên nhân chủ yếu do nét ngang mảnh của chữ `t` hoặc nét hở của chữ `a`, `e`, `g` bị mờ đi khi ảnh chụp từ xa hoặc bị làm mịn nhẹ ở độ phân giải thấp.
- **Nhóm 2 — Bỏ sót ký tự nét mảnh (`<DEL>`):** Các ký tự hay bị mất nhất là **`t` (13 lần)**, **`i` (12 lần)**, **`e` (12 lần)**, **`r` (9 lần)** và **`s` (9 lần)** — đều là những ký tự hẹp ngang, dễ bị nén mất thông tin khi ảnh ROI dài bị thu nhỏ về chiều rộng cố định $W_r = 100$ của CRNN.
- **Nhóm 3 — Chèn thừa ký tự ở biên hộp (`<INS>`):** Xuất hiện phổ biến với **`s` (22 lần)**, **`l` (14 lần)**, **`i` (11 lần)**, **`1` (9 lần)** khi khung bao mở rộng (*padding*) ôm vào đường viền dọc của bảng hiệu hoặc bóng đổ cạnh chữ, khiến mô hình nhận nhầm thành nét thẳng (`l`, `i`, `1`) hoặc dấu ở cuối từ (`s`).

### 5.5.2. Phân tích định tính ảnh Đúng / Sai (*Qualitative Error Analysis*)

![Hình 5.4: Lưới ảnh phân tích định tính các ca nhận dạng Đúng tốt nhất và các ca Lỗi điển hình](../outputs/figures/fig_error_analysis_grid.png)
*Hình 5.4. So sánh trực quan trên tập Test ICDAR 2015 (Xanh lá: Ground Truth, Xanh dương: Dự đoán đúng hoàn toàn, Đỏ: Dự đoán sai/FP): Hàng trên là 3 ca đạt E2E F1 = 100%; Hàng dưới là 3 ca lỗi điển hình.*

- **Các ca đạt độ chính xác tuyệt đối (Hàng trên — Hình 5.4):** Các ảnh **`img_976`** (4/4 từ đúng), **`img_192`** (3/3 từ đúng) và **`img_408`** (3/3 từ đúng) đều đạt **Det F1 = 100%, E2E F1 = 100%, Word Acc = 100%**. Đây là các biển hiệu chụp nghiêng góc vừa phải, sau khi qua LAB-CLAHE tăng tương phản và nắn phẳng 4 đỉnh (`warpPerspective`), chữ hiện rõ nét giúp CRNN đọc chính xác tuyệt đối.
- **Các ca lỗi điển hình và nguyên nhân (Hàng dưới — Hình 5.4):**
  1. **`img_770`** (*Det F1 = 0%, FN = 1*): Chữ đơn kích thước quá nhỏ và độ tương phản với nền thấp nên bị lọc bỏ dưới ngưỡng `text_threshold = 0.7` của CRAFT.
  2. **`img_655`** (*Det F1 = 18.2%, TP = 1, FP = 3, FN = 6*): Khung cảnh trung tâm thương mại có nhiều chữ nhỏ bị phản chiếu qua kính và ánh sáng lóa mạnh; từ `"LEVEL2"` dù phát hiện đúng vị trí (`IoU = 0.616`) nhưng bị nhòe nên nhận nhầm thành `"teailly"` (`CER = 0.833`).
  3. **`img_856`** (*Det F1 = 33.3%, TP = 1, FP = 2, FN = 2*): Chữ nghệ thuật cách điệu kèm nền ánh sáng phức tạp khiến từ `"GRAPHICS"` (`IoU = 0.599`) bị chèn/nhầm ký tự thành `"craphctes"` (`CER = 0.500`).

> *[Chèn Mục 5.6 — Thí nghiệm Ablation Study và Mục 5.7 — Đánh giá độ bền vững Stress Test & FUNSD/SROIE do SV 1 phụ trách]*

---

# CHƯƠNG 6. DEMO ỨNG DỤNG *(Toàn bộ do SV 2 phụ trách — Rubric 1.5)*

## 6.1. Kiến trúc ứng dụng Web Demo bằng Streamlit

Ứng dụng Web Demo được xây dựng hoàn chỉnh tại tệp `app.py` bằng thư viện **Streamlit**, kết nối trực tiếp vào `OCRPipeline` (`src/pipeline.py`) và bộ đánh giá `src/evaluation/metrics.py`. Kiến trúc giao diện áp dụng cơ chế bộ nhớ đệm `@st.cache_resource` để nạp trọng số các mô hình nặng (CRAFT, EAST, CRNN) đúng một lần duy nhất, đảm bảo người dùng có thể kéo thanh trượt chỉnh tham số DIP (Gamma, CLAHE, Homomorphic, Sauvola, 4-point ROI) và thấy kết quả cập nhật gần như tức thì mà không phải tải lại trọng số.

Hệ thống cung cấp bảng điều khiển bên trái (*Sidebar*) với **4 bộ cấu hình nhanh (Preset)** tương ứng 3 miền ảnh thực tế và baseline:
1. *Biển hiệu / Cảnh tự nhiên (ICDAR 2015)* — Bilateral + LAB-CLAHE + 4-point ROI.
2. *Giấy tờ / Biểu mẫu (FUNSD)* — Document Warp + Deskew + Bilateral + CLAHE + Sauvola.
3. *Hóa đơn bán lẻ (SROIE)* — Document Warp + Deskew + Median + Homomorphic + Unsharp + Sauvola.
4. *Tắt DIP (Baseline gốc)* — So sánh trực quan tác động trước/sau tiền xử lý.

## 6.2. Các chế độ đầu vào và trực quan hóa trung gian

Ứng dụng hỗ trợ đầy đủ **3 chế độ đầu vào** theo đúng yêu cầu Rubric 1.5:

1. **Chế độ 1 — Ảnh tĩnh (Upload / Ảnh mẫu sinh sẵn / Chấm điểm GT trực tiếp):**
   - Cho phép tải ảnh `.jpg/.png/.bmp/.webp` bất kỳ hoặc chọn ảnh mẫu dựng sẵn (*Biển hiệu*, *Hóa đơn*).
   - Hỗ trợ tải kèm tệp Ground Truth chuẩn ICDAR `.txt` hoặc FUNSD `.json` để tính trực tiếp **Det F1, E2E F1, Word Accuracy, CER, $1 - \text{NED}$** ngay trên giao diện web.
   - Hiển thị 4 thẻ trực quan: (i) **Ảnh gốc vs. Ảnh đã gắn khung & chữ**, (ii) **Các bước trung gian DIP** (ảnh sau xử lý, ảnh xám, mặt nạ biên, phổ tần số), (iii) **Detector Heatmap** (bản đồ nhiệt vùng chữ của CRAFT/EAST), và (iv) **Kiểm tra từng vùng cắt ROI** (so sánh ROI trước/sau chỉnh phối cảnh 4 đỉnh kèm nhãn dự đoán và độ tin cậy).
   - Cung cấp nút tải kết quả dưới dạng `.txt` và `.json` chuẩn UTF-8.
2. **Chế độ 2 — Camera trực tiếp (`st.camera_input`):**
   - Cho phép chụp ảnh trực tiếp từ webcam laptop/điện thoại và đưa thẳng vào pipeline DIP + OCR để kiểm thử trên hóa đơn, thẻ sinh viên hoặc biển báo thực tế.
3. **Chế độ 3 — Xử lý Video (`MP4 / AVI / MOV`):**
   - Cho phép tải video lên, tùy chỉnh bước nhảy khung hình (*Frame Stride* từ 1 đến 15) và số khung hình tối đa nhằm tối ưu tốc độ.
   - Hệ thống xử lý từng khung hình, vẽ hộp văn bản + nhãn OCR + thanh đo FPS thời gian thực, lưu xuất tệp video kết quả `.mp4` phát trực tiếp trên trình duyệt và cho phép tải xuống.

> **Ghi chú trình bày Chương 6 khi hoàn thiện Word:** Chạy lệnh `.\.venv\Scripts\streamlit.exe run app.py` trên máy để chụp 3 ảnh màn hình thực tế (1 ảnh chế độ Ảnh tĩnh mở tab *ROI & Heatmap*, 1 ảnh chế độ *Camera*, 1 ảnh chế độ *Video*) và chèn vào Mục 6.2 (Hình 6.1, Hình 6.2, Hình 6.3).
