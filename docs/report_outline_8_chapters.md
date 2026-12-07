# Đề cương Báo cáo Đồ án Cuối kỳ (Chuẩn HCMUTE — Tối thiểu 40 trang)

**Đề tài 30:** Nhận dạng chữ trong ảnh tài liệu (*Text Detection & OCR*)  
**Giảng viên hướng dẫn:** ThS. Phù Khắc Anh — Khoa CNTT, Trường ĐH Sư phạm Kỹ thuật TP.HCM (HCMUTE)  
**Đối chiếu bắt buộc:** Tuân thủ đúng **8 chương** trong `YeuCau_DoAn_XuLyAnh.pdf` và toàn bộ 15 tiêu chí trong `Phieu_diem_Xu_ly_anh_cuoi_ky.xlsx` (330 điểm).

---

## Cấu trúc 8 chương chi tiết (Dự kiến 42–48 trang không tính phụ lục)

### Chương 1. Giới thiệu đề tài (~4 trang) — *Rubric 1.1, 3.1*
1.1. Đặt vấn đề và bối cảnh thực tế (số hóa giấy tờ, hóa đơn bán lẻ, biển quảng cáo ngoài trời).  
1.2. Mục tiêu nghiên cứu (Detection + Recognition, kết hợp tiền xử lý DIP và học sâu).  
1.3. Phạm vi và đối tượng nghiên cứu (ICDAR 2015 Scene Text + tập mở rộng hóa đơn/biển hiệu).  
1.4. Đóng góp chính của đồ án (Hybrid DIP-DL pipeline, 4-point ROI Rectification, fine-tune CRNN, demo đa chế độ).  
1.5. Bố cục báo cáo.

### Chương 2. Tổng quan lý thuyết Xử lý ảnh số & OCR (~10 trang) — *Rubric 3.1, 3.4*
2.1. Biểu diễn ảnh số, không gian màu (RGB, Grayscale, CIE-LAB) và thành phần liên thông (*Connected Components* — Lecture 1–2).  
2.2. Xử lý ảnh trong miền không gian (*Lecture 3*):
  - Biến đổi cường độ: Ảnh âm bản ($s = 255 - r$), Biến đổi Gamma ($s = cr^\gamma$).
  - Xử lý Histogram toàn cục và cục bộ (**CLAHE** trên kênh $L$ của không gian LAB).
  - Bộ lọc làm mịn khử nhiễu (Gaussian, Median, Bilateral, Non-Local Means) và Nhị phân hóa (Otsu, Adaptive Gaussian, **Sauvola**).
  - Phát hiện biên Canny, Biến đổi Hough (Deskew) và Phép toán Hình thái học (*Morphology*).  
2.3. Xử lý ảnh trong miền tần số (*Lecture 4*):
  - Biến đổi Fourier rời rạc 2D (2D DFT/FFT), Zero-padding khử *wrap-around*, phổ biên độ.
  - Bộ lọc thông thấp Gauss (**GLPF** — ứng dụng nối nét chữ đứt gãy), Highboost / Unsharp Masking.
  - **Lọc đồng hình (Homomorphic Filtering)** tách ánh sáng nền và phản xạ bề mặt.  
2.4. Tổng quan bài toán Phát hiện chữ (MSER, **EAST** — FCN + RBOX + NMS, **CRAFT** — Region & Affinity Score).  
2.5. Tổng quan bài toán Nhận dạng chữ (**Tesseract 5 LSTM** và **CRNN + CTC Loss/Decoding**).

### Chương 3. Mô tả bài toán & Bộ dữ liệu (~5 trang) — *Rubric 1.1, 2.1*
3.1. Phân tích đặc điểm ảnh đầu vào (kích thước `width × height`, định dạng `.jpg/.png`, kênh màu, điều kiện chụp khó: bóng đổ, nghiêng phối cảnh, mờ chuyển động, nền phức tạp).  
3.2. Bộ dữ liệu chính **ICDAR 2015 Scene Text (Challenge 4)**:
  - Nguồn dữ liệu (RRC Portal / Hugging Face), định dạng nhãn 4 đỉnh `gt_img_*.txt`, ý nghĩa vùng `###` (*don't care*).
  - Phân chia tập dữ liệu: **800 Train / 200 Validation / 500 Test** và trích xuất tập ảnh từ đơn để fine-tune CRNN.
  - Biểu đồ thống kê EDA (`outputs/eda/icdar2015_eda_distributions.png`): tỷ lệ hợp lệ/`###`, độ dài từ, góc nghiêng, tần suất ký tự.  
3.3. Bộ dữ liệu mở rộng thực tế (hóa đơn, giấy tờ chụp nghiêng, biển quảng cáo) & Tiền xử lý cơ bản (Resize, Normalize, Data Augmentation).

### Chương 4. Phương pháp đề xuất & Cài đặt hệ thống (~9 trang) — *Rubric 1.1, 1.2, 1.3, 1.4*
4.1. Sơ đồ Pipeline tổng thể 5 giai đoạn (`Ảnh gốc → DIP → Detection → ROI Rectify → OCR → Hậu xử lý`).  
4.2. Cài đặt tiền xử lý & tăng cường ảnh số (*kèm ảnh Trước/Sau & Histogram từ `outputs/report_figures/`*):
  - Duỗi phẳng tài liệu 4 góc (`Canny + Contour + warpPerspective`) và Hough Deskew.
  - Khử nhiễu Bilateral + LAB-CLAHE + Homomorphic Filtering.  
4.3. Cài đặt các mô hình Detection (MSER, EAST, CRAFT) & OCR (Tesseract 5, CRNN + CTC) — bảng giải thích chi tiết siêu tham số & Input/Output.  
4.4. **Các cải tiến đề xuất so với phương pháp gốc (Rubric 1.4)**:
  - *Cải tiến 1:* Nắn phẳng vùng chữ 4 đỉnh (*4-point Perspective ROI Rectification*) + Padding 8% + Auto-rotate chữ dọc + Bicubic Upscaling.
  - *Cải tiến 2:* Nhánh nhị phân hóa Sauvola + Tự động đảo Negative cho biển hiệu nền tối (Tesseract).
  - *Cải tiến 3:* Fine-tune PyTorch CRNN trên tập Train/Val ICDAR 2015 với Augmentation + Ghép dòng theo thứ tự đọc tự nhiên.  
4.5. **Pseudo-code** các thuật toán trọng tâm (Pipeline tổng thể, RBOX Decoding, 4-point ROI Rectification, CTC Greedy/Beam Search Decoding).

### Chương 5. Thí nghiệm, Kết quả & So sánh (~9 trang) — *Rubric 2.2, 2.3, 2.4, 2.5*
5.1. Môi trường thực nghiệm & Cấu hình huấn luyện CRNN (GPU/Colab, `epochs=30`, `batch_size=64`, `optimizer=AdamW`, `lr=1e-3`, `CosineAnnealingLR`).  
5.2. Độ đo đánh giá (Polygon $\text{IoU} \ge 0.5$, Precision, Recall, H-mean $F_1$, Word Accuracy, CER, $1 - \text{NED}$, FPS).  
5.3. Kết quả huấn luyện CRNN (*Biểu đồ CTC Loss & Validation Accuracy/CER theo Epoch*).  
5.4. So sánh với Baseline (*Bảng & Biểu đồ 5 cấu hình: MSER+Tesseract, EAST+Tesseract, EAST+CRNN, CRAFT+Tesseract, CRAFT+CRNN+HybridDIP* và đối chiếu với paper gốc).  
5.5. Phân tích định lượng & định tính (*Character-level Confusion Matrix* chỉ rõ cặp hay nhầm `0↔O`, `1↔I`, `5↔S` + Ảnh minh họa ca đúng/ca lỗi & nguyên nhân).  
5.6. **Thí nghiệm Ablation Study** (so sánh từng nấc cải tiến A0 → A1 → A2 → A3).  
5.7. **Đánh giá độ bền vững (Stress Test)** dưới 5 điều kiện khắc nghiệt (Gamma sáng/tối, nhiễu Gaussian, Motion Blur, xoay góc, giảm độ phân giải) và đánh giá mở rộng trên ảnh hóa đơn/biển hiệu thực tế.

### Chương 6. Demo ứng dụng (~3 trang) — *Rubric 1.5*
6.1. Kiến trúc ứng dụng Web Demo bằng Streamlit (`app.py`).  
6.2. Chụp màn hình giao diện thực tế cho cả 3 chế độ: Ảnh (kèm ảnh trung gian DIP, Histogram, phổ FFT, Heatmap, vùng cắt ROI), Camera trực tiếp và Video (hiển thị FPS & tải `.txt`/`.json`).

### Chương 7. Kết luận & Hướng phát triển (~2 trang) — *Rubric 3.1*
7.1. Tổng kết kết quả đạt được.  
7.2. Hạn chế hiện tại (tốc độ CRAFT trên CPU, chữ nghệ thuật quá cong/lóa đèn, tiếng Việt có dấu trên CRNN gốc).  
7.3. Hướng phát triển (tích hợp VietOCR/Transformer cho hóa đơn tiếng Việt, DBNet++, triển khai ONNX/TensorRT thời gian thực).

### Chương 8. Tài liệu tham khảo (Chuẩn IEEE) (~2 trang) — *Rubric 3.4*
- `[1]` R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.
- `[2]` D. Karatzas et al., "ICDAR 2015 Competition on Robust Reading," in *Proc. 13th Int. Conf. Document Analysis and Recognition (ICDAR)*, 2015, pp. 1156–1160.
- `[3]` X. Zhou et al., "EAST: An Efficient and Accurate Scene Text Detector," in *Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)*, 2017, pp. 2642–2651.
- `[4]` Y. Baek, B. Lee, D. Han, S. Yun, and H. Lee, "Character Region Awareness for Text Detection," in *Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)*, 2019, pp. 9365–9374.
- `[5]` B. Shi, X. Bai, and C. Yao, "An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 11, pp. 2298–2304, Nov. 2017.
- `[6]` R. Smith, "An Overview of the Tesseract OCR Engine," in *Proc. 9th Int. Conf. Document Analysis and Recognition (ICDAR)*, 2007, pp. 629–633.
- `[7]` K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," in *Graphics Gems IV*, P. S. Heckbert, Ed. San Diego, CA, USA: Academic Press, 1994, pp. 474–485.
- `[8]` J. Sauvola and M. Pietikäinen, "Adaptive document image binarization," *Pattern Recognit.*, vol. 33, no. 2, pp. 225–236, Feb. 2000.
- `[9]` J. Matas, O. Chum, M. Urban, and T. Pajdla, "Robust wide-baseline stereo from maximally stable extremal regions," *Image Vis. Comput.*, vol. 22, no. 10, pp. 761–767, Sep. 2004.
- `[10]` G. Bradski, "The OpenCV Library," *Dr. Dobb's Journal of Software Tools*, 2000.
