# 📄 Document & Scene Text Detection and OCR (Đề tài 30 — Xử lý ảnh số)

Đồ án cuối kỳ môn **Xử lý ảnh số (HCMUTE)** — Nhóm 2 sinh viên.  
Nhiệm vụ: Phát hiện và nhận dạng chữ trong ảnh chụp tài liệu (**giấy tờ, hóa đơn, biển quảng cáo**) bằng **Tiền xử lý DIP + EAST / CRAFT + Tesseract 5 / CRNN (+ CTC)**.

## Cấu trúc khung dự án (Khởi tạo `main`)

```text
dip-text-detection-ocr/
├── configs/default_config.py           # Khung cấu hình chung (DIP, Detector, Recognizer)
├── src/
│   ├── dip/                            # [SV 1] Tiền xử lý ảnh số (Spatial, Frequency, Geometry)
│   ├── detectors/                      # [SV 1] MSER baseline | [SV 2] EAST, CRAFT (dùng base.py chung)
│   ├── recognizers/                    # [SV 2] Tesseract 5, CRNN + CTC & script fine-tune (dùng base.py chung)
│   └── evaluation/                     # [SV 2] Metrics & Benchmark | [SV 1] Perturbations & Ablation
├── scripts/download_assets.py          # Script tải pre-trained weights (EAST, CRAFT, CRNN ONNX, tessdata)
├── notebooks/                          # Notebook EDA & Colab Train/Eval
├── docs/
│   ├── plan_2_students_roadmap.md      # Bảng chia nhiệm vụ 2 SV (100/100đ) & lộ trình 5 giai đoạn
│   └── report_outline_8_chapters.md    # Đề cương báo cáo 8 chương (≥ 40 trang, chuẩn IEEE)
└── tests/                              # Unit & integration tests
```

## Cài đặt nhanh môi trường

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt

# Tải sẵn trọng số pre-trained vào weights/ (không commit lên Git)
python scripts/download_assets.py
```

## Quy ước làm việc Git (2 sinh viên)

1. Nhánh `main` chỉ giữ **1 commit khởi tạo** chứa bộ khung này.
2. Mỗi giai đoạn, từng thành viên tách nhánh riêng theo `docs/plan_2_students_roadmap.md` (`feat/sv1-...`, `feat/sv2-...`), hoàn thành và test xong mới tạo Pull Request merge vào `main`.
3. **Không commit** thư mục `data/`, `weights/`, `outputs/`, `.venv/` (đã chặn sẵn trong `.gitignore`).
