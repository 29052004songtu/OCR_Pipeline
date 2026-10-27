# Vietnamese Document OCR & Layout Analysis Pipeline

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Inference Engine](https://img.shields.io/badge/Inference-100%25%20CPU%20Optimized-orange.svg)]()
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.16%2B-brightgreen.svg)](https://onnxruntime.ai/)

Hệ thống OCR nhận diện văn bản tiếng Việt độ chính xác cao kết hợp phân tích bố cục tài liệu và trích xuất hình ảnh tự động. Được thiết kế tối ưu hóa để vận hành mượt mà trên **100% CPU thông thường (không cần GPU rời)**.

---

## 1. Yêu cầu Hệ thống & Môi trường

- **Hệ điều hành**: Hỗ trợ 100% trên Linux (Ubuntu, Debian, CentOS...), macOS và Windows.
- **Python**: Khuyến nghị phiên bản `Python 3.10` hoặc `Python 3.11`.
- **Phần cứng**: Chạy trực tiếp trên CPU thông thường (không yêu cầu card đồ họa GPU rời).
- **Bộ nhớ RAM**: Tối thiểu 4 GB (Khuyến nghị từ 8 GB để xử lý tài liệu PDF nhiều trang mượt mà).

---

## 2. Hướng dẫn Cài đặt Nhanh (3 Phút)

### Bước 1: Clone mã nguồn về máy
```bash
git clone <repo_url>
cd <repo_folder>
```

### Bước 2: Tạo môi trường ảo

**Lựa chọn A — Sử dụng Conda (Khuyến nghị):**
```bash
conda create -n vn-ocr python=3.11 -y
conda activate vn-ocr
```

**Lựa chọn B — Sử dụng Python venv chuẩn:**
```bash
python3 -m venv .venv
source .venv/bin/activate     # Trên Linux / macOS
# hoặc: .venv\Scripts\activate  # Trên Windows
```

### Bước 3: Cài đặt các thư viện phụ thuộc
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Lưu ý**: File trọng số siêu nhẹ của bộ phân tích bố cục `models/pp-doclayout-s.onnx` (4.7 MB) đã được tích hợp sẵn trong repo. Trọng số nhận diện chữ tiếng Việt (`vgg_seq2seq.pth`) sẽ được tải tự động trong lần chạy đầu tiên.

---

## 3. Cách chạy qua Dòng lệnh (Terminal CLI - `main.py`)

Hệ thống cung cấp giao diện dòng lệnh `main.py` trực quan và linh hoạt:

### 3.1. Chạy thử trên 1 file ảnh:
```bash
python main.py --input /duong/dan/anh_tai_lieu.png --output-dir output/
```

### 3.2. Chạy thử trên 1 file PDF:
```bash
python main.py --input /duong/dan/tai_lieu.pdf --output-dir output/
```

### 3.3. Chạy hàng loạt trên cả một thư mục chứa nhiều file PDF / ảnh:
```bash
python main.py --input /duong/dan/thu_muc_chua_tai_lieu/ --output-dir output/
```

### 3.4. Tùy chọn tự động nén toàn bộ kết quả thành file ZIP:
```bash
python main.py --input /duong/dan/tai_lieu.pdf --output-dir output/ --zip
```

### Cấu trúc Thư mục Kết quả Tự động Sinh ra:
Sau khi xử lý, kết quả của từng tài liệu sẽ được lưu tại `output/<ten_tai_lieu>/` với cấu trúc ngăn nắp:

```text
output/<ten_tai_lieu>/
├── 01_original_pages/     # Ảnh gốc từng trang với chất lượng render sắc nét
├── 02_annotated_boxes/    # Ảnh trực quan hóa Bounding Box (Xanh lá: Text OCR, Cam: Hình ảnh/Bố cục)
├── 03_extracted_figures/  # Toàn bộ hình ảnh, biểu đồ, sơ đồ được cắt riêng lẻ
├── 04_extracted_text/     # Văn bản trích xuất: file text từng trang và file gộp toàn tài liệu
└── summary_telemetry.json # Báo cáo chi tiết: thời gian từng khâu (Layout, Det, Rec), danh sách hình ảnh
```

---

## 4. Cách chạy Giao diện Web Demo (`app_demo.py`)

Hệ thống tích hợp sẵn ứng dụng Web tương tác hiện đại bằng Streamlit:

### Bước 1: Khởi chạy Web App
```bash
streamlit run app_demo.py
```

Ứng dụng sẽ tự động mở trên trình duyệt tại địa chỉ: `http://localhost:8501`.

### Bước 2: Trải nghiệm trên giao diện Web
1. **Tải tài liệu lên**: Kéo thả 1 hoặc nhiều file PDF hoặc hình ảnh (PNG, JPG).
2. **Xem trước & Tùy chọn**: Xem trực quan tài liệu, chọn khoảng trang cần xử lý nếu là file PDF.
3. **Bấm "Bắt đầu Nhận diện OCR"**: Theo dõi tiến trình xử lý từng trang và các chỉ số thời gian thực (Layout, Detection, Recognition, CPU, RAM).
4. **Xem kết quả trực quan (Side-by-Side)**:
   - Cột trái: Ảnh tài liệu với bounding box trực quan.
   - Cột phải: Văn bản tiếng Việt trích xuất hoàn chỉnh, có nút copy nhanh.
   - Thư viện hình ảnh: Xem và tải riêng từng biểu đồ, sơ đồ minh họa được bóc tách.
5. **Tải trọn bộ kết quả**: Nhấp nút **"Tải Trọn Bộ Kết Quả (ZIP)"** để tải về toàn bộ 5 phần được đóng gói sẵn.

---

## 5. Tùy chọn Cấu hình Nâng cao (`.env`)

Mặc định hệ thống tự động phát hiện số nhân/luồng CPU của máy để tối ưu hiệu năng. Bạn có thể tùy biến bằng cách sao chép file `.env.example`:

```bash
cp .env.example .env
```

Và điều chỉnh các thông số mong muốn:
- `OCR_CPU_THREADS=auto`: Tự động hoặc cố định số luồng CPU (ví dụ: `4`).
- `OCR_RENDER_SCALE=2.0`: Hệ số phóng đại render PDF (mặc định `2.0` ~ 147 DPI cho độ nét cao).
- `OCR_ENABLE_FIGURES=true`: Bật/tắt bóc tách hình ảnh, bảng biểu (`true` / `false`).
- `OCR_LAYOUT_THRESHOLD=0.40`: Ngưỡng tin cậy của mô hình nhận diện bố cục.

---

## 6. Giấy phép Bản quyền (License)

Dự án được phân phối theo giấy phép mã nguồn mở **Apache License 2.0**. Xem chi tiết tại file [LICENSE](LICENSE).
