# Vietnamese Document OCR & Layout Analysis Pipeline

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Inference Engine](https://img.shields.io/badge/Inference-100%25%20CPU%20Optimized-orange.svg)]()
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.16%2B-brightgreen.svg)](https://onnxruntime.ai/)
[![Distributed Architecture](https://img.shields.io/badge/Distributed%20V3-Redis%20Streams%20%2B%20MinIO-red.svg)]()

Hệ thống OCR nhận diện văn bản tiếng Việt độ chính xác cao kết hợp phân tích bố cục tài liệu và trích xuất hình ảnh tự động. Được thiết kế tối ưu hóa chuyên sâu để vận hành tốc độ cao trên **100% CPU thông thường (không cần GPU rời)** và hỗ trợ linh hoạt 2 chế độ vận hành: **Độc lập (Standalone)** và **Phân tán Đa yêu cầu 3-Workers (Distributed V3)**.

---

## 1. Tổng quan & Yêu cầu Hệ thống

### 1.1. Hai chế độ vận hành linh hoạt

| Tiêu chí | ⚡ Chế độ Độc lập (Standalone) | 🚀 Chế độ Phân tán 3-Workers (Distributed V3) |
| :--- | :--- | :--- |
| **Mục đích** | Thử nghiệm nhanh, phân tích tài liệu cá nhân | Phục vụ production, chịu tải đa yêu cầu đồng thời |
| **Kiến trúc** | In-process Monolith (Chạy trực tiếp) | Cụm 3-Workers: Splitter → OCR Engine → Postprocess |
| **Hạ tầng phụ trợ** | **Không cần** bất kỳ dịch vụ ngoài nào | Redis 7+ (Streams Broker) & MinIO (S3 Storage) |
| **Cơ chế truyền dữ liệu**| RAM nội bộ | Fast Local Disk Staging + MinIO Presigned SigV4 |
| **Cách khởi chạy** | `python main.py` hoặc Streamlit UI | `docker compose up -d` + `python run_workers.py` |

### 1.2. Yêu cầu Hệ thống & Môi trường

- **Hệ điều hành**: Tương thích hoàn toàn trên Linux (Ubuntu, Debian, CentOS, Fedora, Arch...), macOS và Windows 10/11.
- **Python**: Khuyến nghị phiên bản `Python 3.10` hoặc `Python 3.11`.
- **Phần cứng**: Chạy trực tiếp trên CPU thông thường (tối thiểu 2 Cores; thuật toán *Dynamic Hardware Auto-Profiling* sẽ tự động nhận diện và phân bổ luồng CPU tối ưu).
- **Bộ nhớ RAM**:
  - Chế độ Độc lập: Tối thiểu 4 GB (Khuyến nghị 8 GB cho tài liệu PDF nhiều trang).
  - Chế độ Phân tán: Khuyến nghị từ 8 GB đến 16 GB để chạy đồng thời cụm 3 Workers và xử lý đa tác vụ song song mượt mà.

---

## 2. Cài đặt Môi trường Python (3 Phút)

### Bước 1: Clone mã nguồn về máy
```bash
git clone <repo_url>
cd OCR_Pipeline_Test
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

### Bước 3: Cài đặt các thư viện phụ thuộc & tạo file cấu hình
```bash
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

> **Lưu ý về Trọng số Mô hình (Weights):**
> - Mô hình phân tích bố cục siêu nhẹ `models/pp-doclayout-s.onnx` (4.7 MB) đã được tích hợp sẵn trong repo.
> - Trọng số Text Detection PP-OCRv6 và Text Recognition VietOCR (`vgg_seq2seq.pth`) sẽ được tải tự động và lưu vào cache trong lần khởi chạy đầu tiên.

---

## 3. Thiết lập Hạ tầng Phân tán (Redis + MinIO + 3 Workers)

> 💡 **Mẹo:** Nếu bạn chỉ muốn chạy thử nghiệm nhanh ở **Chế độ Độc lập (Standalone)**, bạn có thể **bỏ qua Mục 3** và nhảy thẳng tới **Mục 4.1**.

### 3.1. Bật Hạ tầng Dịch vụ (Redis Broker + MinIO Object Storage)

#### Cách 1: Khuyến nghị — Nhanh nhất với Docker / Podman Compose
File `docker-compose.yml` đã được định cấu hình sẵn sàng với Redis 7 Alpine và MinIO S3 Object Storage:

```bash
# Khởi chạy ngầm toàn bộ dịch vụ (chọn lệnh phù hợp với hệ thống của bạn):
docker compose up -d
# hoặc nếu dùng Podman Compose:
podman-compose up -d     # (hoặc: podman compose up -d)

# Kiểm tra trạng thái các container đang chạy
docker compose ps        # (hoặc: podman-compose ps)
```
*(💡 Mẹo: Nếu máy bạn dùng Podman và chưa có sẵn lệnh `podman-compose`, bạn có thể cài nhanh bằng `pip install podman-compose`).*

- **Redis Stream Broker**: Lắng nghe tại cổng `localhost:6379`.
- **MinIO S3 API Endpoint**: Lắng nghe tại cổng `http://localhost:9000`.
- **MinIO Web Console (Giao diện Quản trị)**: Truy cập trình duyệt tại `http://localhost:9001`:
  - **Tài khoản mặc định**: `minioadmin`
  - **Mật khẩu mặc định**: `minioadmin`
  - Hai bucket `ocr-inbound` và `ocr-artifacts` được tự động khởi tạo khi container bật lên.

Để dừng hạ tầng khi hoàn tất công việc:
```bash
docker compose down
```

#### Cách 2: Cài đặt & Khởi chạy trực tiếp trên máy (Không dùng Docker)
Nếu không sử dụng Docker, bạn có thể cài đặt trực tiếp trên hệ thống:

**Trên Ubuntu / Debian:**
```bash
# 1. Cài đặt và bật Redis Server
sudo apt update && sudo apt install redis-server -y
sudo systemctl start redis-server

# 2. Cài đặt và khởi chạy MinIO Server
wget https://dl.min.io/server/minio/release/linux-amd64/minio
chmod +x minio
mkdir -p /tmp/minio_data/ocr-inbound /tmp/minio_data/ocr-artifacts
MINIO_ROOT_USER=minioadmin MINIO_ROOT_PASSWORD=minioadmin ./minio server /tmp/minio_data --console-address :9001
```

**Trên macOS:**
```bash
# 1. Cài đặt và bật Redis Server
brew install redis minio/stable/minio
brew services start redis

# 2. Khởi chạy MinIO Server
mkdir -p /tmp/minio_data/ocr-inbound /tmp/minio_data/ocr-artifacts
MINIO_ROOT_USER=minioadmin MINIO_ROOT_PASSWORD=minioadmin minio server /tmp/minio_data --console-address :9001
```

### 3.2. Khởi chạy Cụm 3 Workers Phân Tán

Hệ thống phân tán V3 bao gồm 3 Workers chuyên trách:
1. **Worker 1 (Splitter Worker)**: Phân tách tài liệu PDF/ảnh, đưa trang vào bộ nhớ đệm và fan-out task tới Redis Stream `stream:tasks:ocr`.
2. **Worker 2 (OCR & Layout Engine)**: Thực thi DBNet Detection, VietOCR Recognition và PP-DocLayout-S bóc tách hình ảnh.
3. **Worker 3 (Postprocessor & Aggregator)**: Đóng gói kết quả 5 phần, tạo file ZIP, tải artifacts lên MinIO và phát sinh Presigned SigV4 URLs.

#### Lựa chọn A — Khởi chạy đồng thời cả 3 Workers bằng 1 lệnh duy nhất (Khuyến nghị):
```bash
python run_workers.py
```
*Tùy chọn nâng cao:*
- Chạy với nhiều worker OCR song song: `python run_workers.py --ocr-workers 2`
- Kiểm tra sức khỏe kết nối & hàng đợi: `python run_workers.py status`
- Dọn dẹp sạch sẽ hàng đợi và thư mục đĩa tạm: `python run_workers.py clean`

#### Lựa chọn B — Khởi chạy riêng lẻ từng Worker trên từng Terminal (Dành cho Debug / Giám sát):
- **Terminal 1 (Worker 1 - Splitter):**
  ```bash
  python -m distributed.worker_splitter
  ```
- **Terminal 2 (Worker 2 - OCR Engine):**
  ```bash
  python -m distributed.worker_ocr
  ```
- **Terminal 3 (Worker 3 - Postprocessor):**
  ```bash
  python -m distributed.worker_postprocess
  ```

---

## 4. Hướng dẫn Chạy Test trên Dòng lệnh (Terminal CLI - `main.py`)

Giao diện dòng lệnh `main.py` hỗ trợ đầy đủ cả hai chế độ thực thi:

### 4.1. Chạy Chế độ Trực tiếp (Standalone — Không cần Redis / MinIO)

Chế độ mặc định xử lý tức thì in-process:

```bash
# 1. Chạy thử nghiệm trên 1 file ảnh
python main.py --input path/to/image.png --output-dir output/

# 2. Chạy thử nghiệm trên 1 file PDF (tự động nhận diện toàn bộ số trang)
python main.py --input path/to/document.pdf --output-dir output/

# 3. Chỉ định khoảng trang cụ thể cần xử lý trong PDF (ví dụ: từ trang 1 đến trang 5)
python main.py --input path/to/document.pdf --pages 1-5 --output-dir output/

# 4. Quét và xử lý hàng loạt toàn bộ file trong một thư mục
python main.py --input path/to/folder_of_docs/ --output-dir output/

# 5. Tự động đóng gói kết quả thành file .zip tiện lợi
python main.py --input path/to/document.pdf --output-dir output/ --zip
```

### 4.2. Chạy Chế độ Phân tán 3-Workers (Distributed V3 — Qua Redis Streams & MinIO)

*(Đảm bảo hạ tầng Docker và cụm `python run_workers.py` đang hoạt động)*

Thêm cờ `--mode distributed` (hoặc cờ ngắn `--distributed`):

```bash
# 1. Gửi 1 file PDF vào cụm phân tán và theo dõi tiến độ thời gian thực
python main.py --input path/to/document.pdf --output-dir output/ --mode distributed

# 2. Xử lý đồng thời cả thư mục nhiều tài liệu để kiểm nghiệm khả năng chịu tải đa yêu cầu
python main.py --input path/to/folder_of_docs/ --output-dir output/ --distributed

# 3. Phân tán kèm tự động đóng gói file ZIP hoàn chỉnh
python main.py --input path/to/document.pdf --output-dir output/ --distributed --zip
```

### 4.3. Cấu trúc Thư mục Kết quả Tự động Sinh ra (5 Phần Chuẩn Hóa)

Sau khi xử lý thành công, kết quả của mỗi tài liệu sẽ được tổ chức ngăn nắp tại `output/<ten_tai_lieu>/`:

```text
output/<ten_tai_lieu>/
├── 01_original_pages/     # Ảnh gốc từng trang được render sắc nét (~147 DPI)
│   ├── page_0001.png
│   └── page_0002.png
├── 02_annotated_boxes/    # Ảnh trực quan hóa Bounding Boxes
│   ├── page_0001_boxes.png  # (Xanh lá: Text OCR | Cam: Hình ảnh/Bố cục PP-DocLayout-S)
│   └── page_0002_boxes.png
├── 03_extracted_figures/  # Toàn bộ hình ảnh, biểu đồ, sơ đồ minh họa được cắt riêng lẻ
│   ├── page_0001_fig_00.png
│   └── page_0001_fig_01.png
├── 04_extracted_text/     # Toàn bộ văn bản trích xuất
│   ├── page_0001.txt      # Văn bản riêng của từng trang
│   ├── page_0002.txt
│   └── <ten_tai_lieu>_full.txt # Văn bản hợp nhất toàn bộ tài liệu
├── summary_telemetry.json # Báo cáo đo lường chi tiết (Layout, Det, Rec latencies, CPU/RAM, thống kê)
└── <ten_tai_lieu>_complete.zip # File ZIP trọn bộ đóng gói 1-click (khi dùng cờ --zip)
```

---

## 5. Hướng dẫn Chạy Giao diện Web Demo (`app_demo.py`)

Hệ thống tích hợp sẵn ứng dụng Web tương tác hiện đại bằng Streamlit, cho phép xem kết quả trực quan và theo dõi trạng thái hệ thống trong thời gian thực.

### Bước 1: Khởi chạy ứng dụng Web
```bash
streamlit run app_demo.py
```
Ứng dụng sẽ tự động mở trên trình duyệt tại: `http://localhost:8501`.

### Bước 2: Trải nghiệm các tính năng trên giao diện
1. **Lựa chọn Chế độ Thực thi trên Sidebar:**
   - **⚡ Chế độ Trực tiếp (Standalone V2 In-Memory)**: Xử lý trực tiếp, không cần bật Redis hay MinIO.
   - **🚀 Chế độ Phân tán 3-Workers (Distributed Redis Streams + MinIO V3)**: Bảng trạng thái cụm sẽ tự động kiểm tra tình trạng kết nối của Redis, MinIO và các Workers.
2. **Kéo thả Tải lên Tài liệu:** Hỗ trợ cùng lúc 1 hoặc nhiều file PDF và hình ảnh (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`).
3. **Tùy chỉnh thông số:** Chọn khoảng trang PDF cần quét, hệ số render scale (`1.5` hoặc `2.0`), bật/tắt bóc tách hình ảnh.
4. **Bấm "Bắt đầu Nhận diện OCR":** Theo dõi thanh tiến trình thời gian thực và đo lường độ trễ từng khâu (Layout detection, Text detection, Recognition, Tải MinIO).
5. **Xem kết quả trực quan Side-by-Side:**
   - **Cột Trái**: Ảnh tài liệu với bounding box trực quan sắc nét.
   - **Cột Phải**: Văn bản tiếng Việt nhận dạng đầy đủ dấu, hỗ trợ 1 nút bấm sao chép (copy) toàn văn.
   - **Thư viện Hình ảnh**: Duyệt và phóng to từng sơ đồ, bảng biểu, hình minh họa được bóc tách.
6. **Tải về kết quả:** Nhấp nút **"Tải Trọn Bộ Kết Quả (ZIP)"** hoặc nhấp vào các đường dẫn **MinIO Presigned URLs (SigV4)** an toàn.

---

## 6. Cấu trúc Dự án & Tùy chỉnh Cấu hình (`.env`)

### 6.1. Sơ đồ Cấu trúc Mã nguồn

```text
.
├── ocr_pipeline/              # Module Pipeline OCR Lõi (Standalone & Engine chung)
│   ├── config.py              # Dynamic Hardware Auto-Profiling & cấu hình OcrConfig
│   ├── detector.py            # PaddleOCR PP-OCRv6 DBNet Text Detection & Orientation
│   ├── recognizer.py          # VietOCR VGG-Seq2Seq PyTorch Text Recognition Engine
│   ├── layout_detector.py     # PP-DocLayout-S ONNX Runtime Document Layout Analysis
│   ├── geometry.py            # Xử lý hình học, cắt ảnh, vẽ bounding box, associate
│   ├── filters.py             # Bộ lọc hình học & heuristic box filter
│   ├── postprocessor.py       # Khử lặp n-gram & chuẩn hóa văn bản
│   ├── exporter.py            # Xuất cấu trúc 5 phần chuẩn hóa & nén ZIP
│   └── pipeline.py            # Lớp điều phối cấp cao VietnameseOcrPipeline
├── distributed/               # Phân hệ Kiến trúc Phân tán Đa yêu cầu 3-Workers (V3)
│   ├── config.py              # Cấu hình DistributedSettings (Redis, MinIO, Staging, Webhook)
│   ├── redis_coordinator.py   # Quản lý Redis Streams, Groups, Jobs & Pending Tasks
│   ├── lua_scripts.py         # 3 kịch bản Redis Lua nguyên tử (Task Claiming, Ack, Purge)
│   ├── minio_storage.py       # Quản lý S3 Storage, Upload đa luồng & Presigned SigV4
│   ├── disk_staging.py        # Quản lý thư mục đĩa tạm trung gian & cơ chế tự dọn dẹp
│   ├── webhook_dispatcher.py  # Dispatcher HTTP Webhook gửi kết quả hoàn thành với HMAC
│   ├── cluster_manager.py     # Supervisor quản lý vòng đời 3-Workers tập trung
│   ├── client.py              # DistributedOcrClient gửi tác vụ và nhận kết quả
│   ├── worker_splitter.py     # Worker 1: Phân rã PDF/ảnh & Redis fan-out
│   ├── worker_ocr.py          # Worker 2: OCR & Layout Analysis Engine
│   └── worker_postprocess.py  # Worker 3: Tổng hợp, nén ZIP, upload MinIO & Webhook
├── models/
│   └── pp-doclayout-s.onnx    # Trọng số mô hình PP-DocLayout-S ONNX siêu nhẹ (4.7 MB)
├── docker-compose.yml         # File Docker Compose khởi chạy Redis 7 & MinIO
├── run_workers.py             # Trình quản lý & khởi chạy cụm 3 Workers phân tán
├── main.py                    # Giao diện dòng lệnh CLI (Standalone & Distributed)
├── app_demo.py                # Giao diện Web Demo Streamlit trực quan
├── requirements.txt           # Danh mục thư viện Python phụ thuộc
└── .env.example               # Mẫu thiết lập biến môi trường tùy chỉnh
```

### 6.2. Bảng Tùy biến Cấu hình Môi trường (`.env`)

Sao chép `.env.example` thành `.env` để điều chỉnh khi cần ghi đè các giá trị mặc định:

| Biến Môi Trường | Giá Trị Mặc Định | Mô Tả Chức Năng |
| :--- | :--- | :--- |
| **`OCR_CPU_THREADS`** | `auto` | Số luồng CPU chung (hoặc dùng thuật toán tự động tính theo số nhân thực tế) |
| **`OCR_DET_THREADS`** | `6` (trên 4C/8T) | Số luồng CPU phân bổ riêng cho Text Detection DBNet |
| **`OCR_ORI_THREADS`** | `4` (trên 4C/8T) | Số luồng CPU cho bộ phân loại hướng dòng chữ PP-LCNet |
| **`OCR_LAYOUT_THREADS`** | `4` (trên 4C/8T) | Số luồng CPU cho PP-DocLayout-S ONNX Runtime |
| **`OCR_TORCH_THREADS`** | `4` (trên 4C/8T) | Số luồng CPU cho VietOCR PyTorch Recognition |
| **`OCR_RENDER_SCALE`** | `2.0` | Hệ số render PDF (`2.0` ~ 147 DPI; `1.5` ~ 110 DPI) |
| **`OCR_ENABLE_FIGURES`** | `true` | Bật/tắt phân hệ bóc tách hình ảnh, sơ đồ minh họa (`true` / `false`) |
| **`OCR_LAYOUT_THRESHOLD`**| `0.40` | Ngưỡng tin cậy tối thiểu để nhận diện hộp bố cục (0.0 - 1.0) |
| **`OCR_OUTPUT_DIR`** | `output` | Thư mục xuất bản kết quả mặc định |
| **`REDIS_URL`** | `redis://localhost:6379/0` | Đường dẫn kết nối Redis Stream Broker |
| **`MINIO_INTERNAL_ENDPOINT`**| `localhost:9000` | Địa chỉ S3 nội bộ của MinIO để các Workers upload dữ liệu |
| **`MINIO_PUBLIC_ENDPOINT`** | `localhost:9000` | Địa chỉ công khai dùng để sinh Presigned URLs cho Client/Web |
| **`MINIO_ACCESS_KEY`** | `minioadmin` | Access Key đăng nhập MinIO (khớp với docker-compose.yml) |
| **`MINIO_SECRET_KEY`** | `minioadmin` | Secret Key đăng nhập MinIO (khớp với docker-compose.yml) |
| **`MINIO_INBOUND_BUCKET`** | `ocr-inbound` | Tên bucket MinIO chứa tài liệu đầu vào |
| **`MINIO_ARTIFACTS_BUCKET`**| `ocr-artifacts` | Tên bucket MinIO lưu trữ sản phẩm đầu ra hoàn chỉnh |
| **`OCR_STAGING_DIR`** | `/tmp/ocr_staging` | Thư mục đĩa tạm trung gian tốc độ cao giữa Worker 1 và Worker 2 |
| **`SPLITTER_PIPELINE_BATCH_SIZE`** | `5` | Kích thước batch pipeline khi Splitter đẩy tác vụ trang vào Redis Stream |
| **`MINIO_UPLOAD_WORKERS`** | `16` | Số luồng song song dùng để upload dữ liệu lên MinIO |
| **`WEBHOOK_TIMEOUT_SECONDS`**| `30` | Thời gian timeout khi gửi webhook thông báo kết quả hoàn thành |
| **`WEBHOOK_MAX_RETRIES`** | `3` | Số lần gửi lại tối đa khi webhook gặp lỗi mạng, timeout hoặc HTTP 5xx |
| **`WEBHOOK_BACKOFF_FACTOR`** | `0.5` | Hệ số lùi hàm mũ (Exponential Backoff) giữa các lần thử lại webhook |
| **`WEBHOOK_MAX_CONNECTIONS`** | `50` | Số kết nối HTTP tối đa trong Connection Pool của Webhook Dispatcher |
| **`WEBHOOK_MAX_KEEPALIVE_CONNECTIONS`** | `10` | Số kết nối Keep-Alive tối đa được duy trì trong Pool để tái sử dụng |

---

## 7. Giấy phép Bản quyền (License)

Dự án được phân phối theo giấy phép mã nguồn mở **Apache License 2.0**. Xem chi tiết tại tệp [LICENSE](LICENSE).
