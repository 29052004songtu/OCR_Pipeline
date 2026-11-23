# Vietnamese Document OCR & Layout Analysis Pipeline (V3.2 Production)

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-green.svg)](LICENSE)
[![Inference Engine](https://img.shields.io/badge/Inference-100%25%20CPU%20Optimized-orange.svg)]()
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-1.16%2B-brightgreen.svg)](https://onnxruntime.ai/)
[![Distributed Architecture](https://img.shields.io/badge/Distributed%20V3.2-Redis%20Streams%20%2B%20MinIO%20Zero--Disk-red.svg)]()

A high-accuracy Vietnamese document OCR, layout analysis (**PP-DocLayout-S**), and figure extraction pipeline engineered for CPU-only environments (no discrete GPU required). The system supports two flexible execution modes: **Standalone (Single-Node)** and **Distributed 3-Worker Zero-Disk (Redis Streams + MinIO S3)** for concurrent multi-request workloads.

### Key Highlights of V3.2 Production

- **Standardized Open-Source Core (Apache 2.0):** Integrates `PP-DocLayout-S` (ONNX Runtime layout analysis across 23 classes, including 16 text layout classes), `PaddleOCR PP-OCRv6 DBNet` (text line detection), `PP-LCNet` (language-agnostic 180° page-level orientation voting), and `VietOCR (vgg_seq2seq)`.
- **Long-Line Aspect-Ratio Protection (`filters.py`):** Prevents valid wide horizontal text lines from being dropped by heuristic aspect-ratio filters (`max_aspect_ratio`), preserving dense academic and administrative prose.
- **Deterministic Vietnamese Post-Processing (`postprocessor.py`):** Applies 6 universal Vietnamese punctuation normalization rules paired with a **Code & URL Syntax Guard** to eliminate repeated n-gram artifacts and sequential decoding hallucinations without corrupting code snippets or links.
- **Scale-Invariant Two-Level Layout-Guided XY-Cut:** Reconstructs natural reading order across `PP-DocLayout-S` structural blocks (`doc_title`, `paragraph_title`, `text`, `algorithm`, `table`, `formula`, `footnote`, etc.) normalized by median line height $H_{\text{med}}$.
- **Dual Export Mode (RAG/LLM-Ready):** Configurable switch to include or exclude OCR text detected inside embedded figures from the primary reading text (`--include-figure-text` / `--no-figure-text`).
- **Hybrid Layout-Guided Recognizer:** Optional routing of `algorithm`/code blocks to `latin_PP-OCRv5_mobile_rec` (ONNX CTC) while keeping Vietnamese prose on `VietOCR VGG-Seq2Seq` (`--hybrid-code` / `--enable-hybrid-routing`).
- **Distributed V3.2 Zero-Disk Architecture (Redis Streams + MinIO Pull-by-ID):**
  - **Backend Pull-by-ID Contract:** Backends upload documents to `ocr-inbound` and push lightweight `{request_id, file_id}` events to Redis Streams; Workers pull directly by `file_id`.
  - **Zero-Disk In-Memory Streaming & Adaptive Buffering:** Dynamically streams files via `io.BytesIO` or chunked `SpooledTemporaryFile` based on available RAM (`OCR_MAX_INPUT_FILE_MB=0`), maintaining `0` orphan staging files in `/tmp/ocr_staging`.
  - **Automated Artifact Lifecycle (MinIO ILM):** Bucket `ocr-artifacts` automatically expires objects after 1 day (`MINIO_ARTIFACTS_EXPIRE_DAYS=1`).
  - **Resilient HMAC Webhooks & Anti-413 Slim Mode:** Delivers AWS SigV4 presigned URLs and `HMAC-SHA256` signed payloads (`X-Signature-SHA256`, `X-Signature-Timestamp` signed over `"{timestamp}." + body_bytes`), automatically deduplicating `pages` and switching to `payload_mode: "slim"` when exceeding `WEBHOOK_MAX_PAYLOAD_KB` (default `512 KB`) to prevent `HTTP 413` errors.
  - **Production Queue Hardening:** Fair Queuing (`high` / `normal` / `bulk`), atomic idempotent page accounting via Lua `SADD`, persistent Redis **AOF + RDB**, **Activity/Stall Watchdog** with dynamic per-page timeout budgets, and **Poison-Pill DLQ Routing**.
- **4-Tier Multi-File Streamlit Web UI (`app_demo.py`):** Upload and process mixed batches of PDFs and images concurrently, inspect per-document and per-page visual overlays, and download individual or batch `.zip` archives.

---

## 1. Overview & System Requirements

### 1.1. Execution Modes

| Feature | Standalone Mode (V3.2) | Distributed 3-Worker Mode (Zero-Disk V3.2) |
| :--- | :--- | :--- |
| **Target Use Case** | Quick testing, local single-user analysis | Multi-request production workloads |
| **Architecture** | In-process single runtime | 3 decoupled workers: Splitter → OCR Engine → Postprocessor |
| **External Dependencies** | **None** | Redis 7+ (Streams Broker, AOF/RDB) & MinIO (S3 Object Storage) |
| **Data Transport** | Local RAM / disk | Zero-Disk In-Memory Streaming via MinIO S3 (`0` files in `/tmp/ocr_staging`) |
| **Trigger Contract** | Local file path or directory | Local file path or MinIO Pull-by-ID (`--file-id <key>`) |
| **Queue Scheduling** | Sequential per page | Fair Queuing (`high` / `normal` / `bulk`), Lua `SADD`, Backpressure, Watchdog |
| **Outputs** | Standardized 5-part folder & optional ZIP | MinIO `ocr-artifacts` (1-day ILM) + HMAC-SHA256 Webhook + SigV4 URLs |
| **Entry Command** | `python main.py` or `streamlit run app_demo.py` | `docker compose up -d` + `python run_workers.py` |

### 1.2. System Requirements

- **OS:** Linux (Ubuntu, Debian, Fedora, Arch, CentOS), macOS, or Windows 10/11.
- **Python:** `Python 3.10` or `Python 3.11` recommended.
- **CPU:** Runs 100% on standard CPUs (minimum 2 cores). *Dynamic Hardware Auto-Profiling* automatically tunes thread pools (e.g., on 4 Cores / 8 Threads: `det_threads=4`, `ori_threads=4`, `layout_threads=4`, `torch_threads=4`).
- **RAM:**
  - **Standalone:** Minimum 4 GB (8 GB recommended for large multi-page PDFs).
  - **Distributed:** 8–16 GB recommended for running all 3 workers and concurrent requests smoothly.

---

## 2. Quick Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/29052004songtu/OCR_Pipeline.git
cd OCR_Pipeline
```

### Step 2: Create a Virtual Environment

**Option A — Conda (Recommended):**
```bash
conda create -n vn-ocr python=3.11 -y
conda activate vn-ocr
```

**Option B — Standard Python `venv`:**
```bash
python3 -m venv .venv
source .venv/bin/activate     # Linux / macOS
# or: .venv\Scripts\activate  # Windows
```

### Step 3: Install Dependencies & Configure Environment
```bash
pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

> **Model Weights Note:**
> - `models/pp-doclayout-s.onnx` (4.7 MB) is bundled directly in the repository.
> - `PP-OCRv6_small_det`, `PP-LCNet_x1_0_textline_ori`, `VietOCR` (`vgg_seq2seq`), and `latin_PP-OCRv5_mobile_rec` (when `--hybrid-code` is enabled) are downloaded automatically and cached on first run.

---

## 3. Distributed Infrastructure Setup (Redis + MinIO + 3 Workers)

> **Tip:** If you only want to run **Standalone Mode**, skip Section 3 and jump directly to **Section 4.1**.

### 3.1. Start Infrastructure Containers

`docker-compose.yml` provisions three services:
1. **`ocr_redis` (Redis 7 Alpine):** Configured with dual persistence (**AOF** `--appendonly yes --appendfsync everysec` and **RDB** `--save 900 1 --save 300 10 --save 60 10000`) and `noeviction` memory policy on `127.0.0.1:6379`.
2. **`ocr_minio` (MinIO S3):** Persistent storage backed by `minio_data`, bound to `127.0.0.1:9000` (S3 API) and `127.0.0.1:9001` (Web Console).
3. **`ocr_minio_init` (`jumpserver/mc`):** Automatically creates `ocr-inbound` and `ocr-artifacts` buckets and configures a 1-day ILM expiration rule on `ocr-artifacts`.

```bash
# Start Redis and MinIO in the background
docker compose up -d
# or with Podman Compose:
podman-compose up -d

# Verify containers are healthy
docker compose ps
```

- **MinIO S3 API:** `http://localhost:9000`
- **MinIO Web Console:** `http://localhost:9001` (default credentials: `minioadmin` / `minioadmin`)

To stop containers:
```bash
docker compose down
```

### 3.2. Launch the 3-Worker Cluster

- **Worker 1 (`worker_splitter.py`):** Consumes `stream:tasks:split`, streams PDFs/images in memory from MinIO `ocr-inbound`, renders pages (`render_scale=1.5` default), enforces backpressure, and dispatches page tasks to Fair Queuing streams (`high` / `normal` / `bulk`).
- **Worker 2 (`worker_ocr.py`):** Prioritizes `stream:tasks:ocr:high` → `stream:tasks:ocr` → `stream:tasks:ocr:bulk`, runs `VietnameseOcrPipeline`, records idempotent completion via Lua `SADD`, and triggers post-processing on the final page.
- **Worker 3 (`worker_postprocess.py`):** Aggregates completed pages in memory, computes telemetry, builds in-memory `.zip` archives via `SpooledTemporaryFile`, uploads artifacts to `ocr-artifacts`, generates SigV4 presigned URLs, and dispatches adaptive HMAC-SHA256 webhooks.

#### Option A — Single-Command Supervisor (Recommended)
```bash
python run_workers.py
```
*Useful subcommands & flags:*
- Scale concurrent OCR engine processes: `python run_workers.py --ocr-workers 2`
- Inspect Redis Stream depths, worker heartbeats & MinIO connectivity: `python run_workers.py status`
- Purge stale Redis queues, job state, and orphan staging directories: `python run_workers.py clean`

#### Option B — Individual Worker Terminals (Debugging / Multi-Node)
```bash
# Terminal 1: Splitter Worker
python -m distributed.worker_splitter

# Terminal 2: OCR Engine Worker
python -m distributed.worker_ocr

# Terminal 3: Postprocessor & Webhook Worker
python -m distributed.worker_postprocess
```

---

## 4. Command-Line Usage (`main.py`)

Run `python main.py --help` to inspect all options:

| CLI Flag | Default | Description |
| :--- | :--- | :--- |
| `--input`, `-i` | `None` | Path to a PDF, single image, or directory of documents |
| `--file-id FILE_ID` | `None` | Pre-uploaded MinIO object key in `ocr-inbound` (Distributed Pull-by-ID) |
| `--output`, `--output-dir`, `-o` | `output` (or `OCR_OUTPUT_DIR`) | Root directory for structured outputs |
| `--pages`, `-p` | `None` (all pages) | Page range specification for PDFs (e.g., `'1-5'`, `'1,3,5'`, `'2'`) |
| `--scale`, `-s` | `1.5` | PDF render scale (`1.5` ≈ 110 DPI default; `2.0` ≈ 147 DPI) |
| `--export-structure` / `--no-export-structure` | `True` (`--export-structure`) | Enable/disable standardized 5-part output directory structure |
| `--no-figures` | `False` | Disable cropping and saving embedded figures/charts |
| `--include-figure-text` / `--no-figure-text` | `True` (`--include-figure-text`) | **Dual Export Mode:** include or strip text inside figures from main output text (cleaner for RAG/LLM) |
| `--hybrid-code`, `--enable-hybrid-routing` | `False` | Route `algorithm`/code blocks to Latin CTC recognizer while keeping prose on VietOCR |
| `--save-visualizations` / `--no-visualizations` | `False` (`--no-visualizations`) | Save annotated bounding box images (`02_annotated_boxes`); disabled by default to save RAM & storage |
| `--zip` | `False` | Package each document's output folder into a `<doc>_complete.zip` archive |
| `--mode` | `standalone` | Execution mode: `standalone` or `distributed` |
| `--distributed` | — | Shorthand for `--mode distributed` |
| `--priority` | `normal` | Fair Queuing priority for distributed jobs: `high`, `normal`, or `bulk` |
| `--job-status REQUEST_ID` | `None` | Query real-time status of a distributed job via `DistributedOcrClient.get_job_status()` |

### 4.1. Standalone Mode Examples (No Redis / MinIO Required)

```bash
# 1. Process a single image
python main.py --input path/to/image.png --output-dir output/

# 2. Process a PDF with standard V3.2 settings (scale=1.5)
python main.py --input path/to/document.pdf --output-dir output/

# 3. Process specific pages cleanly for RAG/LLM ingestion (exclude text inside figures)
python main.py --input path/to/document.pdf --pages 1-5 --no-figure-text --output-dir output/

# 4. Enable Hybrid Code Recognizer for documents with code snippets
python main.py --input path/to/code_document.pdf --hybrid-code --output-dir output/

# 5. Batch-process a folder and create a .zip archive per document
python main.py --input path/to/folder_of_docs/ --output-dir output/ --zip
```

### 4.2. Distributed 3-Worker Mode Examples

*(Requires `docker compose up -d` and `python run_workers.py` running)*

```bash
# 1. Submit a local PDF directly with high priority
python main.py --input path/to/document.pdf --output-dir output/ --distributed --priority high

# 2. Trigger via MinIO Pull-by-ID contract
python main.py --file-id inbound/finance_report_2026.pdf --distributed --output-dir output/

# 3. Distributed run with Dual Export Mode, visual bounding box overlays, and ZIP export
python main.py --input path/to/document.pdf --distributed --no-figure-text --save-visualizations --zip

# 4. Submit a batch directory to the background bulk queue
python main.py --input path/to/folder_of_docs/ --distributed --priority bulk

# 5. Check job status by Request ID
python main.py --job-status req_1730000000_abcdef
```

### 4.3. Output Directory Structure

```text
output/<document_stem>/
├── 01_original_pages/            # Rendered original pages (default scale 1.5x ≈ 110 DPI)
│   ├── page_0001.png
│   └── page_0002.png
├── 02_annotated_boxes/           # Bounding box overlays (when --save-visualizations is enabled)
│   ├── page_0001.png             # (Green: Text OCR | Blue: PP-DocLayout-S blocks | Red-orange: Figures)
│   └── page_0002.png
├── 03_extracted_figures/         # Cropped figures, diagrams, and charts
│   ├── page_0001_fig_01_image.png
│   └── page_0001_fig_02_chart.png
├── 04_extracted_text/            # Extracted UTF-8 plain text
│   ├── page_0001.txt
│   ├── page_0002.txt
│   └── <document_stem>_full_text.txt
├── summary_telemetry.json        # Detailed per-stage latency, box/word/char counts, hardware profile & figure text
└── <document_stem>_complete.zip  # One-click ZIP bundle (when --zip is enabled)
```

---

## 5. Interactive Web Demo (`app_demo.py`)

The repository includes a Streamlit web interface featuring a **4-Tier Multi-File Architecture** supporting simultaneous mixed uploads (PDFs and images):

```bash
streamlit run app_demo.py
```

Open `http://localhost:8501` in your browser:

1. **Execution Mode Selector (Sidebar):**
   - **Standalone Local Engine:** Runs directly in process without Redis or MinIO.
   - **Distributed 3-Workers (Redis Streams + MinIO V3.2):** Verifies cluster health (`redis`, `minio`, worker heartbeats), selects queue priority (`auto` / `high` / `normal` / `bulk`), and streams live progress.
2. **Multi-File Uploader:** Drag and drop multiple PDFs and standalone images in a single batch.
3. **4-Tier Result Explorer:**
   - **Tier 1 (Batch Overview):** Aggregate document count, total pages, wall-clock duration, average throughput (PPM), and a batch-wide `.zip` download button.
   - **Tier 2 (Document Switcher):** Interactive document selector (`st.selectbox`) with status badges and per-file runtime stats.
   - **Tier 3 (Per-Document Telemetry & Export):** Stage latency breakdown, text box & figure counts, Vietnamese character ratio, output tree preview, and single-document `.zip` export.
   - **Tier 4 (Per-Page Side-by-Side Viewer):** Left panel displays reading-order annotated images (from 2-level Layout-Guided XY-Cut) or raw page toggle; right panel provides clean reading text, figure text, and JSON metadata tabs.

---

## 6. Accuracy & Empirical Benchmarks (V3.2 Production)

Evaluated using normalized Levenshtein distance across an internal benchmark corpus of **1,722 pages spanning 18 textbooks and documents** (`1,162` Dev pages across 10 books + `560` Blind Holdout pages across 8 unseen books):

| Evaluation Metric | Baseline (V3.1) | V3.2 Production | Improvement |
| :--- | :---: | :---: | :---: |
| **Overall Weighted Word Accuracy (1,722p)** | 85.89% | **87.24%** | **+1.35 pp** |
| **Overall Median Word Accuracy (1,722p)** | 90.03% | **91.38%** | **+1.35 pp** |
| **Overall Weighted Char Accuracy (1,722p)** | 90.78% | **91.81%** | **+1.03 pp** |
| **Blind Holdout Word Accuracy (560p / 8 unseen books)** | 86.65% | **87.92%** | **+1.27 pp** (91.65% generalization, 18/18 books improved) |
| **Standalone vs. 3-Worker Decoupling Parity** | — | **0.0000 pp delta** | Identical accuracy across all 1,722 pages |

---

## 7. Programmatic API, Project Structure & Configuration

### 7.1. Job Status HTTP Endpoint & Python SDK

- **HTTP Endpoints (`distributed/mock_backend.py`):** `GET /jobs/{id}` and `GET /api/v1/jobs/{id}` return `status`, `postprocess_status`, `total_pages`, `completed_pages`, `failed_pages`, `artifacts_ready`, `urls`, and `summary` (plus `POST /api/v1/ocr-webhook` and `GET /health`).
- **Python Client (`distributed/client.py`):**
  ```python
  from distributed.client import DistributedOcrClient

  client = DistributedOcrClient()
  status = await client.get_job_status("req_1730000000_abcdef")
  ```

### 7.2. Repository Structure

```text
.
├── ocr_pipeline/               # Core OCR & Layout Analysis Engine (Shared by Standalone & Worker 2)
│   ├── config.py               # Dynamic Hardware Auto-Profiling & OcrConfig dataclass
│   ├── detector.py             # PaddleOCR PP-OCRv6 DBNet + PP-LCNet page orientation voting
│   ├── recognizer.py           # VietOCR VGG-Seq2Seq & HybridRecognizer (Latin CTC + VietOCR)
│   ├── layout_detector.py      # PP-DocLayout-S ONNX Runtime (figure extraction & 16 text layout classes)
│   ├── geometry.py             # Perspective transforms, bounding box rendering & 2D coordinate mapping
│   ├── filters.py              # Long-line aspect-ratio protection & 2-level Layout-Guided XY-Cut
│   ├── postprocessor.py        # 6 deterministic Vietnamese punctuation rules + Code/URL Syntax Guard
│   ├── exporter.py             # Standardized 5-part folder & ZIP exporter
│   └── pipeline.py             # High-level VietnameseOcrPipeline orchestrator
├── distributed/                # Distributed 3-Worker Architecture (Redis Streams + MinIO Zero-Disk)
│   ├── config.py               # DistributedSettings (Redis, MinIO, Zero-Disk, Fair Queuing, Watchdog, Webhook)
│   ├── redis_coordinator.py    # Redis Streams manager (high/normal/bulk), Job Watchdog & backpressure
│   ├── lua_scripts.py          # Atomic Lua scripts (idempotent SADD page counting & TTL management)
│   ├── minio_storage.py        # DualClientMinioManager (adaptive in-memory/spooled streaming & SigV4 URLs)
│   ├── disk_staging.py         # Disk staging manager & fallback aggregator
│   ├── webhook_dispatcher.py   # Resilient HTTPX webhook sender with HMAC-SHA256 & exponential backoff
│   ├── mock_backend.py         # Reference webhook receiver & GET /jobs/{id} server
│   ├── cluster_manager.py      # Multi-worker lifecycle supervisor
│   ├── client.py               # DistributedOcrClient (submit, Pull-by-ID, poll status, in-memory fetch)
│   ├── profiling_overhead.py   # Distributed profiling & overhead benchmarking helpers
│   ├── worker_splitter.py      # Worker 1: Document ingestion, adaptive PDF rendering & Fair Queuing fan-out
│   ├── worker_ocr.py           # Worker 2: Inference worker, SADD accounting & postprocess trigger
│   └── worker_postprocess.py   # Worker 3: Page aggregation, ZIP bundling, MinIO upload & adaptive slim webhook
├── models/
│   └── pp-doclayout-s.onnx     # Bundled PP-DocLayout-S ONNX model (4.7 MB)
├── docker-compose.yml          # Redis 7 (AOF+RDB) & MinIO + ILM auto-expiry container stack
├── run_workers.py              # CLI supervisor for the 3-worker cluster (run / status / clean)
├── main.py                     # Unified CLI entrypoint (Standalone & Distributed)
├── app_demo.py                 # 4-Tier Multi-File Streamlit Web UI
├── requirements.txt            # Python dependencies
└── .env.example                # Environment variable template
```

### 7.3. Environment Variables (`.env`)

Copy `.env.example` to `.env` to override any default setting:

| Environment Variable | Default | Description |
| :--- | :--- | :--- |
| **`OCR_CPU_THREADS`** | `auto` | Global CPU thread override (or alias for VietOCR PyTorch threads) |
| **`OCR_DET_THREADS`** | `4` (on 4C/8T) | CPU threads for PP-OCRv6 DBNet text detection |
| **`OCR_ORI_THREADS`** | `4` (on 4C/8T) | CPU threads for PP-LCNet orientation classifier |
| **`OCR_LAYOUT_THREADS`** | `4` (on 4C/8T) | CPU threads for PP-DocLayout-S ONNX Runtime |
| **`OCR_TORCH_THREADS`** | `4` (on 4C/8T) | CPU threads for VietOCR PyTorch recognition |
| **`OCR_RENDER_SCALE`** | `1.5` | PDF render scale (`1.5` ≈ 110 DPI; `2.0` ≈ 147 DPI) |
| **`OCR_INCLUDE_FIGURE_TEXT`** | `true` | Dual Export Mode (`true`: merge figure text; `false`: isolate for RAG/LLM) |
| **`OCR_ENABLE_HYBRID_ROUTING`** | `false` | Route `algorithm`/code layout blocks to Latin CTC recognizer |
| **`OCR_ENABLE_FIGURES`** | `true` | Enable/disable figure & chart extraction (`true` / `false`) |
| **`OCR_LAYOUT_THRESHOLD`** | `0.40` | Minimum confidence score for layout detection (`0.0`–`1.0`) |
| **`OCR_OUTPUT_DIR`** | `output` | Default output root directory |
| **`REDIS_BIND_ADDR`** | `127.0.0.1` | Host bind address for Docker Redis service |
| **`REDIS_HOST`** | `localhost` | Redis server hostname |
| **`REDIS_PORT`** | `6379` | Redis server port |
| **`REDIS_DB`** | `0` | Redis database index |
| **`REDIS_PASSWORD`** | *(empty)* | Optional Redis password |
| **`REDIS_URL`** | `redis://localhost:6379/0` | Full Redis connection URI |
| **`REDIS_MAX_CONNECTIONS`** | `50` | Maximum Redis connection pool size |
| **`SPLITTER_PIPELINE_BATCH_SIZE`** | `5` | Redis pipeline batch size when Worker 1 fans out page tasks |
| **`MINIO_BIND_ADDR`** | `127.0.0.1` | Host bind address for Docker MinIO service |
| **`MINIO_API_PORT`** | `9000` | MinIO S3 API port |
| **`MINIO_CONSOLE_PORT`** | `9001` | MinIO Web Console port |
| **`MINIO_ROOT_USER`** | `minioadmin` | MinIO root admin username (Docker init) |
| **`MINIO_ROOT_PASSWORD`** | `minioadmin` | MinIO root admin password (Docker init) |
| **`MINIO_INTERNAL_ENDPOINT`** | `localhost:9000` | Internal MinIO S3 endpoint for worker traffic |
| **`MINIO_PUBLIC_ENDPOINT`** | `localhost:9000` | Public MinIO endpoint used to sign Presigned URLs |
| **`MINIO_ACCESS_KEY`** | `minioadmin` | MinIO S3 access key for Python clients/workers |
| **`MINIO_SECRET_KEY`** | `minioadmin` | MinIO S3 secret key for Python clients/workers |
| **`MINIO_INTERNAL_SECURE`** | `false` | Use HTTPS for internal MinIO endpoint |
| **`MINIO_PUBLIC_SECURE`** | `false` | Use HTTPS for public MinIO endpoint |
| **`MINIO_REGION`** | `us-east-1` | S3 region name for MinIO presigned signatures |
| **`MINIO_INBOUND_BUCKET`** | `ocr-inbound` | Bucket storing inbound source documents |
| **`MINIO_ARTIFACTS_BUCKET`** | `ocr-artifacts` | Bucket storing processed OCR artifacts |
| **`MINIO_INBOUND_PREFIX`** | `inbound` | Object key prefix for inbound uploads |
| **`MINIO_ARTIFACTS_EXPIRE_DAYS`** | `1` | ILM auto-expiration window (days) for `ocr-artifacts` |
| **`MINIO_UPLOAD_WORKERS`** | `16` | Thread pool size for parallel MinIO uploads |
| **`OCR_STORAGE_MODE`** | `minio` | Distributed storage mode: `minio` (Zero-Disk default) or `local`/`disk` |
| **`OCR_ZERO_DISK_MODE`** | `true` | Enforce in-memory processing with zero intermediate files in `/tmp` |
| **`OCR_MAX_INPUT_FILE_MB`** | `0` | Hard input size cap in MB (`0` = adaptive unlimited via `BytesIO`/`SpooledTemporaryFile`) |
| **`OCR_RAM_STREAM_BUDGET_RATIO`** | `0.15` | Max fraction of available RAM (`15%`) allocated to in-memory stream buffers |
| **`OCR_SPOOLED_PDF_THRESHOLD_MB`** | `50` | Threshold (MB) before switching from pure `BytesIO` to `SpooledTemporaryFile` |
| **`OCR_SAVE_VISUALIZATIONS`** | `false` | Disable bounding-box overlays by default to save RAM & MinIO bandwidth |
| **`OCR_ORPHAN_SWEEP_INTERVAL_MINUTES`** | `15` | Sweep interval (minutes) for orphan disk staging cleanup |
| **`OCR_ORPHAN_TTL_MINUTES`** | `30` | Maximum age (minutes) before orphan staging files are reaped |
| **`OCR_STAGING_DIR`** | `/tmp/ocr_staging` | Staging path used only in `local`/`disk` fallback mode |
| **`SHORT_DOCUMENT_PAGE_THRESHOLD`** | `5` | Max pages to automatically route documents into `stream:tasks:ocr:high` |
| **`OCR_BACKPRESSURE_QUEUE_DEPTH`** | `5000` | Queue depth threshold for Worker 1 → Worker 2 backpressure throttling |
| **`JOB_COMPLETED_TTL_SECONDS`** | `86400` | Redis job state retention TTL after completion (24 hours) |
| **`JOB_TIMEOUT_SECONDS`** | `600.0` | Base Watchdog fallback timeout in seconds (`0` disables hard cap) |
| **`JOB_STALL_TIMEOUT_SECONDS`** | `300.0` | Idle stall timeout (triggers only if zero pages complete within window; `0` disables) |
| **`JOB_PER_PAGE_TIMEOUT_SECONDS`** | `30.0` | Dynamic per-page budget added for queued jobs waiting in backlog |
| **`WEBHOOK_TIMEOUT_SECONDS`** | `30.0` | HTTP request timeout for webhook delivery |
| **`WEBHOOK_MAX_RETRIES`** | `5` | Maximum retry attempts on network errors, timeouts, or HTTP 5xx |
| **`WEBHOOK_BACKOFF_FACTOR`** | `1.0` | Exponential backoff multiplier between webhook retries |
| **`WEBHOOK_MAX_CONNECTIONS`** | `50` | Maximum HTTP connection pool size for webhook dispatcher |
| **`WEBHOOK_MAX_KEEPALIVE_CONNECTIONS`** | `10` | Maximum keep-alive connections retained in pool |
| **`WEBHOOK_MAX_PAYLOAD_KB`** | `512` | Max webhook JSON size (KB); exceeding triggers `payload_mode: "slim"` (`pages: []`, `pages_in_telemetry_url: True`) to prevent `HTTP 413` |

---

## 8. License

Distributed under the **Apache License 2.0**. See [LICENSE](LICENSE) for full details.
