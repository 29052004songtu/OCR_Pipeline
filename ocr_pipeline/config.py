import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, Optional, Dict, Any, List
import psutil

# Nạp cấu hình từ .env nếu thư viện python-dotenv có sẵn
try:
    from dotenv import load_dotenv
    env_file = Path(__file__).resolve().parent.parent / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file)
    else:
        load_dotenv()
except Exception:
    pass


def detect_hardware_profile() -> Dict[str, int]:
    """
    Tự động phát hiện cấu hình phần cứng CPU và tính toán số luồng tối ưu (Dynamic Hardware Auto-Profiling).
    - Đọc các biến môi trường ghi đè từ .env hoặc os.environ nếu người dùng muốn chỉnh tay.
    - Nếu phát hiện máy có 4 nhân vật lý / 8 luồng logic (như Intel Core i5-10310U):
        Tự động áp dụng Điểm Ngọt thực nghiệm đã nghiên cứu:
        det_threads = 4, ori_threads = 4, layout_threads = 4, torch_threads = 4.
    - Nếu chạy trên máy khác (2 nhân, 6 nhân, 8 nhân, 16 nhân...):
        Tự động tính toán số luồng an toàn theo số nhân vật lý & luồng logic thực tế:
        torch_threads = min(max(1, physical_cores), 8)
        det_threads = min(max(1, logical_cores - 2), 8) if logical_cores > 2 else min(max(1, logical_cores), 8)
        ori_threads = min(max(1, physical_cores), 4)
        layout_threads = min(max(1, physical_cores), 4)
    """
    logical_cores = psutil.cpu_count(logical=True) or 4
    p_cores = psutil.cpu_count(logical=False)
    physical_cores = p_cores if p_cores is not None else max(1, logical_cores // 2)
    physical_cores = min(max(1, physical_cores), logical_cores)

    if physical_cores == 4 and logical_cores == 8:
        # Điểm ngọt tối ưu thực nghiệm thực tế cho máy 4C/8T (det_threads=4 nhanh hơn +41ms so với 6 và tránh thermal throttling)
        det_threads = 4
        ori_threads = 4
        layout_threads = 4
        torch_threads = 4
    else:
        # Công thức thích ứng an toàn chống quá nhiệt và tràn luồng trên máy khác
        torch_threads = min(max(1, physical_cores), 8)
        det_threads = min(max(1, logical_cores - 2), 8) if logical_cores > 2 else min(max(1, logical_cores), 8)
        ori_threads = min(max(1, physical_cores), 4)
        layout_threads = min(max(1, physical_cores), 4)

    def _read_env_int(var_names: List[str], fallback: int) -> int:
        for name in var_names:
            val = os.getenv(name)
            if val is not None and val.strip().isdigit():
                return int(val.strip())
        return fallback

    det_threads = _read_env_int(["OCR_DET_THREADS", "DET_THREADS"], det_threads)
    ori_threads = _read_env_int(["OCR_ORI_THREADS", "ORI_THREADS"], ori_threads)
    layout_threads = _read_env_int(["OCR_LAYOUT_THREADS", "LAYOUT_THREADS", "DOCLAYOUT_THREADS"], layout_threads)
    torch_threads = _read_env_int(["OCR_TORCH_THREADS", "TORCH_THREADS", "OCR_CPU_THREADS", "CPU_THREADS"], torch_threads)

    return {
        "physical_cores": physical_cores,
        "logical_cores": logical_cores,
        "det_threads": det_threads,
        "ori_threads": ori_threads,
        "layout_threads": layout_threads,
        "torch_threads": torch_threads,
    }


def _read_env_float(var_names: List[str], fallback: float) -> float:
    for name in var_names:
        val = os.getenv(name)
        if val is not None:
            try:
                return float(val.strip())
            except ValueError:
                pass
    return fallback


def _read_env_bool(var_names: List[str], fallback: bool) -> bool:
    for name in var_names:
        val = os.getenv(name)
        if val is not None:
            v_lower = val.strip().lower()
            if v_lower in ("true", "1", "yes", "on"):
                return True
            elif v_lower in ("false", "0", "no", "off"):
                return False
    return fallback


@dataclass
class OcrConfig:
    """
    Cấu hình Sweet Spot tối ưu cho Pipeline PaddleOCR (Stage 1) + VietOCR (Stage 2) trên CPU.
    Hỗ trợ Dynamic Hardware Auto-Profiling tự động thích ứng với cấu hình CPU của từng máy.
    Tất cả tham số đều được thiết lập dựa trên thực nghiệm đạt hiệu năng cao nhất và bảo toàn 100% độ chính xác.
    """
    # 1. Cấu hình phần cứng CPU thích ứng động
    device: str = "cpu"
    engine: str = "onnxruntime"
    enable_mkldnn: bool = True

    # Cấu hình số luồng phân bổ động cho từng bộ phận
    det_threads: int = field(default_factory=lambda: detect_hardware_profile()["det_threads"])
    ori_threads: int = field(default_factory=lambda: detect_hardware_profile()["ori_threads"])
    layout_threads: int = field(default_factory=lambda: detect_hardware_profile()["layout_threads"])
    torch_threads: int = field(default_factory=lambda: detect_hardware_profile()["torch_threads"])

    # Các alias tương thích ngược
    cpu_threads: Optional[int] = None      # Đồng bộ hai chiều với torch_threads
    doclayout_threads: Optional[int] = None  # Đồng bộ hai chiều với layout_threads

    # 2. Stage 1: PaddleOCR Detection & Orientation
    text_detection_model_name: str = "PP-OCRv6_small_det"
    use_doc_orientation_classify: bool = False  # Tắt để tránh false-positive lật ngược trang thẳng
    use_textline_orientation: bool = True
    use_doc_unwarping: bool = False
    text_det_limit_side_len: int = 1280  # Khóa cứng 1280 (H1.4) chống tụt CER ở các trang code nhỏ
    text_det_limit_type: str = "max"
    text_det_thresh: float = 0.35
    text_det_box_thresh: float = 0.60

    # 3. Geometry & Heuristic Box Filters (Domain-Agnostic)
    box_padding: int = 3
    min_h: int = 12
    min_w: int = 18
    min_area: int = 200
    max_aspect_ratio: float = 40.0
    max_inv_aspect_ratio: float = 10.0  # Lọc vệt gấp gáy sách dọc hoặc đường kẻ dọc mảnh (h / w > 10.0)
    min_contrast_std: float = 5.0  # Lọc vùng nền đồng nhất (hạ từ 10.0 xuống 5.0 theo Stage 1 Gate để bảo vệ chữ in mờ/nền màu)
    filter_page_borders: bool = True  # Lọc các dòng footer (số trang) / header rác
    footer_zone_pct: float = 0.93  # Boxes với ymin > 93% chiều cao trang
    header_zone_pct: float = 0.03  # Boxes với ymax < 3% chiều cao trang

    # 4. Stage 2: VietOCR Recognition
    vietocr_model_name: str = "vgg_seq2seq"
    beamsearch: bool = False  # Dùng greedy search để tối đa tốc độ trên CPU
    max_seq_length: int = 128  # Khóa cứng 128 theo H2.6 (Audit Report) bảo toàn các câu dài
    enable_hybrid_routing: bool = field(default_factory=lambda: _read_env_bool(["OCR_ENABLE_HYBRID_ROUTING", "ENABLE_HYBRID_ROUTING"], False))  # Định tuyến khối algorithm sang Latin CTC Recognizer (Giai đoạn 3)

    # 5. Post-processing
    max_repeat: int = 3  # Dập tắt các chuỗi lặp n-gram >= 3 lần (bảo vệ từ láy 2 từ: dần dần, ngày ngày)
    ngram_sizes: Tuple[int, ...] = (1, 2, 3)
    enable_binary_filter: bool = field(default_factory=lambda: _read_env_bool(["OCR_ENABLE_BINARY_FILTER", "ENABLE_BINARY_FILTER"], False))
    enable_question_to_dash: bool = field(default_factory=lambda: _read_env_bool(["OCR_ENABLE_QUESTION_TO_DASH", "ENABLE_QUESTION_TO_DASH"], False))

    # 5b. Dual Export Mode (Mục 1.3: Chữ trong hình ảnh / UI Screenshots)
    include_figure_text: bool = field(default_factory=lambda: _read_env_bool(["OCR_INCLUDE_FIGURE_TEXT", "INCLUDE_FIGURE_TEXT"], True))

    # 6. PDF Rendering (Chuẩn hóa 1.5x theo Gate Benchmark Mục 1.2, đồng bộ 100% với worker_splitter.py)
    render_scale: float = field(default_factory=lambda: _read_env_float(["OCR_RENDER_SCALE", "RENDER_SCALE"], 1.5))

    # 7. Inversion Detection & Page-Level Orientation Voting (Mục 1.5: Độc lập Ngôn ngữ - Điều 1.4)
    inversion_voting_threshold: float = field(default_factory=lambda: _read_env_float(["OCR_INVERSION_VOTING_THRESHOLD", "INVERSION_VOTING_THRESHOLD"], 0.50))  # Ngưỡng tỷ lệ hộp 180° từ PP-LCNet để kết luận trang bị lật ngược
    inversion_detect_threshold: float = 0.50  # Tương thích ngược (alias cho inversion_voting_threshold)
    inversion_auto_correct: bool = field(default_factory=lambda: _read_env_bool(["OCR_INVERSION_AUTO_CORRECT", "INVERSION_AUTO_CORRECT"], True))  # Tự động xoay 180 độ ở cấp trang và re-run khi PP-LCNet xác nhận lật ngược
    enable_page_orientation_consensus: bool = field(default_factory=lambda: _read_env_bool(["OCR_PAGE_ORIENTATION_CONSENSUS", "PAGE_ORIENTATION_CONSENSUS"], True))  # Sử dụng đồng thuận hướng mức trang chống lật nhầm dòng đơn lẻ

    # 7b. Chặn Ảo giác Lặp Suy Biến Giải Mã (Autoregressive Decoder Anti-Hallucination - Mục 1.5)
    enable_anti_hallucination: bool = field(default_factory=lambda: _read_env_bool(["OCR_ENABLE_ANTI_HALLUCINATION", "ENABLE_ANTI_HALLUCINATION"], True))  # Bật phát hiện và dập tắt suy biến giải mã độc lập miền
    hallucination_density_alpha: float = field(default_factory=lambda: _read_env_float(["OCR_HALLUCINATION_DENSITY_ALPHA", "HALLUCINATION_DENSITY_ALPHA"], 3.6))  # Ngưỡng mật độ ký tự theo tỷ lệ khung hình (N_chars > alpha * AR)
    hallucination_min_prob: float = 0.40  # Ngưỡng độ tự tin trung bình decoder kích hoạt kiểm tra suy biến
    hallucination_noise_prob: float = 0.35  # Ngưỡng độ tự tin cực thấp kết hợp dị thường hình học để loại bỏ hộp icon đồ họa

    # 8. Bóc tách Bố cục & Hình ảnh (DocLayout Nhánh B)
    doclayout_model_path: str = "models/pp-doclayout-s.onnx"
    save_figures: bool = field(default_factory=lambda: _read_env_bool(["OCR_ENABLE_FIGURES", "ENABLE_FIGURES"], True))
    enable_figure_extraction: Optional[bool] = None  # Bật/tắt phân hệ bóc tách bố cục và hình ảnh (alias cho save_figures)
    figures_dir: str = field(default_factory=lambda: f"{os.getenv('OCR_OUTPUT_DIR', 'output')}/figures")
    save_cropped_images_dir: Optional[str] = None  # Thư mục lưu ảnh cắt ra (alias cho figures_dir)
    layout_score_threshold: float = field(default_factory=lambda: _read_env_float(["OCR_LAYOUT_THRESHOLD", "LAYOUT_THRESHOLD"], 0.40))
    layout_merge_bboxes_mode: str = "large"  # Chế độ gộp hộp: 'large' (IoM >= 0.5), 'union', 'none'
    layout_filter_large_image: bool = True  # Lọc ảnh ảo chiếm toàn trang (>=93% dọc hoặc >=82% ngang)
    enable_layout_guided_sorting: bool = field(default_factory=lambda: _read_env_bool(["OCR_ENABLE_LAYOUT_GUIDED_SORTING", "ENABLE_LAYOUT_GUIDED_SORTING"], True))  # Sắp xếp thứ tự đọc 2 tầng theo khối layout (Mục 1.4)

    def __post_init__(self):
        # Đồng bộ hai chiều giữa figures_dir và save_cropped_images_dir khi khởi tạo
        if self.save_cropped_images_dir is None:
            self.save_cropped_images_dir = self.figures_dir
        else:
            self.figures_dir = self.save_cropped_images_dir

        # Ghi nhận cờ bypass khi enable_figure_extraction được truyền False tường minh
        self._figure_extraction_explicitly_disabled: bool = (self.enable_figure_extraction is False)

        # Đồng bộ hai chiều giữa save_figures và enable_figure_extraction khi khởi tạo
        if self.enable_figure_extraction is None:
            self.enable_figure_extraction = self.save_figures
        else:
            self.save_figures = self.enable_figure_extraction

        # Đồng bộ hai chiều giữa cpu_threads và torch_threads
        if self.cpu_threads is None:
            self.cpu_threads = self.torch_threads
        else:
            self.torch_threads = self.cpu_threads

        # Đồng bộ hai chiều giữa doclayout_threads và layout_threads
        if self.doclayout_threads is None:
            self.doclayout_threads = self.layout_threads
        else:
            self.layout_threads = self.doclayout_threads

        self._initialized = True

    def __setattr__(self, name, value):
        super().__setattr__(name, value)
        if getattr(self, "_initialized", False):
            if name == "save_cropped_images_dir":
                super().__setattr__("figures_dir", value)
            elif name == "figures_dir":
                super().__setattr__("save_cropped_images_dir", value)
            elif name == "enable_figure_extraction":
                super().__setattr__("save_figures", value)
            elif name == "save_figures":
                super().__setattr__("enable_figure_extraction", value)
            elif name == "cpu_threads":
                super().__setattr__("torch_threads", value)
            elif name == "torch_threads":
                super().__setattr__("cpu_threads", value)
            elif name == "doclayout_threads":
                super().__setattr__("layout_threads", value)
            elif name == "layout_threads":
                super().__setattr__("doclayout_threads", value)


# Alias tương thích kép theo đặc tả kiến trúc
PipelineConfig = OcrConfig
