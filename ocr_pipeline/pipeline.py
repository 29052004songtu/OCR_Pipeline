"""
Module: ocr_pipeline/pipeline.py
Mô tả: Orchestrator điều phối luồng kép song song (Dual-Branch Pipeline):
- Nhánh A: Nhận dạng chữ viết tiếng Việt toàn trang (PaddleX DBNet 1280 + VietOCR Seq2Seq).
- Nhánh B: Nhận diện bố cục tài liệu và trích xuất hình ảnh (PP-DocLayout-S ONNX).
- Khâu 0: Trích xuất ảnh Zero-Copy pypdfium2 (bitmap.to_numpy() -> BGR).
Tuân thủ nghiêm ngặt Hiến pháp OCR:
- Invariant 1: Giữ nguyên 100% chữ tiếng Việt kể cả chữ in trên sơ đồ/hình ảnh (filter_text_in_figures = False).
- Invariant 2: Giữ nguyên kiến trúc mô hình PaddleOCR và VietOCR hiện tại.
"""

import os
import time
from pathlib import Path
from typing import Dict, Any, Callable, Optional, Union, Tuple, List
import cv2
import numpy as np
from PIL import Image
import pypdfium2

from .config import OcrConfig
from .detector import PaddleDetector, TextDetector
from .recognizer import VietOcrRecognizer, TextRecognizer
from .layout_detector import LayoutDetector
from .geometry import crop_and_fix_orientation, draw_annotated_boxes, associate_ocr_boxes_with_images
from .filters import filter_heuristic_boxes, sort_polygons_reading_order, sort_polygons_reading_order_with_labels
from .postprocessor import clean_repeated_prediction, viet_char_ratio, clean_autoregressive_degeneration


def parse_page_selection(
    pages_spec: Optional[Union[str, int, List[int], Tuple[int, int]]],
    total_pages: int
) -> List[int]:
    """
    Phân tích chuỗi hoặc cấu trúc chỉ định trang (1-indexed) thành danh sách các số trang hợp lệ.
    Hỗ trợ:
      - "1-5": trang từ 1 đến 5
      - "1, 3, 5": các trang 1, 3, 5
      - "2": trang 2
      - (1, 5) hoặc [1, 2, 3]: danh sách số trang
      - None hoặc "": toàn bộ các trang (1..total_pages)
    Tự động chuẩn hóa và giới hạn trong phạm vi [1, total_pages].
    """
    if pages_spec is None:
        return list(range(1, total_pages + 1))

    if isinstance(pages_spec, int):
        if 1 <= pages_spec <= total_pages:
            return [pages_spec]
        return list(range(1, total_pages + 1))

    if isinstance(pages_spec, (tuple, list)):
        selected = set()
        for p in pages_spec:
            if isinstance(p, int) and 1 <= p <= total_pages:
                selected.add(p)
        return sorted(list(selected)) if selected else list(range(1, total_pages + 1))

    if isinstance(pages_spec, str):
        spec = pages_spec.strip()
        if not spec or spec.lower() in ("all", "toàn bộ", "*"):
            return list(range(1, total_pages + 1))

        selected = set()
        parts = [p.strip() for p in spec.split(",") if p.strip()]
        for part in parts:
            if "-" in part:
                tokens = part.split("-", 1)
                try:
                    s_str, e_str = tokens[0].strip(), tokens[1].strip()
                    s = int(s_str) if s_str else 1
                    e = int(e_str) if e_str else total_pages
                    start_p = max(1, min(s, e))
                    end_p = min(total_pages, max(s, e))
                    for p in range(start_p, end_p + 1):
                        selected.add(p)
                except ValueError:
                    pass
            else:
                try:
                    p = int(part)
                    if 1 <= p <= total_pages:
                        selected.add(p)
                except ValueError:
                    pass
        return sorted(list(selected)) if selected else list(range(1, total_pages + 1))

    return list(range(1, total_pages + 1))


class ProcessResult(dict):
    """
    Cấu trúc dữ liệu kết quả xử lý trang hỗ trợ tương thích kép:
    - Cho phép unpack theo cú pháp cũ: page_text, meta = pipeline.process_image(..., return_metadata=True)
    - Cho phép truy cập trực tiếp như Dict: res['text'], res['figures'], res['performance'], v.v.
    """
    def __iter__(self):
        yield self["text"]
        yield self


class VietnameseOcrPipeline:
    """
    Bộ điều phối Orchestrator trung tâm luồng kép:
    Kết hợp Nhánh A (PaddleOCR PP-OCRv6 Det + VietOCR Rec) và Nhánh B (PP-DocLayout-S ONNX).
    """
    def __init__(
        self,
        config: Optional[OcrConfig] = None,
        doclayout_model_path: Optional[str] = None,
        cpu_threads: Optional[int] = None
    ):
        if config is None:
            config = OcrConfig(cpu_threads=cpu_threads) if cpu_threads is not None else OcrConfig()
        elif cpu_threads is not None:
            config.cpu_threads = cpu_threads
        self.config = config

        # 1. Nhánh B: Standalone ONNX PP-DocLayout-S (Ghim 4 luồng CPU)
        model_path = doclayout_model_path or self.config.doclayout_model_path
        self.layout_detector = LayoutDetector(
            model_path=model_path,
            num_threads=self.config.doclayout_threads,
            config=self.config
        )

        # 2. Nhánh A: PaddleX Det + VietOCR Rec (hoặc Hybrid Recognizer)
        self.detector = PaddleDetector(self.config)
        if getattr(self.config, "enable_hybrid_routing", False):
            from .recognizer import HybridRecognizer
            self.recognizer = HybridRecognizer(config=self.config)
        else:
            self.recognizer = VietOcrRecognizer(self.config)

    def extract_figures(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        page_id: str = "page_0001",
        output_dir: Optional[Union[str, Path]] = None,
        score_threshold: Optional[float] = None,
        merge_bboxes_mode: Optional[str] = None,
        filter_large_image: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        """
        Bóc tách và trích xuất các hình ảnh/biểu đồ minh họa từ ảnh trang bằng PP-DocLayout-S ONNX.
        """
        if isinstance(image_input, str):
            img_bgr = cv2.imread(image_input)
            if img_bgr is None:
                raise ValueError(f"Không thể đọc ảnh từ đường dẫn: {image_input}")
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input
        else:
            raise TypeError(f"Kiểu dữ liệu ảnh không hỗ trợ: {type(image_input)}")

        return self.layout_detector.extract_figures(
            img_bgr,
            page_id=page_id,
            output_dir=output_dir,
            score_threshold=score_threshold if score_threshold is not None else self.config.layout_score_threshold,
            merge_bboxes_mode=merge_bboxes_mode or self.config.layout_merge_bboxes_mode,
            filter_large_image=filter_large_image if filter_large_image is not None else self.config.layout_filter_large_image
        )

    def extract_layout(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        page_id: str = "page_0001",
        output_dir: Optional[Union[str, Path]] = None,
        score_threshold: Optional[float] = None,
        merge_bboxes_mode: Optional[str] = None,
        filter_large_image: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        Bóc tách toàn diện bố cục trang (cả hình ảnh và khối văn bản cấu trúc) bằng PP-DocLayout-S.
        """
        if isinstance(image_input, str):
            img_bgr = cv2.imread(image_input)
            if img_bgr is None:
                raise ValueError(f"Không thể đọc ảnh từ đường dẫn: {image_input}")
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input
        else:
            raise TypeError(f"Kiểu dữ liệu ảnh không hỗ trợ: {type(image_input)}")

        eff_score_thresh = (
            score_threshold
            if score_threshold is not None
            else (self.config.layout_score_threshold if self.config.layout_score_threshold != 0.40 else None)
        )
        return self.layout_detector.extract_layout(
            img_bgr,
            page_id=page_id,
            output_dir=output_dir,
            score_threshold=eff_score_thresh,
            merge_bboxes_mode=merge_bboxes_mode or self.config.layout_merge_bboxes_mode,
            filter_large_image=filter_large_image if filter_large_image is not None else self.config.layout_filter_large_image
        )

    def extract_layout_blocks(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        score_threshold: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """
        Trích xuất danh sách các khối cấu trúc văn bản (doc_title, text, algorithm, table...) từ trang.
        """
        if isinstance(image_input, str):
            img_bgr = cv2.imread(image_input)
            if img_bgr is None:
                raise ValueError(f"Không thể đọc ảnh từ đường dẫn: {image_input}")
        elif isinstance(image_input, Image.Image):
            img_bgr = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            img_bgr = image_input
        else:
            raise TypeError(f"Kiểu dữ liệu ảnh không hỗ trợ: {type(image_input)}")

        eff_score_thresh = (
            score_threshold
            if score_threshold is not None
            else (self.config.layout_score_threshold if self.config.layout_score_threshold != 0.40 else None)
        )
        return self.layout_detector.extract_layout_blocks(
            img_bgr,
            score_threshold=eff_score_thresh
        )

    def draw_annotated_page(
        self,
        img_bgr: np.ndarray,
        text_blocks: Optional[List[Dict[str, Any]]] = None,
        polygons: Optional[List] = None,
        figures: Optional[List[Dict[str, Any]]] = None,
        as_rgb: bool = True
    ) -> np.ndarray:
        """
        Vẽ trực quan đồng thời cả Khung Văn bản OCR và Khung Hình ảnh/Biểu đồ DocLayout.
        """
        if polygons is None and text_blocks is not None:
            polygons = [b["box"] for b in text_blocks]
        return draw_annotated_boxes(img_bgr, polygons=polygons, figures=figures, as_rgb=as_rgb)

    def _recognize_single_image(
        self,
        model_input: np.ndarray,
        layout_blocks: Optional[List[Dict[str, Any]]] = None
    ) -> Tuple[str, np.ndarray, List, List[Dict[str, Any]], Dict[str, float]]:
        """
        Thực hiện quy trình nhận dạng văn bản Stage 1 + Stage 2.
        Bảo toàn Invariant 1: Không lọc bỏ chữ in trên hình minh họa.
        Trả về: (full_text, processed_img, sorted_polys, text_blocks, perf_dict)
        """
        t0 = time.perf_counter()

        # 1. Stage 1: Detection & Orientation (limit_side_len=1280)
        t_det_start = time.perf_counter()
        processed_img, dt_polys, angles = self.detector.detect(model_input)
        t_det = (time.perf_counter() - t_det_start) * 1000.0

        if len(dt_polys) == 0:
            return "", processed_img, [], [], {"t_det_ms": round(t_det, 2), "t_rec_ms": 0.0}

        # 2. Bộ lọc Heuristic Khử Nhiễu (Nền trơn & mép trang)
        filtered_polys, filtered_angles = filter_heuristic_boxes(
            dt_polys, angles, processed_img,
            min_h=self.config.min_h,
            min_w=self.config.min_w,
            min_area=self.config.min_area,
            max_aspect_ratio=self.config.max_aspect_ratio,
            max_inv_aspect_ratio=getattr(self.config, "max_inv_aspect_ratio", 10.0),
            min_contrast_std=self.config.min_contrast_std,
            filter_page_borders=self.config.filter_page_borders,
            footer_zone_pct=self.config.footer_zone_pct,
            header_zone_pct=self.config.header_zone_pct
        )
        if len(filtered_polys) == 0:
            return "", processed_img, [], [], {"t_det_ms": round(t_det, 2), "t_rec_ms": 0.0}

        # 3. Thuật toán Layout-Guided XY-Cut sắp xếp thứ tự đọc tự nhiên 2 tầng (Điều 1.4)
        use_hybrid = getattr(self.config, "enable_hybrid_routing", False) and hasattr(self.recognizer, "recognize_page_lines")
        if use_hybrid:
            sorted_polys, sorted_angles, sorted_labels = sort_polygons_reading_order_with_labels(
                filtered_polys, filtered_angles, layout_blocks=layout_blocks
            )
        else:
            sorted_polys, sorted_angles = sort_polygons_reading_order(
                filtered_polys, filtered_angles, layout_blocks=layout_blocks
            )
            sorted_labels = ["text"] * len(sorted_polys)

        # 4. Cắt dải ảnh dòng chữ phối cảnh chính xác cao (INTER_CUBIC + pad=3px)
        cropped_lines = []
        valid_labels = []
        for idx_l, (poly, angle) in enumerate(zip(sorted_polys, sorted_angles)):
            line_pil = crop_and_fix_orientation(
                processed_img, poly, angle_deg=angle, pad=self.config.box_padding
            )
            if line_pil is not None:
                cropped_lines.append(line_pil)
                if idx_l < len(sorted_labels):
                    valid_labels.append(sorted_labels[idx_l])
                else:
                    valid_labels.append("text")

        if not cropped_lines:
            return "", processed_img, [], [], {"t_det_ms": round(t_det, 2), "t_rec_ms": 0.0}

        # 5. Stage 2: Nhận diện chữ tiếng Việt (Width Bucketing + Fast Translate + Confidence Tracking)
        t_rec_start = time.perf_counter()
        if use_hybrid:
            batch_preds, batch_probs = self.recognizer.recognize_page_lines(
                cropped_lines, labels=valid_labels, return_probs=True
            )
        else:
            batch_preds, batch_probs = self.recognizer.recognize_batch(cropped_lines, return_probs=True)
        t_rec = (time.perf_counter() - t_rec_start) * 1000.0

        # 6. Hậu xử lý & Dập tắt chuỗi lặp n-gram & Ảo giác suy biến giải mã (Mục 1.5)
        enable_anti_hal = getattr(self.config, "enable_anti_hallucination", True)
        alpha = getattr(self.config, "hallucination_density_alpha", 3.6)
        min_p = getattr(self.config, "hallucination_min_prob", 0.40)
        noise_p = getattr(self.config, "hallucination_noise_prob", 0.35)

        cleaned_blocks = []
        for poly, raw_txt, prob_val in zip(sorted_polys, batch_preds, batch_probs):
            clean_txt = clean_repeated_prediction(
                raw_txt,
                max_repeat=self.config.max_repeat,
                ngram_sizes=self.config.ngram_sizes,
                enable_binary_filter=getattr(self.config, "enable_binary_filter", False),
                enable_question_to_dash=getattr(self.config, "enable_question_to_dash", False),
            )
            if enable_anti_hal and clean_txt:
                clean_txt = clean_autoregressive_degeneration(
                    clean_txt,
                    box=poly,
                    mean_prob=prob_val,
                    alpha=alpha,
                    min_prob=min_p,
                    noise_prob_thresh=noise_p,
                )
            if clean_txt:
                cleaned_blocks.append({
                    "box": poly.tolist() if isinstance(poly, np.ndarray) else poly,
                    "text": clean_txt,
                    "confidence": round(prob_val, 4)
                })

        # 6b. Inversion Reading Order Correction (Zero-Overhead)
        inv_ratio = sum(1 for a in sorted_angles if a in (1, 180)) / max(len(sorted_angles), 1)
        if inv_ratio >= 0.50:
            cleaned_blocks.reverse()

        full_text = "\n".join(b["text"] for b in cleaned_blocks)
        perf_dict = {
            "t_det_ms": round(t_det, 2),
            "t_rec_ms": round(t_rec, 2)
        }
        return full_text, processed_img, sorted_polys, cleaned_blocks, perf_dict

    def process_image(
        self,
        image_input: Union[str, np.ndarray, Image.Image],
        return_metadata: bool = False,
        output_figure_dir: Optional[Union[str, Path]] = None,
        page_id: str = "page_0001",
        save_figures: Optional[bool] = None,
        export_structure: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        include_figure_text: Optional[bool] = None,
    ) -> Union[str, ProcessResult]:
        """
        Xử lý OCR và bóc tách hình ảnh cho 1 trang duy nhất.
        - Trả về str nếu return_metadata=False và export_structure=False.
        - Trả về ProcessResult (hỗ trợ unpack tuple và truy cập dict) nếu return_metadata=True hoặc export_structure=True.
        - Tự động xuất cấu trúc 5 phần chuẩn hóa khi export_structure=True.
        """
        t0_total = time.perf_counter()

        if isinstance(image_input, str):
            model_input = cv2.imread(image_input)
            if model_input is None:
                raise ValueError(f"Không thể đọc ảnh từ đường dẫn: {image_input}")
        elif isinstance(image_input, Image.Image):
            model_input = cv2.cvtColor(np.array(image_input), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            model_input = image_input
        else:
            raise TypeError(f"Kiểu dữ liệu ảnh không hỗ trợ: {type(image_input)}")

        h_orig, w_orig = model_input.shape[:2]

        if (page_id == "page_0001" or not page_id) and isinstance(image_input, (str, Path)):
            page_id = Path(image_input).stem

        # -------------------------------------------------------------
        # NHÁNH B: BÓC TÁCH BỐ CỤC & HÌNH ẢNH MINH HỌA (PP-DocLayout-S)
        # -------------------------------------------------------------
        inc_fig = self.config.include_figure_text if include_figure_text is None else include_figure_text
        user_save_fig = self.config.save_figures if save_figures is None else save_figures
        # Chỉ lưu file ảnh cắt ra đĩa trực tiếp từ process_image nếu không dùng export_structure
        should_save_to_disk = user_save_fig and not export_structure
        # Bóc tách bố cục (DocLayout) chạy khi: cần lưu ảnh, xuất cấu trúc, HOẶC cần lọc chữ trong ảnh (Dual Export Mode)
        # HOẶC khi bật sắp xếp thứ tự đọc 2 tầng theo khối bố cục (enable_layout_guided_sorting - Điều 1.4)
        enable_layout_sort = getattr(self.config, "enable_layout_guided_sorting", True)
        is_bypass = (
            getattr(self.config, "_figure_extraction_explicitly_disabled", False)
            and inc_fig
            and not export_structure
        )

        target_fig_dir = output_figure_dir
        if target_fig_dir is None and should_save_to_disk:
            base_dir = self.config.save_cropped_images_dir or self.config.figures_dir
            target_fig_dir = Path(base_dir) / page_id
        elif target_fig_dir is not None and not isinstance(target_fig_dir, Path):
            target_fig_dir = Path(target_fig_dir)

        if is_bypass:
            saved_figures = []
            layout_blocks = None
            t_layout_ms = 0.0
        else:
            t_layout_start = time.perf_counter()
            should_extract_figs = user_save_fig or (save_figures is False) or (not inc_fig) or export_structure
            if should_extract_figs:
                saved_figures = self.layout_detector.extract_figures(
                    model_input,
                    page_id=page_id,
                    output_dir=target_fig_dir if should_save_to_disk else None,
                    score_threshold=self.config.layout_score_threshold,
                    merge_bboxes_mode=self.config.layout_merge_bboxes_mode,
                    filter_large_image=self.config.layout_filter_large_image
                )
            else:
                saved_figures = []

            if enable_layout_sort and hasattr(self.layout_detector, "extract_layout_blocks"):
                lb_thresh = (
                    self.config.layout_score_threshold
                    if self.config.layout_score_threshold != 0.40
                    else None
                )
                lb = self.layout_detector.extract_layout_blocks(
                    model_input,
                    score_threshold=lb_thresh
                )
                layout_blocks = lb if isinstance(lb, list) else None
            else:
                layout_blocks = None
            t_layout_ms = (time.perf_counter() - t_layout_start) * 1000.0

        # -------------------------------------------------------------
        # NHÁNH A: NHẬN DIỆN CHỮ TOÀN TRANG (PaddleOCR + VietOCR Tối Ưu)
        # -------------------------------------------------------------
        try:
            primary_text, processed_img, sorted_polys, cleaned_blocks, perf = self._recognize_single_image(
                model_input, layout_blocks=layout_blocks
            )
        except TypeError:
            primary_text, processed_img, sorted_polys, cleaned_blocks, perf = self._recognize_single_image(model_input)

        # -------------------------------------------------------------
        # Ánh xạ hai chiều giữa chữ OCR và hình ảnh cắt (Bidirectional Association)
        # -------------------------------------------------------------
        ocr_records = []
        if cleaned_blocks:
            polys = [b["box"] for b in cleaned_blocks]
            texts = [b["text"] for b in cleaned_blocks]
            saved_figures, ocr_records = associate_ocr_boxes_with_images(
                saved_figures, polys, texts
            )

        # Chế độ Xuất kép (Dual Export Mode - Mục 1.3):
        # Nếu include_figure_text=False: Loại bỏ các khối chữ nằm trong hình ảnh ra khỏi văn bản chính của trang,
        # nhưng vẫn bảo toàn 100% chữ trong saved_figures[i]["associated_text_lines"] và ocr_records.
        inc_fig = self.config.include_figure_text if include_figure_text is None else include_figure_text
        if not inc_fig and ocr_records:
            page_blocks = [
                b for b, r in zip(cleaned_blocks, ocr_records) if not r.get("is_in_figure", False)
            ]
            primary_text = "\n".join(b["text"] for b in page_blocks)
        else:
            page_blocks = cleaned_blocks

        # Vẽ trực quan annotated image có cả text boxes và figure boxes
        annotated_rgb = draw_annotated_boxes(
            model_input,
            polygons=[b["box"] for b in cleaned_blocks],
            figures=saved_figures,
            as_rgb=True
        )

        metadata = {
            "page_id": page_id,
            "original_image": model_input,
            "image_path": str(image_input) if isinstance(image_input, (str, Path)) else None,
            "width": w_orig,
            "height": h_orig,
            "text": primary_text,
            "text_blocks": page_blocks,
            "all_text_blocks": cleaned_blocks,
            "include_figure_text": inc_fig,
            "sorted_polys": [p.tolist() if isinstance(p, np.ndarray) else p for p in sorted_polys],
            "figures": saved_figures,
            "layout_blocks": layout_blocks or [],
            "ocr_records": ocr_records,
            "annotated_image": annotated_rgb,
            "inversion_suspected": False,
            "inversion_corrected": False,
            "inversion_ratio": 0.0,
            "viet_char_ratio": 1.0,
            "boxes_count": len(sorted_polys),
            "performance": {
                "t_layout_ms": round(t_layout_ms, 2),
                "t_det_ms": perf.get("t_det_ms", 0.0),
                "t_rec_ms": perf.get("t_rec_ms", 0.0),
                "t_total_ms": 0.0
            }
        }

        # 7. Kiểm tra Lật ngược Trang: Ưu tiên Tuyệt đối Tín hiệu Thị giác PP-LCNet (Page-Level Orientation Voting)
        # Độc lập ngôn ngữ tuyệt đối theo Điều 1.4 Hiến pháp: Khi detector khả dụng, CHỈ xoay trang khi PP-LCNet
        # phân loại đa số dòng bị lật ngược (inv_ratio >= vote_thresh), hoàn toàn không phụ thuộc viet_char_ratio.
        # Fallback tỷ lệ ký tự chỉ kích hoạt trong các mock unit test cô lập khi detector không tồn tại.
        det_obj = getattr(self, "detector", None)
        raw_inv_ratio = getattr(det_obj, "last_inversion_ratio", None) if det_obj is not None else None
        inv_ratio = float(raw_inv_ratio) if isinstance(raw_inv_ratio, (int, float)) else None

        ratio = viet_char_ratio(primary_text)
        metadata["viet_char_ratio"] = ratio
        metadata["inversion_ratio"] = inv_ratio if inv_ratio is not None else 0.0

        vote_thresh = getattr(self.config, "inversion_voting_threshold", getattr(self.config, "inversion_detect_threshold", 0.50))
        char_thresh = getattr(self.config, "inversion_detect_threshold", 0.70)

        # Quyết định nghi ngờ lật trang (Page Inversion Decision)
        if inv_ratio is not None:
            is_inverted = (vote_thresh > 0 and inv_ratio >= vote_thresh)
        else:
            is_inverted = (char_thresh > 0 and ratio < char_thresh)

        if is_inverted:
            metadata["inversion_suspected"] = True
            if self.config.inversion_auto_correct:
                rotated_input = cv2.rotate(model_input, cv2.ROTATE_180)
                rot_layout_blocks = None
                if layout_blocks:
                    rot_layout_blocks = []
                    for lb in layout_blocks:
                        lb_copy = dict(lb)
                        c = lb.get("coordinate") or lb.get("box") or [0.0, 0.0, 0.0, 0.0]
                        rc = [
                            float(w_orig - 1 - c[2]),
                            float(h_orig - 1 - c[3]),
                            float(w_orig - 1 - c[0]),
                            float(h_orig - 1 - c[1]),
                        ]
                        lb_copy["coordinate"] = rc
                        lb_copy["box"] = rc
                        rot_layout_blocks.append(lb_copy)
                try:
                    rot_text, rot_proc, rot_polys, rot_blocks, rot_perf = self._recognize_single_image(
                        rotated_input, layout_blocks=rot_layout_blocks
                    )
                except TypeError:
                    rot_text, rot_proc, rot_polys, rot_blocks, rot_perf = self._recognize_single_image(rotated_input)

                rot_det_obj = getattr(self, "detector", None)
                raw_rot_inv = getattr(rot_det_obj, "last_inversion_ratio", None) if rot_det_obj is not None else None
                rot_inv_ratio = float(raw_rot_inv) if isinstance(raw_rot_inv, (int, float)) else None
                rot_ratio = viet_char_ratio(rot_text)

                # Điều kiện chấp thuận ảnh xoay 180°: Kiểm chứng qua mô hình thị giác PP-LCNet trên ảnh đã xoay
                if inv_ratio is not None and rot_inv_ratio is not None:
                    should_accept = rot_inv_ratio < inv_ratio
                else:
                    should_accept = rot_ratio > ratio

                if should_accept:
                    metadata["inversion_corrected"] = True
                    metadata["inversion_ratio"] = rot_inv_ratio if rot_inv_ratio is not None else 0.0
                    metadata["viet_char_ratio"] = rot_ratio
                    metadata["boxes_count"] = len(rot_polys)
                    metadata["text_blocks"] = rot_blocks
                    metadata["sorted_polys"] = [p.tolist() if isinstance(p, np.ndarray) else p for p in rot_polys]
                    metadata["text"] = rot_text
                    if rot_layout_blocks is not None:
                        metadata["layout_blocks"] = rot_layout_blocks

                    # Xoay 180 độ tọa độ và ảnh bounding boxes của figures tương ứng với trang đã lật
                    rot_figures = []
                    for fig in saved_figures:
                        f_copy = dict(fig)
                        box = fig.get("box", [0, 0, 0, 0])
                        rot_box = [w_orig - 1 - box[2], h_orig - 1 - box[3], w_orig - 1 - box[0], h_orig - 1 - box[1]]
                        f_copy["box"] = rot_box
                        if "image" in f_copy and isinstance(f_copy["image"], np.ndarray):
                            f_copy["image"] = cv2.rotate(f_copy["image"], cv2.ROTATE_180)
                        f_copy["associated_text_lines"] = []
                        rot_figures.append(f_copy)

                    # Tái ánh xạ hai chiều giữa rot_figures và rot_blocks
                    rot_ocr_records = []
                    if rot_blocks:
                        r_polys = [b["box"] for b in rot_blocks]
                        r_texts = [b["text"] for b in rot_blocks]
                        rot_figures, rot_ocr_records = associate_ocr_boxes_with_images(
                            rot_figures, r_polys, r_texts
                        )

                    if not inc_fig and rot_ocr_records:
                        rot_page_blocks = [
                            b for b, r in zip(rot_blocks, rot_ocr_records) if not r.get("is_in_figure", False)
                        ]
                        primary_text = "\n".join(b["text"] for b in rot_page_blocks)
                    else:
                        rot_page_blocks = rot_blocks
                        primary_text = rot_text

                    metadata["figures"] = rot_figures
                    metadata["ocr_records"] = rot_ocr_records
                    metadata["text_blocks"] = rot_page_blocks
                    metadata["all_text_blocks"] = rot_blocks
                    metadata["text"] = primary_text
                    metadata["annotated_image"] = draw_annotated_boxes(
                        rotated_input,
                        polygons=[b["box"] for b in rot_page_blocks],
                        figures=rot_figures,
                        as_rgb=True
                    )
                    metadata["original_image"] = rotated_input
                    metadata["performance"]["t_det_ms"] += rot_perf.get("t_det_ms", 0.0)
                    metadata["performance"]["t_rec_ms"] += rot_perf.get("t_rec_ms", 0.0)

        total_ms = (time.perf_counter() - t0_total) * 1000.0
        metadata["performance"]["t_total_ms"] = round(total_ms, 2)

        if export_structure:
            from .exporter import export_document_results
            target_out = output_dir or "output"
            doc_name = page_id
            page_data = {
                "page_num": 1,
                "page_id": page_id,
                "original_image": metadata.get("original_image"),
                "image_path": metadata.get("image_path"),
                "annotated_image": metadata.get("annotated_image"),
                "figures": metadata.get("figures", []),
                "text": metadata.get("text", ""),
                "text_blocks": metadata.get("text_blocks", []),
                "performance": metadata.get("performance", {}),
                "boxes_count": metadata.get("boxes_count", 0),
                "char_count": len(metadata.get("text", "")),
                "word_count": len(metadata.get("text", "").split()),
                "viet_char_ratio": metadata.get("viet_char_ratio", 1.0)
            }
            exp_path = export_document_results(
                doc_name=doc_name,
                pages_data=[page_data],
                output_dir=target_out,
                telemetry_summary={
                    "total_pages": 1,
                    "total_time": total_ms / 1000.0,
                    "avg_time_per_page": total_ms / 1000.0,
                    "throughput_ppm": (1.0 / max(total_ms / 1000.0, 1e-6)) * 60.0
                }
            )
            metadata["exported_structure_dir"] = str(exp_path)
            return ProcessResult(metadata)

        if return_metadata:
            return ProcessResult(metadata)
        return primary_text

    def process_pdf(
        self,
        pdf_path: str,
        output_txt_path: Optional[str] = None,
        scale: Optional[float] = None,
        progress_callback: Optional[Callable[[int, int, float, int], None]] = None,
        output_figure_dir: Optional[Union[str, Path]] = None,
        save_figures: Optional[bool] = None,
        export_structure: bool = False,
        output_dir: Optional[Union[str, Path]] = None,
        pages: Optional[Union[str, int, List[int], Tuple[int, int]]] = None,
        include_figure_text: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Xử lý toàn bộ file PDF thông qua Zero-Copy pypdfium2:
        - bitmap.to_numpy() trích xuất trực tiếp mảng BGR uint8 từ C buffer.
        - Tự động bóc tách và lưu ảnh minh họa vào thư mục output_figure_dir.
        - Hỗ trợ chọn lọc phạm vi trang (pages="1-5", "1,3,5"...) khi cần test nhanh.
        - Hỗ trợ xuất kết quả chuẩn hóa 5 phần khi export_structure=True.
        - Trả về dict tổng hợp kết quả chi tiết.
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"Không tìm thấy file PDF tại: {pdf_path}")

        render_scale = scale if scale is not None else self.config.render_scale
        should_save_figs = self.config.save_figures if save_figures is None else save_figures

        # Thiết lập thư mục lưu ảnh mặc định: output/figures/<doc_name>/
        if output_figure_dir is None and should_save_figs and not export_structure:
            doc_stem = Path(pdf_path).stem
            base_dir = self.config.save_cropped_images_dir or self.config.figures_dir
            output_figure_dir = Path(base_dir) / doc_stem
        elif output_figure_dir is not None:
            output_figure_dir = Path(output_figure_dir)

        pdf = pypdfium2.PdfDocument(pdf_path)
        total_doc_pages = len(pdf)

        # Lọc danh sách các trang cần xử lý
        selected_pages = parse_page_selection(pages, total_doc_pages)
        total_selected = len(selected_pages)

        start_total_time = time.time()
        all_pages_text = []
        page_results = []

        for seq_idx, page_num in enumerate(selected_pages, start=1):
            page_idx = page_num - 1
            t0 = time.time()

            page = pdf[page_idx]
            # Zero-Copy Rendering: chuyển trực tiếp C buffer sang mảng BGR uint8
            bitmap = page.render(scale=render_scale)
            img_bgr = bitmap.to_numpy()

            page_id = f"page_{page_num:04d}"
            res = self.process_image(
                img_bgr,
                return_metadata=True,
                output_figure_dir=output_figure_dir if not export_structure else None,
                page_id=page_id,
                save_figures=should_save_figs,
                export_structure=export_structure,
                include_figure_text=include_figure_text,
            )
            # Thu hồi bitmap C buffer tức thì
            bitmap.close()

            elapsed = time.time() - t0
            page_text = res["text"]

            page_result = {
                "page_num": page_num,
                "page_id": page_id,
                "elapsed": elapsed,
                "char_count": len(page_text),
                "text": page_text,
                "text_blocks": res["text_blocks"],
                "figures": res["figures"],
                "layout_blocks": res.get("layout_blocks", []),
                "inversion_suspected": res["inversion_suspected"],
                "inversion_corrected": res["inversion_corrected"],
                "inversion_ratio": res.get("inversion_ratio", 0.0),
                "viet_char_ratio": res["viet_char_ratio"],
                "performance": res["performance"],
                "annotated_image": res.get("annotated_image"),
                "original_image": res.get("original_image", img_bgr),
            }
            page_results.append(page_result)

            if progress_callback:
                progress_callback(page_num, total_selected, elapsed, len(page_text))

            page_block = f"=== TRANG {page_num:02d} ===\n{page_text}\n"
            all_pages_text.append(page_block)

        pdf.close()

        total_time = time.time() - start_total_time
        avg_time = total_time / max(total_selected, 1)
        full_text = "\n".join(all_pages_text)

        if output_txt_path:
            out_p = Path(output_txt_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(str(out_p), "w", encoding="utf-8") as f:
                f.write(full_text)

        exported_dir_str = None
        if export_structure:
            from .exporter import export_document_results
            target_out = output_dir or "output"
            doc_stem = Path(pdf_path).stem
            exported_p = export_document_results(
                doc_name=doc_stem,
                pages_data=page_results,
                output_dir=target_out,
                telemetry_summary={
                    "total_pages": total_selected,
                    "total_time": total_time,
                    "avg_time_per_page": avg_time,
                    "throughput_ppm": (total_selected / max(total_time, 1e-6)) * 60.0
                }
            )
            exported_dir_str = str(exported_p)

        return {
            "pdf_path": pdf_path,
            "total_pages": total_selected,
            "total_doc_pages": total_doc_pages,
            "selected_pages": selected_pages,
            "total_time": total_time,
            "avg_time_per_page": avg_time,
            "throughput_ppm": (total_selected / max(total_time, 1e-6)) * 60.0,
            "page_results": page_results,
            "pages_data": page_results,  # Alias
            "full_text": full_text,
            "output_txt_path": output_txt_path,
            "output_figure_dir": str(output_figure_dir) if output_figure_dir else None,
            "exported_structure_dir": exported_dir_str
        }

    def export_results(
        self,
        doc_name: str,
        pages_data: List[Dict[str, Any]],
        output_dir: Union[str, Path] = "output",
        telemetry_summary: Optional[Dict[str, Any]] = None
    ) -> Path:
        """Xuất trọn bộ kết quả theo cấu trúc thư mục 5 phần chuẩn hóa."""
        from .exporter import export_document_results
        return export_document_results(
            doc_name=doc_name,
            pages_data=pages_data,
            output_dir=output_dir,
            telemetry_summary=telemetry_summary
        )


# Alias hỗ trợ tương thích kép
UnifiedDocumentPipeline = VietnameseOcrPipeline
