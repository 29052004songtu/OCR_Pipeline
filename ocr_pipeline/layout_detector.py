"""
Module: ocr_pipeline/layout_detector.py
Mô tả: Bộ nhận diện bố cục tài liệu PP-DocLayout-S và trích xuất hình ảnh độc lập bằng Standalone ONNX Runtime.
Tuân thủ nghiêm ngặt Báo cáo Phản biện Đối lập:
- Ghim 4 luồng CPU (intra_op=4, inter_op=1).
- Chuẩn hóa scale_factor [scale_y, scale_x].
- Loại bỏ hoàn toàn figure_title (chỉ cắt image, chart, header_image).
- Lọc bỏ ảnh ảo chiếm toàn trang (>=93% dọc hoặc >=82% ngang).
- Gộp hộp lớn (large mode, IoM >= 0.5) tránh cắt vụn sơ đồ.
- Cắt mảng .copy() chống rò rỉ RAM (Retained Memory Leak).
- Lưu đĩa an toàn Unicode qua cv2.imencode.
"""

import os
from pathlib import Path
from typing import List, Dict, Any, Optional, Union
import cv2
import numpy as np
import onnxruntime as ort

from .geometry import sort_reading_order

DOCLAYOUT_LABELS = [
    "paragraph_title", "image", "text", "number", "abstract",
    "content", "figure_title", "formula", "table", "table_title",
    "reference", "doc_title", "footnote", "header", "algorithm",
    "footer", "seal", "chart_title", "chart", "formula_number",
    "header_image", "footer_image", "aside_text"
]

class LayoutDetector:
    def __init__(
        self,
        model_path: Optional[str] = None,
        num_threads: Optional[int] = None,
        config: Optional[Any] = None
    ):
        self.config = config
        cfg_model_path = getattr(config, "doclayout_model_path", "models/pp-doclayout-s.onnx") if config else "models/pp-doclayout-s.onnx"
        final_model_path = model_path or cfg_model_path

        if not os.path.exists(final_model_path):
            alt_path = Path(__file__).resolve().parent.parent / final_model_path
            if alt_path.exists():
                final_model_path = str(alt_path)
            else:
                raise FileNotFoundError(f"Không tìm thấy tệp mô hình ONNX tại: {final_model_path}")

        cfg_threads = getattr(config, "layout_threads", getattr(config, "doclayout_threads", 4)) if config else 4
        final_threads = num_threads if num_threads is not None else cfg_threads

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = final_threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.enable_cpu_mem_arena = True
        sess_opts.enable_mem_pattern = True
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(final_model_path, sess_options=sess_opts, providers=["CPUExecutionProvider"])
        self.labels = DOCLAYOUT_LABELS

        # Hằng số tiền xử lý ImageNet
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)

        # Cấu hình ngưỡng điểm và chế độ xử lý từ config
        self.score_threshold = getattr(config, "layout_score_threshold", 0.40) if config else 0.40
        self.merge_bboxes_mode = getattr(config, "layout_merge_bboxes_mode", "large") if config else "large"
        self.filter_large_image = getattr(config, "layout_filter_large_image", True) if config else True

        # Danh mục nhãn hình ảnh thực sự (TUYỆT ĐỐI LOẠI TRỪ figure_title)
        self.graphic_classes = {"image", "chart", "header_image"}
        # Danh mục nhãn khối cấu trúc văn bản (Điều 1.4: doc_title, paragraph_title, text, abstract, algorithm, table...)
        self.text_layout_classes = {
            "doc_title", "paragraph_title", "text", "abstract", "algorithm",
            "table", "footnote", "aside_text", "content", "reference",
            "formula", "table_title", "figure_title", "chart_title", "header", "footer"
        }
        self.class_thresholds = {
            "image": 0.35,
            "chart": 0.40,
            "header_image": 0.40,
            "footer_image": 0.40,
            "table": 0.40,
            "algorithm": 0.25,
            "doc_title": 0.34,
            "paragraph_title": 0.34,
            "text": 0.34,
            "aside_text": 0.34,
            "footnote": 0.34,
            "abstract": 0.34,
        }

    def detect(self, img_bgr: np.ndarray) -> List[Dict[str, Any]]:
        """Phát hiện bố cục toàn trang bằng PP-DocLayout-S ONNX."""
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return []

        # Tối ưu hóa bộ nhớ đệm suy luận an toàn: Kiểm tra cả id(img_bgr) VÀ chữ ký nội dung điểm ảnh
        # để chống va chạm địa chỉ bộ nhớ khi Python cấp phát lại vùng nhớ cho trang tiếp theo.
        img_sig = (id(img_bgr), img_bgr.shape, hash(img_bgr[::16, ::16].tobytes()))
        if (
            getattr(self, "_cached_img_id", None) == id(img_bgr)
            and getattr(self, "_cached_img_sig", None) == img_sig
        ):
            return self._cached_boxes

        h_orig, w_orig = img_bgr.shape[:2]

        # 1. Preprocessing: Resize cố định 480x480 INTER_CUBIC, BGR -> RGB, Chuẩn hóa ImageNet
        small_bgr = cv2.resize(img_bgr, (480, 480), interpolation=cv2.INTER_CUBIC)
        small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        norm_img = (small_rgb - self.mean) / self.std
        input_tensor = np.transpose(norm_img, (2, 0, 1))[np.newaxis, :, :, :].astype(np.float32)

        # scale_factor quy ước bắt buộc: [scale_y, scale_x]
        scale_factor = np.array([[480.0 / float(h_orig), 480.0 / float(w_orig)]], dtype=np.float32)

        # 2. Suy luận ONNX Runtime
        outputs = self.session.run(None, {"image": input_tensor, "scale_factor": scale_factor})
        boxes_out = outputs[0]     # Shape [N, 6]: [class_id, score, xmin, ymin, xmax, ymax]
        boxes_num = outputs[1][0]  # Số lượng box hợp lệ

        valid_boxes = []
        for i in range(boxes_num):
            row = boxes_out[i]
            cid = int(round(row[0]))
            score = float(row[1])
            xmin, ymin, xmax, ymax = [float(c) for c in row[2:6]]

            label = self.labels[cid] if 0 <= cid < len(self.labels) else f"cls_{cid}"
            valid_boxes.append({
                "label": label,
                "score": score,
                "coordinate": [xmin, ymin, xmax, ymax]
            })

        self._cached_img_id = id(img_bgr)
        self._cached_img_sig = img_sig
        self._cached_boxes = valid_boxes
        return valid_boxes

    def extract_layout_blocks(
        self,
        img_bgr: np.ndarray,
        score_threshold: Optional[float] = None,
        precomputed_boxes: Optional[List[Dict[str, Any]]] = None
    ) -> List[Dict[str, Any]]:
        """
        Trích xuất các khối cấu trúc văn bản (doc_title, paragraph_title, text, algorithm, table, footnote...)
        phục vụ sắp xếp thứ tự đọc 2 tầng (Layout-Guided XY-Cut) theo Điều 1.4.
        """
        if precomputed_boxes is not None:
            boxes = precomputed_boxes
        else:
            if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
                return []
            boxes = self.detect(img_bgr)

        h_orig, w_orig = img_bgr.shape[:2] if (img_bgr is not None and hasattr(img_bgr, "shape")) else (1253, 893)
        min_blk_w = max(4.0, w_orig * 0.012)
        min_blk_h = max(4.0, h_orig * 0.006)

        effective_thresh = score_threshold if score_threshold is not None else getattr(self.config, "layout_score_threshold", self.score_threshold)
        layout_blocks = []
        for b in boxes:
            lbl = b["label"].lower()
            if lbl not in self.text_layout_classes:
                continue

            if score_threshold is not None:
                min_score = score_threshold
            elif effective_thresh != 0.40:
                min_score = effective_thresh
            else:
                min_score = self.class_thresholds.get(lbl, 0.34)

            if b["score"] >= min_score:
                coord = b["coordinate"]
                xmin, ymin, xmax, ymax = [float(c) for c in coord[:4]]
                if (xmax - xmin) >= min_blk_w and (ymax - ymin) >= min_blk_h:
                    layout_blocks.append({
                        "label": lbl,
                        "score": float(b["score"]),
                        "coordinate": [xmin, ymin, xmax, ymax],
                        "box": [xmin, ymin, xmax, ymax]
                    })
        return layout_blocks

    def extract_layout(
        self,
        img_bgr: np.ndarray,
        page_id: str = "page_0001",
        output_dir: Optional[Union[str, Path]] = None,
        score_threshold: Optional[float] = None,
        merge_bboxes_mode: Optional[str] = None,
        filter_large_image: Optional[bool] = None
    ) -> Dict[str, Any]:
        """
        Thực thi phát hiện bố cục toàn diện trong 1 lần chạy ONNX duy nhất:
        - Bóc tách hình ảnh/biểu đồ (figures)
        - Trích xuất khối cấu trúc văn bản (layout_blocks)
        - Trả về dict: {"figures": ..., "layout_blocks": ..., "all_boxes": ...}
        """
        if img_bgr is None or not isinstance(img_bgr, np.ndarray) or img_bgr.size == 0:
            return {"figures": [], "layout_blocks": [], "all_boxes": []}

        boxes = self.detect(img_bgr)
        figures = self._process_figures_from_boxes(
            img_bgr,
            boxes,
            page_id=page_id,
            output_dir=output_dir,
            score_threshold=score_threshold,
            merge_bboxes_mode=merge_bboxes_mode,
            filter_large_image=filter_large_image
        )
        layout_blocks = self.extract_layout_blocks(
            img_bgr,
            score_threshold=score_threshold,
            precomputed_boxes=boxes
        )
        return {
            "figures": figures,
            "layout_blocks": layout_blocks,
            "all_boxes": boxes
        }

    def _process_figures_from_boxes(
        self,
        img_bgr: np.ndarray,
        boxes: List[Dict[str, Any]],
        page_id: str = "page_0001",
        output_dir: Optional[Union[str, Path]] = None,
        score_threshold: Optional[float] = None,
        merge_bboxes_mode: Optional[str] = None,
        filter_large_image: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        h_orig, w_orig = img_bgr.shape[:2]
        img_area = float(w_orig * h_orig)

        effective_thresh = score_threshold if score_threshold is not None else getattr(self.config, "layout_score_threshold", self.score_threshold)
        merge_mode = merge_bboxes_mode if merge_bboxes_mode is not None else getattr(self.config, "layout_merge_bboxes_mode", self.merge_bboxes_mode)
        should_filter_large = filter_large_image if filter_large_image is not None else getattr(self.config, "layout_filter_large_image", self.filter_large_image)

        # 1. Lọc các hộp hình ảnh đồ họa thực sự (LOẠI BỎ figure_title)
        candidate_boxes = []
        for b in boxes:
            lbl = b["label"].lower()
            if lbl not in self.graphic_classes:
                continue

            if score_threshold is not None:
                min_score = score_threshold
            elif effective_thresh != 0.40:
                min_score = effective_thresh
            else:
                min_score = self.class_thresholds.get(lbl, 0.40)

            if b["score"] >= min_score:
                box = b["coordinate"]
                bx1, by1 = max(0.0, box[0]), max(0.0, box[1])
                bx2, by2 = min(float(w_orig), box[2]), min(float(h_orig), box[3])
                box_area = (bx2 - bx1) * (by2 - by1)

                if should_filter_large:
                    area_thresh = 0.82 if w_orig > h_orig else 0.93
                    if box_area > area_thresh * img_area:
                        continue
                candidate_boxes.append(b)

        # 2. Hậu xử lý gộp hộp lồng nhau
        if merge_mode in ("large", "union", "expand"):
            merged_figures = []
            sorted_candidates = sorted(
                candidate_boxes,
                key=lambda b: (b["coordinate"][2] - b["coordinate"][0]) * (b["coordinate"][3] - b["coordinate"][1]),
                reverse=True
            )

            while sorted_candidates:
                curr = sorted_candidates.pop(0)
                c_box = list(curr["coordinate"])
                c_area = max(0.0, c_box[2] - c_box[0]) * max(0.0, c_box[3] - c_box[1])
                rem = []

                for oth in sorted_candidates:
                    o_box = oth["coordinate"]
                    o_area = max(0.0, o_box[2] - o_box[0]) * max(0.0, o_box[3] - o_box[1])

                    x1, y1 = max(c_box[0], o_box[0]), max(c_box[1], o_box[1])
                    x2, y2 = min(c_box[2], o_box[2]), min(c_box[3], o_box[3])
                    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)

                    min_area = min(c_area, o_area)
                    iom = inter_area / min_area if min_area > 0 else 0.0

                    if iom >= 0.5:
                        if merge_mode in ("union", "expand"):
                            c_box[0] = min(c_box[0], o_box[0])
                            c_box[1] = min(c_box[1], o_box[1])
                            c_box[2] = max(c_box[2], o_box[2])
                            c_box[3] = max(c_box[3], o_box[3])
                            c_area = max(0.0, c_box[2] - c_box[0]) * max(0.0, c_box[3] - c_box[1])
                    else:
                        rem.append(oth)
                curr["coordinate"] = c_box
                merged_figures.append(curr)
                sorted_candidates = rem
        else:
            merged_figures = candidate_boxes

        ordered_figures = sort_reading_order(merged_figures)

        page_folder = None
        if output_dir is not None:
            output_dir_p = Path(output_dir)
            if output_dir_p.name == page_id:
                page_folder = output_dir_p
            else:
                page_folder = output_dir_p / page_id
            page_folder.mkdir(parents=True, exist_ok=True)

        saved_figures = []
        for idx, fig in enumerate(ordered_figures, start=1):
            box = fig.get("coordinate") or fig.get("box")
            xmin = max(0, min(int(round(box[0])), w_orig))
            ymin = max(0, min(int(round(box[1])), h_orig))
            xmax = max(0, min(int(round(box[2])), w_orig))
            ymax = max(0, min(int(round(box[3])), h_orig))

            if (xmax - xmin) >= 15 and (ymax - ymin) >= 15:
                crop_bgr = img_bgr[ymin:ymax, xmin:xmax].copy()
                figure_id = f"{page_id}_figure_{idx:02d}"
                file_name = f"{figure_id}_{fig['label']}.png"
                file_path_str = ""

                if page_folder is not None:
                    file_path = page_folder / file_name
                    ext = file_path.suffix or ".png"
                    success, buf = cv2.imencode(ext, crop_bgr)
                    if success:
                        with open(str(file_path), "wb") as f:
                            f.write(buf.tobytes())
                        file_path_str = str(file_path)

                saved_figures.append({
                    "figure_id": figure_id,
                    "file_name": file_name,
                    "file_path": file_path_str,
                    "reading_order_idx": idx,
                    "box": [xmin, ymin, xmax, ymax],
                    "score": float(fig["score"]),
                    "label": fig["label"],
                    "image": crop_bgr
                })
        return saved_figures

    def extract_figures(
        self,
        img_bgr: np.ndarray,
        page_id: str = "page_0001",
        output_dir: Optional[Union[str, Path]] = None,
        score_threshold: Optional[float] = None,
        merge_bboxes_mode: Optional[str] = None,
        filter_large_image: Optional[bool] = None
    ) -> List[Dict[str, Any]]:
        """
        Trích xuất và lưu các hình ảnh minh họa từ trang sách.
        - Loại bỏ hoàn toàn figure_title (không cắt dải chữ chú thích).
        - Gộp các hộp sơ đồ con vào hộp bao lớn (IoM >= 0.5) khi merge_bboxes_mode="large".
        - Cắt độc lập .copy() tránh giữ tham chiếu mảng mẹ 26MB.
        - Lưu đĩa an toàn Unicode bằng cv2.imencode.
        """
        res = self.extract_layout(
            img_bgr,
            page_id=page_id,
            output_dir=output_dir,
            score_threshold=score_threshold,
            merge_bboxes_mode=merge_bboxes_mode,
            filter_large_image=filter_large_image
        )
        return res["figures"]

