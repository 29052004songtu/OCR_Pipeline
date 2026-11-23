"""
Fast Local Disk Staging & Atomic File Operations for Distributed OCR V3.
Guarantees crash-safe writes (no partial files), prevents JSON serialization errors
by stripping NumPy arrays, and provides fault-tolerant multi-page aggregation.
"""

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import logging

import cv2
import numpy as np

from .config import DistributedSettings, get_settings

logger = logging.getLogger(__name__)


def save_image_atomic(file_path: Union[str, Path], img: Any, is_rgb: bool = False) -> bool:
    """
    Saves an image atomically to disk via a temporary file + atomic rename.
    Guarantees no partial or corrupted image files during concurrent access or process crash.
    Supports numpy ndarray (BGR, RGB, RGBA, Grayscale) and PIL Image.
    """
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    if hasattr(img, "convert") and not isinstance(img, np.ndarray):
        # PIL Image support
        img = np.array(img)
        is_rgb = True  # PIL Image is in RGB

    if not isinstance(img, np.ndarray) or img.size == 0:
        logger.error("Invalid image input for %s", target)
        return False

    if is_rgb:
        if img.ndim == 3 and img.shape[2] == 3:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        elif img.ndim == 3 and img.shape[2] == 4:
            img_bgr = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
        else:
            img_bgr = img
    else:
        img_bgr = img

    ext = target.suffix or ".png"
    temp_file = target.with_suffix(f".tmp_{os.getpid()}_{time.time_ns()}{ext}")
    try:
        success = cv2.imwrite(str(temp_file), img_bgr)
        if not success:
            logger.error("Failed to write image for %s", target)
            if temp_file.exists():
                try:
                    temp_file.unlink()
                except OSError:
                    pass
            return False
        temp_file.replace(target)
        return True
    except Exception as e:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except OSError:
                pass
        logger.error("Error in save_image_atomic for %s: %s", target, e)
        raise


def save_json_atomic(file_path: Union[str, Path], data: Any) -> None:
    """
    Saves a JSON payload atomically to disk via .tmp file + atomic rename.
    """
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temp_file = target.with_suffix(f".tmp_{os.getpid()}_{time.time_ns()}.json")
    try:
        with open(str(temp_file), "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        temp_file.replace(target)
    except Exception as e:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except OSError:
                pass
        logger.error("Error in save_json_atomic for %s: %s", target, e)
        raise


def save_text_atomic(file_path: Union[str, Path], text: str) -> None:
    """
    Saves UTF-8 text atomically to disk.
    """
    target = Path(file_path)
    target.parent.mkdir(parents=True, exist_ok=True)

    temp_file = target.with_suffix(f".tmp_{os.getpid()}_{time.time_ns()}.txt")
    try:
        with open(str(temp_file), "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        temp_file.replace(target)
    except Exception as e:
        if temp_file.exists():
            try:
                temp_file.unlink()
            except OSError:
                pass
        logger.error("Error in save_text_atomic for %s: %s", target, e)
        raise


class StagingManager:
    """
    Manages local staging filesystem hierarchy and cleanup for requests.
    """

    SUBDIRS = [
        "input",
        "01_original_pages",
        "02_annotated_boxes",
        "03_extracted_figures",
        "04_extracted_text",
        "temp_meta",
    ]

    def __init__(self, base_staging_dir: Optional[Union[str, Path]] = None):
        if base_staging_dir is None:
            base_staging_dir = get_settings().staging_dir
        self.base_dir = Path(base_staging_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    def get_request_dir(self, request_id: str) -> Path:
        return self.base_dir / request_id

    def init_staging_dir(self, request_id: str) -> Path:
        """
        Creates the standardized 5-tier directory structure for a new request.
        """
        req_dir = self.get_request_dir(request_id)
        for subdir in self.SUBDIRS:
            (req_dir / subdir).mkdir(parents=True, exist_ok=True)
        return req_dir

    def cleanup_staging_dir(self, request_id: str) -> bool:
        """
        Deletes the entire staging directory for a completed or failed request.
        """
        req_dir = self.get_request_dir(request_id)
        if req_dir.exists():
            for _ in range(5):
                try:
                    shutil.rmtree(req_dir, ignore_errors=True)
                    if not req_dir.exists():
                        return True
                    time.sleep(0.05)
                except Exception as e:
                    logger.warning("Failed to clean up staging directory %s: %s", req_dir, e)
                    time.sleep(0.05)
            return not req_dir.exists()
        return True

    def sweep_orphaned_dirs(self, max_age_hours: Optional[int] = None) -> int:
        """
        Garbage collection for orphaned staging directories older than max_age_hours.
        Returns number of deleted directories.
        """
        if max_age_hours is None:
            max_age_hours = get_settings().orphan_cleanup_hours

        now = time.time()
        max_age_seconds = max_age_hours * 3600
        removed = 0

        for item in self.base_dir.iterdir():
            if item.is_dir():
                try:
                    mtime = item.stat().st_mtime
                    if (now - mtime) > max_age_seconds:
                        shutil.rmtree(item, ignore_errors=True)
                        removed += 1
                        logger.info("Swept orphaned staging directory: %s", item.name)
                except Exception as e:
                    logger.debug("Could not inspect staging item %s: %s", item, e)

        return removed


class Worker2DiskAdapter:
    """
    Adapter between Worker 2 (AI Inference) and Disk Staging:
    - Writes annotated bounding box images
    - Writes cropped figure/chart images
    - Writes extracted text files
    - Strips all NumPy ndarrays into native Python types before serializing temp_meta JSON
    """

    @staticmethod
    def build_page_meta_dict(
        page_num: int,
        page_stem: str,
        raw_res: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Builds a clean, JSON-serializable dictionary from pipeline raw results.
        Strips NumPy ndarrays and standardizes structure.
        """
        figures_meta: List[Dict[str, Any]] = []
        for f_idx, fig in enumerate(raw_res.get("figures") or [], start=1):
            lbl = str(fig.get("label", "figure")).lower()
            fig_name = f"{page_stem}_fig_{f_idx:02d}_{lbl}.png"

            fig_box = fig.get("box")
            if fig_box is None:
                fig_box = fig.get("coordinate")
            if fig_box is None:
                fig_box = [0, 0, 0, 0]
            if isinstance(fig_box, np.ndarray):
                fig_box = fig_box.tolist()

            assoc_texts = []
            for line in (fig.get("associated_text_lines", []) or []):
                if isinstance(line, dict):
                    assoc_texts.append(str(line.get("text", "")))
                else:
                    assoc_texts.append(str(line))

            figures_meta.append({
                "figure_id": str(fig.get("figure_id", f"{page_stem}_fig_{f_idx:02d}")),
                "file_name": fig_name,
                "label": lbl,
                "score": round(float(fig.get("score", 0.0)), 4),
                "box": [int(round(float(c))) for c in fig_box],
                "ocr_text_inside": assoc_texts,
            })

        text_content = str(raw_res.get("text", "") or "")

        clean_blocks: List[Dict[str, Any]] = []
        for b in (raw_res.get("text_blocks") or []):
            poly = b.get("box")
            if isinstance(poly, np.ndarray):
                poly = poly.tolist()
            elif isinstance(poly, list):
                poly = [[float(coord) for coord in pt] if isinstance(pt, (list, tuple, np.ndarray)) else float(pt) for pt in poly]
            clean_blocks.append({
                "box": poly,
                "text": str(b.get("text", "")),
                "score": round(float(b.get("score", 1.0)), 4) if "score" in b else None,
            })

        clean_layout_blocks: List[Dict[str, Any]] = []
        for lb in (raw_res.get("layout_blocks") or []):
            lb_box = lb.get("box") or lb.get("coordinate") or [0, 0, 0, 0]
            if isinstance(lb_box, np.ndarray):
                lb_box = lb_box.tolist()
            clean_layout_blocks.append({
                "label": str(lb.get("label", "text")),
                "score": round(float(lb.get("score", 0.0)), 4),
                "box": [round(float(c), 1) for c in lb_box[:4]],
            })

        inversion_detected = bool(
            raw_res.get("inversion_detected")
            if "inversion_detected" in raw_res
            else raw_res.get("inversion_suspected", False)
        )
        return {
            "page_num": page_num,
            "page_id": page_stem,
            "char_count": len(text_content),
            "word_count": len(text_content.split()),
            "viet_char_ratio": round(float(raw_res.get("viet_char_ratio", 1.0)), 4),
            "inversion_detected": inversion_detected,
            "inversion_corrected": bool(raw_res.get("inversion_corrected", False)),
            "inversion_ratio": round(float(raw_res.get("inversion_ratio", 0.0)), 4),
            "text": text_content,
            "text_blocks": clean_blocks,
            "layout_blocks": clean_layout_blocks,
            "figures": figures_meta,
            "performance": raw_res.get("performance") or {},
            "status": "COMPLETED",
        }

    @staticmethod
    def persist_page_results(
        staging_dir: Union[str, Path],
        page_num: int,
        raw_res: Dict[str, Any]
    ) -> Dict[str, Any]:
        staging_path = Path(staging_dir)
        page_stem = f"page_{page_num:04d}"

        # 1. Save annotated box image if available (OCR pipeline outputs RGB annotated_image)
        ann_img = raw_res.get("annotated_image")
        if ann_img is not None and (isinstance(ann_img, np.ndarray) or hasattr(ann_img, "convert")):
            ann_path = staging_path / "02_annotated_boxes" / f"{page_stem}.png"
            save_image_atomic(ann_path, ann_img, is_rgb=True)

        # 2. Save cropped figure images and sanitize metadata
        figures_meta: List[Dict[str, Any]] = []
        figures_raw = raw_res.get("figures", []) or []
        for f_idx, fig in enumerate(figures_raw, start=1):
            lbl = str(fig.get("label", "image")).lower()
            fig_name = f"{page_stem}_fig_{f_idx:02d}_{lbl}.png"
            fig_path = staging_path / "03_extracted_figures" / fig_name

            crop_img = fig.get("image")
            if crop_img is not None and isinstance(crop_img, np.ndarray):
                save_image_atomic(fig_path, crop_img, is_rgb=False)

            fig_box = fig.get("box")
            if fig_box is None:
                fig_box = fig.get("coordinate")
            if fig_box is None:
                fig_box = [0, 0, 0, 0]
            if isinstance(fig_box, np.ndarray):
                fig_box = fig_box.tolist()

            assoc_texts = []
            for line in (fig.get("associated_text_lines", []) or []):
                if isinstance(line, dict):
                    assoc_texts.append(str(line.get("text", "")))
                else:
                    assoc_texts.append(str(line))

            figures_meta.append({
                "figure_id": str(fig.get("figure_id", f"{page_stem}_fig_{f_idx:02d}")),
                "file_name": fig_name,
                "label": lbl,
                "score": round(float(fig.get("score", 0.0)), 4),
                "box": [int(round(float(c))) for c in fig_box],
                "ocr_text_inside": assoc_texts,
            })

        # 3. Save raw text file
        text_content = str(raw_res.get("text", "") or "")
        txt_path = staging_path / "04_extracted_text" / f"{page_stem}.txt"
        save_text_atomic(txt_path, text_content)

        # 4. Clean text blocks (convert polygon ndarrays to python lists)
        clean_blocks: List[Dict[str, Any]] = []
        for b in (raw_res.get("text_blocks") or []):
            poly = b.get("box")
            if isinstance(poly, np.ndarray):
                poly = poly.tolist()
            elif isinstance(poly, list):
                poly = [[float(coord) for coord in pt] if isinstance(pt, (list, tuple, np.ndarray)) else float(pt) for pt in poly]
            clean_blocks.append({
                "box": poly,
                "text": str(b.get("text", "")),
                "score": round(float(b.get("score", 1.0)), 4) if "score" in b else None,
            })

        # 4b. Clean layout blocks (strip numpy types)
        clean_layout_blocks: List[Dict[str, Any]] = []
        for lb in (raw_res.get("layout_blocks") or []):
            lb_box = lb.get("box") or lb.get("coordinate") or [0, 0, 0, 0]
            if isinstance(lb_box, np.ndarray):
                lb_box = lb_box.tolist()
            clean_layout_blocks.append({
                "label": str(lb.get("label", "text")),
                "score": round(float(lb.get("score", 0.0)), 4),
                "box": [round(float(c), 1) for c in lb_box[:4]],
            })

        # 5. Build clean JSON-serializable dictionary
        page_meta = Worker2DiskAdapter.build_page_meta_dict(page_num, page_stem, raw_res)

        # 6. Save temp_meta JSON atomically
        meta_path = staging_path / "temp_meta" / f"{page_stem}_result.json"
        save_json_atomic(meta_path, page_meta)
        return page_meta


def aggregate_job_pages(
    staging_dir: Union[str, Path],
    total_pages: int
) -> Tuple[List[Dict[str, Any]], int]:
    """
    Fault-tolerant aggregator for Worker 3:
    Iterates sequentially through pages 1 to total_pages.
    If a page result JSON is missing or corrupted, generates a placeholder
    to prevent crash loops (FileNotFoundError / Crash-Loop Prevention).
    """
    staging_path = Path(staging_dir)
    meta_dir = staging_path / "temp_meta"
    pages_meta: List[Dict[str, Any]] = []
    failed_count = 0

    for p_num in range(1, total_pages + 1):
        page_file = meta_dir / f"page_{p_num:04d}_result.json"
        if page_file.exists():
            try:
                with open(page_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    pages_meta.append(data)
            except Exception as e:
                logger.warning("Corrupted page result file %s: %s", page_file, e)
                failed_count += 1
                pages_meta.append(_create_failed_page_placeholder(p_num))
        else:
            logger.warning("Missing page result file: %s", page_file)
            failed_count += 1
            pages_meta.append(_create_failed_page_placeholder(p_num))

    return pages_meta, failed_count


def _create_failed_page_placeholder(page_num: int) -> Dict[str, Any]:
    return {
        "page_num": page_num,
        "page_id": f"page_{page_num:04d}",
        "char_count": 0,
        "word_count": 0,
        "viet_char_ratio": 0.0,
        "inversion_detected": False,
        "inversion_corrected": False,
        "text": f"=== [LỖI: TRANG {page_num:02d} KHÔNG THỂ XỬ LÝ HOẶC TỆP BỊ HỎNG] ===\n",
        "text_blocks": [],
        "figures": [],
        "performance": {
            "t_layout_ms": 0.0,
            "t_det_ms": 0.0,
            "t_rec_ms": 0.0,
            "t_total_ms": 0.0,
        },
        "status": "FAILED",
    }
