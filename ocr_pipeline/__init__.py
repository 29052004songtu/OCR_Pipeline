"""
Package OCR Pipeline tiếng Việt tối ưu cho CPU.
Kết hợp PaddleOCR (PP-OCRv6 Det + Orientation), VietOCR (VGG-Seq2Seq Rec),
và PP-DocLayout-S (Standalone ONNX Layout Detection & Figure Extraction).
Hỗ trợ Dynamic Hardware Auto-Profiling và Structured Output Export.
"""
from .config import OcrConfig, PipelineConfig, detect_hardware_profile
from .pipeline import VietnameseOcrPipeline, UnifiedDocumentPipeline, parse_page_selection
from .detector import PaddleDetector, TextDetector
from .recognizer import VietOcrRecognizer, TextRecognizer
from .layout_detector import LayoutDetector
from .geometry import (
    draw_annotated_boxes,
    associate_ocr_boxes_with_images,
    sort_reading_order,
    recursive_yx_cut
)
from .exporter import (
    export_document_results,
    create_zip_archive,
    get_export_structure_tree
)

__all__ = [
    "OcrConfig",
    "PipelineConfig",
    "detect_hardware_profile",
    "VietnameseOcrPipeline",
    "UnifiedDocumentPipeline",
    "parse_page_selection",
    "PaddleDetector",
    "TextDetector",
    "VietOcrRecognizer",
    "TextRecognizer",
    "LayoutDetector",
    "draw_annotated_boxes",
    "associate_ocr_boxes_with_images",
    "sort_reading_order",
    "recursive_yx_cut",
    "export_document_results",
    "create_zip_archive",
    "get_export_structure_tree"
]
