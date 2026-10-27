#!/usr/bin/env python3
"""
main.py
-------
CLI Runner chuyên nghiệp cho Hệ Thống OCR Tiếng Việt (PaddleOCR + VietOCR + PP-DocLayout-S).
Hỗ trợ:
1. Xử lý 1 file PDF, 1 file ảnh đơn lẻ, hoặc 1 thư mục chứa nhiều file PDF/ảnh.
2. Tự động thích ứng cấu hình phần cứng CPU (Dynamic Hardware Auto-Profiling).
3. Xuất kết quả chuẩn hóa theo cấu trúc 5 phần (Structured Output Export).
4. Tùy chọn nén trọn bộ kết quả thành file ZIP 1-click.
"""

import os
import sys
import time
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

from ocr_pipeline import (
    VietnameseOcrPipeline,
    OcrConfig,
    detect_hardware_profile,
    export_document_results,
    create_zip_archive,
    get_export_structure_tree
)

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
SUPPORTED_PDF_EXTS = {".pdf"}


def print_summary_table(title: str, metrics: List[Tuple[str, str]]):
    """In bảng tóm tắt thông số đẹp mắt, trực quan và chuyên nghiệp ra màn hình Terminal."""
    col1_w = max(len(m[0]) for m in metrics) + 2
    col2_w = max(len(m[1]) for m in metrics) + 2
    col1_w = max(col1_w, 28)
    col2_w = max(col2_w, 32)
    inner_w = col1_w + col2_w + 3

    print(f"\n┌─{'─' * (inner_w - 2)}─┐")
    hdr = f" 📊 {title} "
    print(f"│{hdr.center(inner_w)}│")
    print(f"├─{'─' * col1_w}┬─{'─' * col2_w}┤")
    print(f"│ {'Chỉ số đo lường (Metric)'.ljust(col1_w - 1)}│ {'Giá trị thực tế (Value)'.ljust(col2_w - 1)}│")
    print(f"├─{'─' * col1_w}┼─{'─' * col2_w}┤")
    for k, v in metrics:
        print(f"│ {k.ljust(col1_w - 1)}│ {v.ljust(col2_w - 1)}│")
    print(f"└─{'─' * col1_w}┴─{'─' * col2_w}┘")


def process_single_file(
    pipeline: VietnameseOcrPipeline,
    file_path: Path,
    output_dir: Path,
    pages: Optional[str] = None,
    scale: float = 2.0,
    export_structure: bool = True,
    save_figures: bool = True,
    create_zip: bool = False
) -> Dict[str, Any]:
    """Xử lý một file PDF hoặc một file ảnh và xuất bản kết quả."""
    ext = file_path.suffix.lower()
    doc_stem = file_path.stem
    doc_out_dir = output_dir / doc_stem

    print(f"\n{'=' * 66}")
    print(f"📄 Bắt đầu xử lý: {file_path.name}")
    print(f"{'=' * 66}")

    doc_info = {
        "file_name": file_path.name,
        "doc_stem": doc_stem,
        "output_dir": doc_out_dir,
        "total_pages": 0,
        "total_time": 0.0,
        "total_boxes": 0,
        "total_figs": 0,
        "status": "FAIL"
    }

    if ext in SUPPORTED_PDF_EXTS:
        def on_page(p_num, total_p, elapsed, chars):
            print(f"  Trang {p_num:02d}/{total_p:02d} | Thời gian: {elapsed:.2f}s | Ký tự: {chars}")

        res = pipeline.process_pdf(
            str(file_path),
            scale=scale,
            progress_callback=on_page,
            save_figures=save_figures,
            export_structure=export_structure,
            output_dir=output_dir,
            pages=pages
        )

        total_pages = res["total_pages"]
        total_time = res["total_time"]
        avg_time = res["avg_time_per_page"]
        total_figs = sum(len(p.get("figures", [])) for p in res["page_results"])
        total_boxes = sum(len(p.get("text_blocks", [])) for p in res["page_results"])
        total_chars = sum(len(p.get("text", "")) for p in res["page_results"])
        viet_ratio = res["page_results"][0].get("viet_char_ratio", 1.0) * 100 if res["page_results"] else 100.0

        doc_info.update({
            "total_pages": total_pages,
            "total_time": total_time,
            "total_boxes": total_boxes,
            "total_figs": total_figs,
            "status": "SUCCESS"
        })

        metrics = [
            ("Tệp tài liệu", file_path.name),
            ("Số trang xử lý", f"{total_pages} trang" + (f" (phạm vi: {pages})" if pages else "")),
            ("Tổng thời gian thực thi", f"{total_time:.2f} s"),
            ("Thời gian trung bình / trang", f"{avg_time:.2f} s / trang"),
            ("Thông lượng (Throughput)", f"{res['throughput_ppm']:.1f} trang/phút (PPM)"),
            ("Tổng số vùng chữ (Boxes)", f"{total_boxes} boxes"),
            ("Tổng số hình ảnh bóc tách", f"{total_figs} hình"),
            ("Tổng số ký tự OCR", f"{total_chars} ký tự"),
            ("Độ tin cậy tiếng Việt", f"{viet_ratio:.1f} %"),
            ("Thư mục kết quả", str(doc_out_dir))
        ]
        print_summary_table(f"KẾT QUẢ XỬ LÝ [{file_path.name}]", metrics)

    elif ext in SUPPORTED_IMAGE_EXTS:
        t0 = time.time()
        res = pipeline.process_image(
            str(file_path),
            return_metadata=True,
            page_id=doc_stem,
            save_figures=save_figures if not export_structure else False
        )
        elapsed = time.time() - t0

        perf = res.get("performance", {})
        num_figs = len(res.get("figures", []))
        num_boxes = res.get("boxes_count", len(res.get("text_blocks", [])))
        char_cnt = len(res.get("text", ""))
        viet_ratio = res.get("viet_char_ratio", 1.0) * 100

        doc_info.update({
            "total_pages": 1,
            "total_time": elapsed,
            "total_boxes": num_boxes,
            "total_figs": num_figs,
            "status": "SUCCESS"
        })

        if export_structure:
            page_data = {
                "page_num": 1,
                "page_id": doc_stem,
                "original_image": res.get("original_image"),
                "image_path": str(file_path),
                "annotated_image": res.get("annotated_image"),
                "figures": res.get("figures", []),
                "text": res.get("text", ""),
                "text_blocks": res.get("text_blocks", []),
                "performance": perf,
                "boxes_count": num_boxes,
                "char_count": char_cnt,
                "word_count": len(res.get("text", "").split()),
                "viet_char_ratio": res.get("viet_char_ratio", 1.0)
            }
            export_document_results(
                doc_name=doc_stem,
                pages_data=[page_data],
                output_dir=output_dir,
                telemetry_summary={
                    "total_pages": 1,
                    "total_time": elapsed,
                    "avg_time_per_page": elapsed,
                    "throughput_ppm": (1.0 / max(elapsed, 1e-6)) * 60.0
                }
            )

        metrics = [
            ("Tệp hình ảnh", file_path.name),
            ("Số trang xử lý", "1 trang"),
            ("Tổng thời gian thực thi", f"{elapsed:.2f} s"),
            ("Layout & Crop (ms)", f"{perf.get('t_layout_ms', 0.0):.1f} ms"),
            ("Text Detection (ms)", f"{perf.get('t_det_ms', 0.0):.1f} ms"),
            ("VietOCR Recognition (ms)", f"{perf.get('t_rec_ms', 0.0):.1f} ms"),
            ("Số vùng chữ (Boxes)", f"{num_boxes} boxes"),
            ("Số hình ảnh bóc tách", f"{num_figs} hình"),
            ("Số ký tự OCR", f"{char_cnt} ký tự"),
            ("Độ tin cậy tiếng Việt", f"{viet_ratio:.1f} %"),
            ("Thư mục kết quả", str(doc_out_dir))
        ]
        print_summary_table(f"KẾT QUẢ XỬ LÝ [{file_path.name}]", metrics)

    else:
        print(f"❌ Lỗi: Định dạng tệp '{ext}' không được hỗ trợ. Bỏ qua.")
        return doc_info

    if export_structure and doc_out_dir.exists():
        print(f"\n📁 Cấu trúc thư mục kết quả xuất bản:")
        print(get_export_structure_tree(doc_out_dir))

        if create_zip:
            zip_target = doc_out_dir.parent / f"{doc_stem}_complete.zip"
            create_zip_archive(doc_out_dir, zip_target)
            print(f"📦 Đã đóng gói ZIP: {zip_target} ({zip_target.stat().st_size / 1024:.1f} KB)")

    return doc_info


def main():
    parser = argparse.ArgumentParser(
        description="Vietnamese OCR Pipeline CLI (PaddleOCR PP-OCRv6 + VietOCR Seq2Seq + PP-DocLayout-S)"
    )
    parser.add_argument(
        "--input", "-i",
        dest="input",
        default=None,
        help="Đường dẫn file PDF, file ảnh lẻ hoặc thư mục chứa các tài liệu cần xử lý (bắt buộc)"
    )
    parser.add_argument(
        "--output", "--output-dir", "-o",
        dest="output_dir",
        default=os.getenv("OCR_OUTPUT_DIR", "output"),
        help="Thư mục gốc lưu trữ cấu trúc kết quả chuẩn hóa (mặc định: output hoặc cấu hình OCR_OUTPUT_DIR)"
    )
    parser.add_argument(
        "--pages", "-p",
        type=str,
        default=None,
        help="Phạm vi trang PDF cần xử lý (ví dụ: '1-5', '1,3,5', '2'). Mặc định: xử lý toàn bộ tài liệu."
    )
    parser.add_argument(
        "--scale", "-s",
        type=float,
        default=2.0,
        help="Render scale cho PDF (mặc định: 2.0 ~147 DPI, sweet spot tối ưu độ chính xác)"
    )
    parser.add_argument(
        "--export-structure",
        action="store_true",
        default=True,
        help="Bật xuất kết quả theo cấu trúc thư mục 5 phần chuẩn hóa (bật mặc định)"
    )
    parser.add_argument(
        "--no-export-structure",
        action="store_false",
        dest="export_structure",
        help="Tắt xuất kết quả theo cấu trúc thư mục 5 phần"
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Tắt tính năng tự động bóc tách và lưu hình ảnh/biểu đồ minh họa"
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Tự động đóng gói trọn bộ kết quả của mỗi tài liệu thành file .zip"
    )

    args = parser.parse_args()

    if not args.input:
        parser.print_help()
        print("\n💡 Ví dụ thực thi nhanh:")
        print("  python main.py --input path/to/document.pdf")
        print("  python main.py --input path/to/image.png")
        print("  python main.py --input path/to/folder_of_docs/")
        print("  python main.py --input path/to/document.pdf --zip")
        sys.exit(0)

    input_path = Path(args.input)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        print(f"❌ Lỗi: Không tìm thấy đường dẫn đầu vào: {input_path}")
        sys.exit(1)

    # 1. Thu thập và kiểm tra tính hợp lệ của tệp đầu vào trước khi khởi tạo mô hình
    files_to_process: List[Path] = []
    if input_path.is_dir():
        for item in sorted(input_path.iterdir()):
            if item.is_file():
                ext = item.suffix.lower()
                if ext in SUPPORTED_PDF_EXTS or ext in SUPPORTED_IMAGE_EXTS:
                    files_to_process.append(item)
        if not files_to_process:
            print(f"⚠️ Thư mục '{input_path}' không chứa file PDF hoặc ảnh hợp lệ.")
            sys.exit(0)
    else:
        ext = input_path.suffix.lower()
        if ext not in SUPPORTED_PDF_EXTS and ext not in SUPPORTED_IMAGE_EXTS:
            print(f"❌ Lỗi: Định dạng tệp '{ext}' không được hỗ trợ. Chỉ hỗ trợ PDF và ảnh ({', '.join(sorted(SUPPORTED_IMAGE_EXTS | SUPPORTED_PDF_EXTS))}).")
            sys.exit(1)
        files_to_process.append(input_path)

    # 2. Hiển thị thông số phần cứng tự động phát hiện
    hw = detect_hardware_profile()
    print("=" * 66)
    print("🚀 VIETNAMESE OCR PRODUCTION PIPELINE")
    print("=" * 66)
    print(f"💻 Cấu hình phần cứng tự động (Auto-Profiling):")
    print(f"  • Nhân vật lý / Luồng logic: {hw['physical_cores']} Cores / {hw['logical_cores']} Threads")
    print(f"  • PaddleOCR Text Det      : {hw['det_threads']} luồng CPU")
    print(f"  • PP-LCNet Orientation    : {hw['ori_threads']} luồng CPU")
    print(f"  • PP-DocLayout-S ONNX     : {hw['layout_threads']} luồng CPU")
    print(f"  • VietOCR PyTorch Rec     : {hw['torch_threads']} luồng CPU")
    print(f"📂 Thư mục xuất kết quả     : {output_dir.resolve()}")
    if args.pages:
        print(f"📄 Phạm vi trang lọc        : {args.pages}")
    if input_path.is_dir():
        print(f"🔍 Phát hiện {len(files_to_process)} tệp hợp lệ trong thư mục '{input_path}'.")
    print("=" * 66)

    # 3. Khởi tạo Pipeline duy nhất tái sử dụng
    config = OcrConfig(
        render_scale=args.scale,
        enable_figure_extraction=not args.no_figures,
        save_figures=not args.no_figures
    )
    pipeline = VietnameseOcrPipeline(config=config)

    # 4. Xử lý tuần tự từng tài liệu
    processed_summaries = []
    start_all = time.time()
    for file_item in files_to_process:
        doc_res = process_single_file(
            pipeline=pipeline,
            file_path=file_item,
            output_dir=output_dir,
            pages=args.pages,
            scale=args.scale,
            export_structure=args.export_structure,
            save_figures=not args.no_figures,
            create_zip=args.zip
        )
        processed_summaries.append(doc_res)

    total_all_time = time.time() - start_all

    # 5. Bảng tổng kết đa tệp nếu xử lý từ 2 tài liệu trở lên
    if len(processed_summaries) > 1:
        print(f"\n┌─{'─' * 74}─┐")
        print(f"│{' 📋 TỔNG KẾT TOÀN BỘ CÁC TÀI LIỆU '.center(76)}│")
        print(f"├────┬─────────────────────────────┬───────┬────────────┬───────────┬─────────┤")
        print(f"│ STT│ Tên Tài Liệu                │ Trang │ Thời Gian  │ Hộp Chữ   │ Số Ảnh  │")
        print(f"├────┼─────────────────────────────┼───────┼────────────┼───────────┼─────────┤")
        total_p_all = 0
        total_b_all = 0
        total_f_all = 0
        for i, s in enumerate(processed_summaries, start=1):
            name_cut = (s["file_name"][:25] + "...") if len(s["file_name"]) > 28 else s["file_name"]
            p_cnt = s.get("total_pages", 0)
            t_sec = s.get("total_time", 0.0)
            b_cnt = s.get("total_boxes", 0)
            f_cnt = s.get("total_figs", 0)
            total_p_all += p_cnt
            total_b_all += b_cnt
            total_f_all += f_cnt
            print(f"│ {str(i).rjust(2)} │ {name_cut.ljust(28)}│ {str(p_cnt).rjust(5)} │ {f'{t_sec:.2f}s'.rjust(10)} │ {str(b_cnt).rjust(9)} │ {str(f_cnt).rjust(7)} │")
        print(f"├────┼─────────────────────────────┼───────┼────────────┼───────────┼─────────┤")
        print(f"│ TỔNG CỘNG: {len(processed_summaries)} tệp{' ' * (18 - len(str(len(processed_summaries))))}│ {str(total_p_all).rjust(5)} │ {f'{total_all_time:.2f}s'.rjust(10)} │ {str(total_b_all).rjust(9)} │ {str(total_f_all).rjust(7)} │")
        print(f"└────┴─────────────────────────────┴───────┴────────────┴───────────┴─────────┘")

    print(f"\n{'=' * 66}")
    print(f"🎉 HOÀN THÀNH TOÀN BỘ {len(files_to_process)} TÀI LIỆU TRONG {total_all_time:.2f}s!")
    print(f"📁 Kết quả đã được lưu tại: {output_dir.resolve()}")
    print(f"{'=' * 66}\n")


if __name__ == "__main__":
    main()
