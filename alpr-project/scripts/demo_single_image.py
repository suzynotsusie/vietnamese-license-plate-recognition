#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CHƯƠNG TRÌNH NHẬN DIỆN BIỂN SỐ XE TRÊN ẢNH ĐƠN
Sử dụng YOLOv8 (hoặc mô hình tùy chọn) phát hiện biển số + PaddleOCR nhận diện ký tự
"""

import argparse
import sys
from pathlib import Path

# Thêm src vào PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from alpr.paths import default_model_path, resolve_project_path


def _default_sample_image() -> Path:
    samples_dir = PROJECT_ROOT / "data" / "samples"
    preferred = samples_dir / "1_1010_1_36A38587_102_344_227_413.jpg"
    if preferred.is_file():
        return preferred
    for ext in ("*.jpg", "*.jpeg", "*.png"):
        found = sorted(samples_dir.glob(ext))
        if found:
            return found[0]
    return preferred


def parse_args():
    parser = argparse.ArgumentParser(description="ALPR Single Image Inference")
    parser.add_argument(
        "--image",
        type=str,
        default=str(_default_sample_image()),
        help="Đường dẫn tệp ảnh đầu vào",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(default_model_path("yolov8n.pt")),
        help="Đường dẫn checkpoint (.pt)",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng tin cậy YOLO")
    parser.add_argument("--output", type=str, default="", help="Đường dẫn lưu ảnh kết quả (nếu có)")
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Thiết bị tính toán (auto, cuda, 0 hoặc cpu)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_path = resolve_project_path(args.image, must_exist=True)
    if not image_path.is_file():
        print(f"[LỖI] Không tìm thấy ảnh: {image_path}")
        return 1

    model_path = resolve_project_path(args.model, must_exist=True)
    if not model_path.is_file():
        print(f"[LỖI] Không tìm thấy trọng số YOLO: {model_path}")
        return 1

    import cv2
    import torch
    from ultralytics import YOLO

    from alpr.ocr_engine import PaddleOCREngine, recognize_plate_crop

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    use_gpu_ocr = device != "cpu" and torch.cuda.is_available()

    print(f"[*] Thiết bị sử dụng: {device}")
    print(f"[*] Tải mô hình YOLO: {model_path}")
    model = YOLO(str(model_path))

    print("[*] Khởi tạo PaddleOCR (lang='en')...")
    ocr = PaddleOCREngine(lang="en", use_gpu=use_gpu_ocr)

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[LỖI] Không thể đọc ảnh: {image_path}")
        return 1

    output = image.copy()
    results = model.predict(source=image, conf=args.conf, device=device, verbose=False)

    boxes = results[0].boxes
    print(f"[*] Phát hiện {len(boxes)} biển số khả dĩ:")

    h, w, _ = image.shape
    for idx, box in enumerate(boxes):
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Padding nhẹ để không cắt lẹm viền ký tự
        pad_x = int((x2 - x1) * 0.03)
        pad_y = int((y2 - y1) * 0.05)
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(w, x2 + pad_x)
        crop_y2 = min(h, y2 + pad_y)

        plate_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if plate_crop.size == 0:
            continue

        ocr_info = recognize_plate_crop(ocr, plate_crop, vehicle="car", try_variants=True)
        disp_text = ocr_info["formatted"] or ocr_info["normalized"] or "UNKNOWN"
        mean_score = ocr_info["confidence"]

        print(
            f"  - Biển {idx + 1}: BBox=[{x1}, {y1}, {x2}, {y2}] | YOLO Conf={conf:.3f} | "
            f"Text='{disp_text}' | OCR Conf={mean_score:.3f} | Source={ocr_info['source']}"
        )

        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{disp_text} ({conf:.2f})"
        cv2.putText(
            output,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
        )

    out_path = (
        Path(args.output)
        if args.output
        else (PROJECT_ROOT / "reports" / "figures" / "demo_result.jpg")
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), output)
    print(f"[OK] Đã lưu ảnh kết quả tại: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
