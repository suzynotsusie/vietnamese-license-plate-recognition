#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CHƯƠNG TRÌNH NHẬN DIỆN BIỂN SỐ XE TRÊN ẢNH ĐƠN
Sử dụng YOLOv8 (hoặc mô hình tùy chọn) phát hiện biển số + PaddleOCR nhận diện ký tự
"""

import os
import sys
from pathlib import Path
import argparse
import cv2
import torch
from ultralytics import YOLO
from paddleocr import PaddleOCR

# Thêm src vào PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from alpr.plate_format import normalize, display, plate_format


def parse_args():
    parser = argparse.ArgumentParser(description="ALPR Single Image Inference")
    parser.add_argument("--image", type=str, default=str(PROJECT_ROOT / "data" / "samples" / "2_117_0_29T153052_421_145_551_278.jpg"),
                        help="Đường dẫn tệp ảnh đầu vào")
    parser.add_argument("--model", type=str, default=str(PROJECT_ROOT / "weights" / "yolov8n.pt"),
                        help="Đường dẫn checkpoint (.pt)")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng tin cậy YOLO")
    parser.add_argument("--output", type=str, default="", help="Đường dẫn lưu ảnh kết quả (nếu có)")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Thiết bị tính toán (cuda hoặc cpu)")
    return parser.parse_args()


def main():
    args = parse_args()
    image_path = Path(args.image)
    if not image_path.exists():
        print(f"[LỖI] Không tìm thấy ảnh: {image_path}")
        return

    print(f"[*] Thiết bị sử dụng: {args.device.upper()}")
    print(f"[*] Tải mô hình YOLO: {args.model}")
    model = YOLO(args.model)

    print("[*] Khởi tạo PaddleOCR...")
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )

    image = cv2.imread(str(image_path))
    if image is None:
        print(f"[LỖI] Không thể đọc ảnh: {image_path}")
        return

    output = image.copy()
    results = model.predict(source=image, conf=args.conf, device=args.device, verbose=False)

    boxes = results[0].boxes
    print(f"[*] Phát hiện {len(boxes)} biển số khả dĩ:")

    for idx, box in enumerate(boxes):
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Padding nhẹ để không cắt lẹm viền ký tự
        h, w, _ = image.shape
        pad_x = int((x2 - x1) * 0.03)
        pad_y = int((y2 - y1) * 0.05)
        crop_x1 = max(0, x1 - pad_x)
        crop_y1 = max(0, y1 - pad_y)
        crop_x2 = min(w, x2 + pad_x)
        crop_y2 = min(h, y2 + pad_y)

        plate_crop = image[crop_y1:crop_y2, crop_x1:crop_x2]
        if plate_crop.size == 0:
            continue

        # Nhận diện OCR
        ocr_res = ocr.ocr(plate_crop, cls=False)
        raw_texts = []
        scores = []
        if ocr_res and ocr_res[0]:
            for line in ocr_res[0]:
                raw_texts.append(line[1][0])
                scores.append(line[1][1])

        combined_raw = "".join(raw_texts)
        norm_text = normalize(combined_raw)
        disp_text = display(norm_text) or norm_text
        mean_score = sum(scores) / len(scores) if scores else 0.0

        print(f"  - Biển {idx+1}: BBox=[{x1}, {y1}, {x2}, {y2}] | YOLO Conf={conf:.3f} | Text='{disp_text}' | OCR Conf={mean_score:.3f}")

        # Vẽ bounding box & nhãn lên ảnh
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{disp_text} ({conf:.2f})"
        cv2.putText(output, label, (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), output)
        print(f"[OK] Đã lưu ảnh kết quả tại: {out_path}")
    else:
        # Lưu mặc định vào reports/figures/demo_result.jpg
        default_out = PROJECT_ROOT / "reports" / "figures" / "demo_result.jpg"
        default_out.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(default_out), output)
        print(f"[OK] Đã lưu ảnh demo tại: {default_out}")


if __name__ == "__main__":
    main()
