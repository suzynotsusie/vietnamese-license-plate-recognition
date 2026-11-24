#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HỆ THỐNG PHÂN TÍCH BIỂN SỐ XE HÀNG LOẠT & TỰ ĐỘNG XUẤT BÁO CÁO ĐÁNH GIÁ (MARKDOWN REPORT)
-----------------------------------------------------------------------------------
- Phát hiện biển số xe (YOLOv8 - Mô hình tốt nhất: YOLOv8s)
- Nhận dạng ký tự (PaddleOCR kết hợp lọc & chuẩn hóa định dạng biển số Việt Nam)
- Tự động trích xuất Ground Truth từ tên file (hỗ trợ dataset VNLP và tên đặt theo biển)
- Tính toán đầy đủ chỉ số đánh giá (Evaluation Metrics: Accuracy, CER, IoU, Precision, Recall, Latency)
- Xuất báo cáo Markdown (.md) chi tiết kèm bảng tổng hợp và phân tích lỗi.
"""

import os
import sys
import time
import re
import argparse
from pathlib import Path
from datetime import datetime
import json

# Import torch trước PaddleOCR để tránh lỗi DLL trên Windows
import torch
import cv2
import numpy as np
from ultralytics import YOLO
from paddleocr import PaddleOCR


# ==============================================================================
# 1. HÀM CHUẨN HÓA & TRÍCH XUẤT GROUND TRUTH TỪ TÊN FILE
# ==============================================================================

def normalize_text(raw_text: str) -> str:
    """Loại bỏ ký tự lạ, chuyển hoa, Đ -> D, bỏ dấu gạch / chấm / khoảng trắng."""
    if not raw_text:
        return ""
    text = raw_text.upper().replace("Đ", "D")
    return re.sub(r"[^A-Z0-9]", "", text)


def format_display_plate(plate_str: str) -> str:
    """Định dạng chuỗi gọn thành dạng biển số hiển thị (VD: 30A12345 -> 30A-123.45)."""
    s = normalize_text(plate_str)
    # Ô tô: 2 số + 1-2 chữ + 4-5 số
    m_car = re.match(r"^(\d{2}[A-Z]{1,2})(\d{4,5})$", s)
    if m_car:
        head, num = m_car.groups()
        if len(num) == 5:
            return f"{head}-{num[:3]}.{num[3:]}"
        return f"{head}-{num}"
    
    # Xe máy: 2 số + 1 chữ + 1 chữ/số + 4-5 số
    m_moto = re.match(r"^(\d{2}[A-Z][A-Z0-9])(\d{4,5})$", s)
    if m_moto:
        head, num = m_moto.groups()
        if len(num) == 5:
            return f"{head[:2]}-{head[2:]} {num[:3]}.{num[3:]}"
        return f"{head[:2]}-{head[2:]} {num}"
        
    return s


def parse_ground_truth(filename: str, img_w: int = None, img_h: int = None):
    """
    Trích xuất Ground Truth (biển số và tọa độ bbox) từ tên file ảnh.
    Hỗ trợ:
      1. Chuẩn VNLP: 1_1002_0_36A38575_93_240_164_309.jpg
         -> row_type: 0 (1 dòng) hoặc 1 (2 dòng)
         -> plate: 36A38575
         -> bbox: [93, 240, 164, 309] (xmin, ymin, xmax, ymax)
      2. Tên file chứa chuỗi biển số xe: VD 30A-123.45.jpg, car_29G141081.png
    """
    stem = Path(filename).stem
    
    # Mẫu 1: Chuẩn dataset VNLP
    # VD: 1_1002_0_36A38575_93_240_164_309 hoặc 1_100_0_29f162202_267_43_407_150
    vnlp_pattern = re.compile(r"^(\d+)_(\d+)_([01])_([A-Za-z0-9]+)_(\d+)_(\d+)_(\d+)_(\d+)$")
    m_vnlp = vnlp_pattern.match(stem)
    if m_vnlp:
        _, _, row_code, raw_plate, c1, c2, c3, c4 = m_vnlp.groups()
        gt_plate = normalize_text(raw_plate)
        
        # Nhận diện phân loại xe máy vs ô tô
        is_moto = bool(re.match(r"^\d{2}[A-Z][A-Z0-9]\d{4,5}$", gt_plate))
        if is_moto:
            row_type = "Xe máy (2 dòng)"
        elif row_code == "0":
            row_type = "Ô tô (1 dòng dài)"
        else:
            row_type = "Ô tô (2 dòng vuông)"

        # Tọa độ bbox: đảm bảo [xmin, ymin, xmax, ymax]
        p1, p2, p3, p4 = int(c1), int(c2), int(c3), int(c4)
        xmin, xmax = min(p1, p3), max(p1, p3)
        ymin, ymax = min(p2, p4), max(p2, p4)
        bbox = [xmin, ymin, xmax, ymax]

        return {
            "has_label": True,
            "gt_plate": gt_plate,
            "row_type": row_type,
            "gt_bbox": bbox,
            "format": "VNLP"
        }

    # Mẫu 2: Tên file có dạng biển số xe (ô tô hoặc xe máy)
    plate_pattern = re.compile(r"([1-9]\d[A-Za-z]{1,2}[-_]?[0-9]{4,5}|[1-9]\d[A-Za-z][A-Za-z0-9][-_]?[0-9]{4,5})")
    m_plate = plate_pattern.search(stem)
    if m_plate:
        gt_plate = normalize_text(m_plate.group(1))
        # Dự đoán sơ bộ layout dựa trên độ dài / loại
        row_type = "Không xác định"
        return {
            "has_label": True,
            "gt_plate": gt_plate,
            "row_type": row_type,
            "gt_bbox": None,
            "format": "Filename"
        }

    # Không có nhãn
    return {
        "has_label": False,
        "gt_plate": "",
        "row_type": "Không xác định",
        "gt_bbox": None,
        "format": "None"
    }


# ==============================================================================
# 2. HẬU XỬ LÝ KÝ TỰ BIỂN SỐ VIỆT NAM (SMART DISAMBIGUATION)
# ==============================================================================

def postprocess_plate_text(ocr_lines):
    """
    Sắp xếp các dòng chữ theo thứ tự không gian (trên -> dưới, trái -> phải)
    và áp dụng quy tắc định dạng biển số xe Việt Nam để sửa nhầm lẫn ký tự.
    """
    if not ocr_lines:
        return ""

    # Sắp xếp các dòng dựa theo tọa độ Y trung bình
    def get_avg_y(line_data):
        box = line_data[0]
        return (box[0][1] + box[2][1]) / 2.0

    def get_avg_x(line_data):
        box = line_data[0]
        return (box[0][0] + box[2][0]) / 2.0

    # Phân nhóm các dòng nếu chênh lệch Y đủ lớn (biển 2 dòng)
    sorted_lines = sorted(ocr_lines, key=get_avg_y)
    
    # Lấy text
    raw_texts = []
    for line in sorted_lines:
        text, conf = line[1]
        norm = normalize_text(text)
        # Bỏ các nhãn tạp như "VN", "VIE", "VIETNAM"
        if norm in ["VN", "VIE", "VIETNAM"] and len(norm) <= 3:
            continue
        if norm:
            raw_texts.append(norm)

    joined = "".join(raw_texts)
    if not joined:
        return ""

    # Khử nhiễu ký tự theo quy luật biển số xe Việt Nam:
    # Cấu trúc phổ biến ô tô: 2 số (tỉnh) + 1-2 chữ (seri) + 4-5 số
    # VD: 30A12345, 51LD12345
    chars = list(joined)
    n = len(chars)

    # 1. Hai ký tự đầu PHẢI LÀ SỐ (mã tỉnh: 11 - 99)
    if n >= 2:
        for idx in [0, 1]:
            if chars[idx] in ["O", "D", "Q"]: chars[idx] = "0"
            elif chars[idx] in ["I", "L", "T"]: chars[idx] = "1"
            elif chars[idx] == "Z": chars[idx] = "2"
            elif chars[idx] == "A": chars[idx] = "4"
            elif chars[idx] == "S": chars[idx] = "5"
            elif chars[idx] in ["G", "b"]: chars[idx] = "6"
            elif chars[idx] == "B": chars[idx] = "8"

    # 2. Ký tự thứ 3 (và thứ 4 nếu biển ngoại giao/LD/xe con 2 chữ) PHẢI LÀ CHỮ
    if n >= 3:
        if chars[2] == "0": chars[2] = "D"
        elif chars[2] == "8": chars[2] = "B"
        elif chars[2] == "5": chars[2] = "S"
        elif chars[2] == "1": chars[2] = "T"
        elif chars[2] == "4": chars[2] = "A"

    # 3. Các ký tự cuối cùng (4-5 ký tự cuối) PHẢI LÀ SỐ
    # Đối với biển 9 ký tự (ô tô 30A12345 hoặc xe máy 29F162202): 5 ký tự cuối là số (start_num_idx = 4)
    # Đối với biển 8 ký tự (ô tô 30A1234 hoặc xe máy 30Y39230): 4 hoặc 5 ký tự cuối là số
    num_digits_at_end = 5 if n >= 9 else 4
    start_num_idx = max(4 if n >= 9 else 3, n - num_digits_at_end)
    for idx in range(start_num_idx, n):
        if chars[idx] in ["O", "D", "Q"]: chars[idx] = "0"
        elif chars[idx] in ["I", "L"]: chars[idx] = "1"
        elif chars[idx] == "Z": chars[idx] = "2"
        elif chars[idx] == "A": chars[idx] = "4"
        elif chars[idx] == "S": chars[idx] = "5"
        elif chars[idx] in ["G", "b"]: chars[idx] = "6"
        elif chars[idx] == "B": chars[idx] = "8"

    return "".join(chars)


# ==============================================================================
# 3. TÍNH TOÁN CÁC CHỈ SỐ METRIC (ACCURACY, CER, IOU)
# ==============================================================================

def levenshtein_distance(s1: str, s2: str) -> int:
    """Khoảng cách Levenshtein giữa hai chuỗi ký tự."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i - 1] == s2[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                dp[i][j] = 1 + min(dp[i - 1][j], dp[i][j - 1], dp[i - 1][j - 1])
    return dp[m][n]


def calculate_iou(boxA, boxB):
    """Tính Intersection over Union giữa hai hộp [xmin, ymin, xmax, ymax]."""
    if not boxA or not boxB:
        return 0.0

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    interArea = inter_w * inter_h

    boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])

    denom = float(boxAArea + boxBArea - interArea)
    if denom <= 0:
        return 0.0
    return interArea / denom


# ==============================================================================
# 4. PIPELINE PHÂN TÍCH THƯ MỤC ẢNH
# ==============================================================================

class ALPRBatchAnalyzer:
    def __init__(
        self,
        weights_path: str = "runs/detect/runs/yolov8s/weights/best.pt",
        conf_thresh: float = 0.25,
        device: str = None
    ):
        print("=" * 60)
        print("KHỞI TẠO HỆ THỐNG PHÂN TÍCH BIỂN SỐ XE HÀNG LOẠT (ALPR BATCH)")
        print("=" * 60)

        # 1. Chọn Device
        if device is None:
            self.device = "0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        print(f"[*] Thiết bị tính toán: {self.device} (CUDA: {torch.cuda.is_available()})")

        # 2. Load Model YOLOv8 (Detector tốt nhất)
        model_p = Path(weights_path)
        if not model_p.exists():
            # Fallback nếu đường dẫn tương đối
            alt_path = Path(__file__).parent / weights_path
            if alt_path.exists():
                weights_path = str(alt_path)
            else:
                # Thử tìm best.pt trong các folder runs
                found = list(Path(__file__).parent.glob("runs/**/best.pt"))
                if found:
                    weights_path = str(found[0])
                    print(f"[!] Tự động chuyển sang model có sẵn: {weights_path}")
                else:
                    raise FileNotFoundError(f"Không tìm thấy file trọng số YOLO: {weights_path}")

        print(f"[*] Tải mô hình YOLO: {weights_path}")
        self.detector = YOLO(weights_path)
        self.conf_thresh = conf_thresh

        # 3. Khởi tạo PaddleOCR
        print("[*] Khởi tạo mô hình OCR: PaddleOCR (Tiếng Anh/Biển số)")
        self.ocr = PaddleOCR(
            use_angle_cls=False,
            lang='en',
            show_log=False,
            enable_mkldnn=False
        )
        print("[+] Khởi tạo hoàn tất, sẵn sàng phân tích!")
        print("-" * 60)

    def process_single_image(self, image_path: Path):
        """Phân tích một ảnh đơn lẻ: phát hiện, cắt, đọc chữ và so sánh với Ground Truth."""
        t_start = time.perf_counter()
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            return {
                "success": False,
                "error": "Không thể đọc file ảnh",
                "filename": image_path.name
            }

        h, w = img_bgr.shape[:2]

        # Trích xuất nhãn từ tên file
        gt_info = parse_ground_truth(image_path.name, w, h)

        # 1. Phát hiện biển số bằng YOLO
        t_det_start = time.perf_counter()
        results = self.detector.predict(
            source=img_bgr,
            conf=self.conf_thresh,
            imgsz=640,
            device=self.device,
            verbose=False
        )
        t_det = (time.perf_counter() - t_det_start) * 1000.0

        detections = []
        if len(results) > 0 and results[0].boxes is not None:
            for box in results[0].boxes:
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0].cpu().numpy())
                cls_id = int(box.cls[0].cpu().numpy())
                
                # Giới hạn tọa độ
                x1 = max(0, xyxy[0])
                y1 = max(0, xyxy[1])
                x2 = min(w, xyxy[2])
                y2 = min(h, xyxy[3])
                
                if (x2 - x1) > 5 and (y2 - y1) > 5:
                    detections.append({
                        "bbox": [x1, y1, x2, y2],
                        "conf": conf,
                        "cls": cls_id
                    })

        # Sắp xếp theo confidence cao nhất
        detections.sort(key=lambda d: d["conf"], reverse=True)

        # 2. Nhận dạng ký tự (OCR) trên biển số phát hiện được
        plate_found = len(detections) > 0
        best_plate_pred = ""
        best_conf = 0.0
        best_bbox = None
        plate_crop = None
        t_ocr = 0.0

        if plate_found:
            best_det = detections[0]
            best_bbox = best_det["bbox"]
            best_conf = best_det["conf"]
            
            x1, y1, x2, y2 = best_bbox
            # Thêm lề an toàn 3%
            pad_w = int((x2 - x1) * 0.03)
            pad_h = int((y2 - y1) * 0.03)
            cx1 = max(0, x1 - pad_w)
            cy1 = max(0, y1 - pad_h)
            cx2 = min(w, x2 + pad_w)
            cy2 = min(h, y2 + pad_h)

            plate_crop = img_bgr[cy1:cy2, cx1:cx2]

            if plate_crop.size > 0:
                t_ocr_start = time.perf_counter()
                ocr_out = self.ocr.ocr(plate_crop, cls=False)
                t_ocr = (time.perf_counter() - t_ocr_start) * 1000.0

                if ocr_out and len(ocr_out) > 0 and ocr_out[0] is not None:
                    raw_lines = ocr_out[0]
                    best_plate_pred = postprocess_plate_text(raw_lines)

        t_total = (time.perf_counter() - t_start) * 1000.0

        # 3. Đánh giá kết quả nếu có Ground Truth
        is_exact_match = False
        cer = 0.0
        char_acc = 0.0
        iou = 0.0
        lev_dist = 0

        if gt_info["has_label"]:
            gt_norm = gt_info["gt_plate"]
            pred_norm = best_plate_pred
            is_exact_match = (gt_norm == pred_norm)
            lev_dist = levenshtein_distance(pred_norm, gt_norm)
            max_len = max(len(gt_norm), len(pred_norm), 1)
            cer = lev_dist / max_len
            char_acc = max(0.0, (1.0 - cer) * 100.0)

            if gt_info["gt_bbox"] and best_bbox:
                iou = calculate_iou(best_bbox, gt_info["gt_bbox"])

        return {
            "success": True,
            "filename": image_path.name,
            "path": str(image_path),
            "width": w,
            "height": h,
            "has_label": gt_info["has_label"],
            "gt_plate": gt_info["gt_plate"],
            "row_type": gt_info["row_type"],
            "gt_bbox": gt_info["gt_bbox"],
            "plate_detected": plate_found,
            "pred_bbox": best_bbox,
            "pred_plate": best_plate_pred,
            "pred_display": format_display_plate(best_plate_pred),
            "gt_display": format_display_plate(gt_info["gt_plate"]) if gt_info["has_label"] else "",
            "det_conf": best_conf,
            "iou": iou,
            "is_exact_match": is_exact_match,
            "levenshtein_distance": lev_dist,
            "cer": cer,
            "char_accuracy": char_acc,
            "time_det_ms": t_det,
            "time_ocr_ms": t_ocr,
            "time_total_ms": t_total,
            "plate_crop": plate_crop,
            "detections": detections
        }

    def render_annotated_image(self, item_res: dict, out_path: Path):
        """Vẽ bounding box, nhãn dự đoán và nhãn thực tế lên ảnh kết quả."""
        img = cv2.imread(item_res["path"])
        if img is None:
            return

        h, w = img.shape[:2]
        pred_box = item_res["pred_bbox"]
        gt_box = item_res["gt_bbox"]

        # Vẽ GT box màu xanh dương (nếu có)
        if gt_box:
            cv2.rectangle(img, (gt_box[0], gt_box[1]), (gt_box[2], gt_box[3]), (255, 100, 0), 2)
            cv2.putText(
                img, f"GT: {item_res['gt_display']}",
                (gt_box[0], max(20, gt_box[1] - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 100, 0), 2
            )

        # Vẽ Predicted box: Xanh lá nếu đúng, Đỏ nếu sai, Vàng nếu không có nhãn
        if pred_box:
            if not item_res["has_label"]:
                box_color = (0, 215, 255) # Vàng cam
            elif item_res["is_exact_match"]:
                box_color = (0, 220, 0)   # Xanh lá
            else:
                box_color = (0, 0, 255)   # Đỏ

            cv2.rectangle(img, (pred_box[0], pred_box[1]), (pred_box[2], pred_box[3]), box_color, 2)
            
            label_text = item_res["pred_display"] if item_res["pred_display"] else "Khong doc duoc"
            conf_str = f" ({item_res['det_conf']:.2f})"
            full_label = f"PRED: {label_text}{conf_str}"
            
            y_pos = min(h - 10, pred_box[3] + 20) if pred_box[1] < 35 else pred_box[1] - 8
            cv2.putText(
                img, full_label,
                (pred_box[0], y_pos),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2
            )

        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)


# ==============================================================================
# 5. XUẤT BÁO CÁO MARKDOWN REPORT ĐẦY ĐỦ METRIC
# ==============================================================================

def generate_markdown_report(
    results: list,
    output_dir: Path,
    report_file: Path,
    model_name: str = "YOLOv8s + PaddleOCR",
    input_folder_str: str = ""
):
    """Tạo báo cáo Markdown chuẩn báo cáo khoa học và kỹ thuật."""
    total_imgs = len(results)
    labeled_results = [r for r in results if r["has_label"]]
    unlabeled_results = [r for r in results if not r["has_label"]]
    
    total_labeled = len(labeled_results)
    total_unlabeled = len(unlabeled_results)

    # Thống kê thời gian
    avg_det_time = np.mean([r["time_det_ms"] for r in results]) if total_imgs > 0 else 0
    avg_ocr_time = np.mean([r["time_ocr_ms"] for r in results if r["plate_detected"]]) if any(r["plate_detected"] for r in results) else 0
    avg_total_time = np.mean([r["time_total_ms"] for r in results]) if total_imgs > 0 else 0
    fps = 1000.0 / avg_total_time if avg_total_time > 0 else 0

    # Thống kê Metric trên tập có nhãn
    if total_labeled > 0:
        det_success_count = sum(1 for r in labeled_results if r["plate_detected"])
        det_success_rate = (det_success_count / total_labeled) * 100.0

        exact_match_count = sum(1 for r in labeled_results if r["is_exact_match"])
        exact_match_acc = (exact_match_count / total_labeled) * 100.0

        avg_cer = np.mean([r["cer"] for r in labeled_results])
        avg_char_acc = np.mean([r["char_accuracy"] for r in labeled_results])

        # IoU (trên các ảnh có ground truth bbox)
        iou_list = [r["iou"] for r in labeled_results if r["gt_bbox"] is not None]
        avg_iou = np.mean(iou_list) if iou_list else 0.0
        iou_50_count = sum(1 for iou in iou_list if iou >= 0.5)
        iou_50_rate = (iou_50_count / len(iou_list) * 100.0) if iou_list else 0.0

        # Phân loại theo loại phương tiện & kiểu dáng
        moto_results = [r for r in labeled_results if "Xe máy" in r["row_type"]]
        car1_results = [r for r in labeled_results if "1 dòng" in r["row_type"]]
        car2_results = [r for r in labeled_results if "Ô tô (2 dòng" in r["row_type"]]

        acc_moto = (sum(1 for r in moto_results if r["is_exact_match"]) / len(moto_results) * 100.0) if moto_results else 0.0
        acc_car1 = (sum(1 for r in car1_results if r["is_exact_match"]) / len(car1_results) * 100.0) if car1_results else 0.0
        acc_car2 = (sum(1 for r in car2_results if r["is_exact_match"]) / len(car2_results) * 100.0) if car2_results else 0.0
    else:
        det_success_count = sum(1 for r in results if r["plate_detected"])
        det_success_rate = (det_success_count / total_imgs * 100.0) if total_imgs > 0 else 0
        exact_match_count = 0
        exact_match_acc = 0.0
        avg_cer = 0.0
        avg_char_acc = 0.0
        avg_iou = 0.0
        iou_50_rate = 0.0
        moto_results, car1_results, car2_results = [], [], []
        acc_moto, acc_car1, acc_car2 = 0.0, 0.0, 0.0

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    md = []
    md.append(f"# BÁO CÁO KẾT QUẢ NHẬN DẠNG BIỂN SỐ XE (ALPR EVALUATION REPORT)")
    md.append(f"")
    md.append(f"> **Thời gian xuất báo cáo:** `{now_str}`  ")
    md.append(f"> **Thư mục dữ liệu nguồn:** `{input_folder_str}`  ")
    md.append(f"> **Mô hình triển khai:** `{model_name}`  ")
    md.append(f"> **Môi trường suy luận:** `{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}`  ")
    md.append(f"")
    md.append(f"---")
    md.append(f"")
    md.append(f"## 1. TỔNG QUAN PHÂN TÍCH (EXECUTIVE SUMMARY)")
    md.append(f"")
    md.append(f"| Chỉ số tổng hợp | Giá trị đo đạc | Ghi chú |")
    md.append(f"| :--- | :---: | :--- |")
    md.append(f"| **Tổng số lượng ảnh kiểm thử** | **{total_imgs}** | Toàn bộ ảnh trong thư mục |")
    md.append(f"| **Số ảnh có gán nhãn Ground Truth** | **{total_labeled}** ({total_labeled/total_imgs*100:.1f}%) | Phục vụ tính toán bộ chỉ số Metric |")
    md.append(f"| **Số ảnh không có nhãn** | **{total_unlabeled}** ({total_unlabeled/total_imgs*100:.1f}%) | Đánh giá bằng trực quan hóa |")
    md.append(f"| **Thời gian phát hiện TB (YOLO Detection)** | **{avg_det_time:.2f} ms** | Thời gian xác định vị trí biển |")
    md.append(f"| **Thời gian đọc chữ TB (PaddleOCR)** | **{avg_ocr_time:.2f} ms** | Thời gian trích xuất ký tự |")
    md.append(f"| **Tổng độ trễ TB (End-to-End Latency)** | **{avg_total_time:.2f} ms** | Tốc độ tương đương **{fps:.1f} FPS** |")
    md.append(f"")

    # ==============================================================================
    # 2. BẢNG CHỈ SỐ METRIC ĐÁNH GIÁ (NẾU CÓ ẢNH ĐƯỢC GÁN NHÃN)
    # ==============================================================================
    if total_labeled > 0:
        md.append(f"## 2. BẢNG CHỈ SỐ ĐÁNH GIÁ ĐỘ CHÍNH XÁC (EVALUATION METRICS)")
        md.append(f"")
        md.append(f"Do tập dữ liệu đầu vào chứa các ảnh có tên tệp gán nhãn định dạng chuẩn, hệ thống tự động tính toán các chỉ số kiểm thử khắt khe theo chuẩn quốc tế:")
        md.append(f"")
        md.append(f"| Nhóm tiêu chí | Tên chỉ số (Metric) | Kết quả đạt được | Mục tiêu chuẩn / Đánh giá |")
        md.append(f"| :--- | :--- | :---: | :--- |")
        md.append(f"| **Phát hiện (Detection)** | **Tỷ lệ phát hiện biển (Recall)** | **{det_success_rate:.2f}%** ({det_success_count}/{total_labeled}) | Phát hiện thành công vùng biển số |")
        if iou_list:
            md.append(f"| | **IoU trung bình (Mean IoU)** | **{avg_iou:.4f}** ({avg_iou*100:.2f}%) | Độ khớp biên bounding box so với nhãn |")
            md.append(f"| | **Độ chính xác IoU @ 0.5** | **{iou_50_rate:.2f}%** ({iou_50_count}/{len(iou_list)}) | Khung bao chuẩn xác theo tiêu chuẩn PASCAL VOC |")
        md.append(f"| **Nhận dạng (Recognition)** | **Độ chính xác toàn biển (Exact Match)** | **{exact_match_acc:.2f}%** ({exact_match_count}/{total_labeled}) | Toàn bộ các ký tự trên biển trùng khớp 100% |")
        md.append(f"| | **Độ chính xác ký tự (Char Accuracy)** | **{avg_char_acc:.2f}%** | Tỷ lệ ký tự đọc đúng trên tổng số ký tự |")
        md.append(f"| | **Tỷ lệ lỗi ký tự (CER)** | **{avg_cer:.4f}** ({avg_cer*100:.2f}%) | Character Error Rate (Càng thấp càng tốt) |")
        md.append(f"")

        # Phân tích theo layout và loại phương tiện
        breakdown_items = []
        if moto_results:
            breakdown_items.append(f"- **Xe máy (Biển 2 dòng vuông):** {len(moto_results)} ảnh, độ chính xác tuyệt đối: **{acc_moto:.2f}%**")
        if car1_results:
            breakdown_items.append(f"- **Ô tô biển 1 dòng (Dạng chữ nhật dài):** {len(car1_results)} ảnh, độ chính xác tuyệt đối: **{acc_car1:.2f}%**")
        if car2_results:
            breakdown_items.append(f"- **Ô tô biển 2 dòng (Dạng vuông):** {len(car2_results)} ảnh, độ chính xác tuyệt đối: **{acc_car2:.2f}%**")
        
        if breakdown_items:
            md.append(f"### Phân tích hiệu năng theo loại phương tiện & kiểu dáng:")
            md.append(f"")
            md.extend(breakdown_items)
            md.append(f"")
    else:
        md.append(f"## 2. ĐÁNH GIÁ KẾT QUẢ NHẬN DẠNG (UNLABELED EVALUATION)")
        md.append(f"")
        md.append(f"> *Ghi chú: Thư mục đầu vào không chứa nhãn Ground Truth trong tên file. Hệ thống thực hiện phát hiện và trích xuất biển số tự động dựa trên mô hình tốt nhất, đồng thời lưu ảnh kết quả trực quan.*")
        md.append(f"")
        md.append(f"- **Tỷ lệ phát hiện biển số thành công:** `{det_success_rate:.2f}%` ({det_success_count}/{total_imgs})")
        md.append(f"")

    # ==============================================================================
    # 3. BẢNG CHI TIẾT KẾT QUẢ TỪNG ẢNH
    # ==============================================================================
    md.append(f"---")
    md.append(f"")
    md.append(f"## 3. CHI TIẾT KẾT QUẢ TỪNG ẢNH (IMAGE-BY-IMAGE RESULTS)")
    md.append(f"")
    md.append(f"| STT | Tên file ảnh | Nhãn thực tế (GT) | Dự đoán (Prediction) | Trạng thái | Độ tin cậy | Độ trễ (ms) |")
    md.append(f"| :---: | :--- | :---: | :---: | :---: | :---: | :---: |")

    for idx, r in enumerate(results, start=1):
        gt_disp = r["gt_display"] if r["has_label"] else "*(Không nhãn)*"
        pred_disp = r["pred_display"] if r["pred_display"] else "*(Không đọc được)*"
        
        if not r["has_label"]:
            status_badge = "⚪ Không nhãn"
        elif r["is_exact_match"]:
            status_badge = "✅ CHÍNH XÁC"
        else:
            status_badge = f"❌ Sai ({r['levenshtein_distance']} ký tự)"

        conf_str = f"{r['det_conf']:.2f}" if r["plate_detected"] else "-"
        time_str = f"{r['time_total_ms']:.1f}"

        md.append(f"| {idx} | `{r['filename']}` | **{gt_disp}** | `{pred_disp}` | {status_badge} | {conf_str} | {time_str} |")

    # ==============================================================================
    # 4. PHÂN TÍCH LỖI VÀ TRƯỜNG HỢP NGOẠI LỆ (ERROR ANALYSIS)
    # ==============================================================================
    mismatches = [r for r in labeled_results if not r["is_exact_match"]]
    if mismatches:
        md.append(f"")
        md.append(f"---")
        md.append(f"")
        md.append(f"## 4. PHÂN TÍCH CÁC TRƯỜNG HỢP NHẬN DẠNG SAI (ERROR ANALYSIS)")
        md.append(f"")
        md.append(f"Có tổng cộng **{len(mismatches)}/{total_labeled}** ảnh gặp sai lệch ký tự. Bảng phân tích chi tiết nguyên nhân:")
        md.append(f"")
        md.append(f"| Tên tệp | Nhãn thực tế | Dự đoán OCR | Lỗi chi tiết & Nhận xét |")
        md.append(f"| :--- | :---: | :---: | :--- |")

        for m in mismatches:
            gt = m["gt_plate"]
            pr = m["pred_plate"]
            comment = []
            if not m["plate_detected"]:
                comment.append("Không phát hiện được vùng biển số (YOLO Miss).")
            else:
                if len(gt) != len(pr):
                    comment.append(f"Sai lệch độ dài ký tự ({len(gt)} vs {len(pr)}).")
                for c_gt, c_pr in zip(gt, pr):
                    if c_gt != c_pr:
                        comment.append(f"Nhầm '{c_gt}' thành '{c_pr}'")
                if len(comment) == 0:
                    comment.append("Khác biệt ký tự.")
            
            md.append(f"| `{m['filename']}` | `{m['gt_display']}` | `{m['pred_display']}` | {'; '.join(comment)} |")

    md.append(f"")
    md.append(f"---")
    md.append(f"")
    md.append(f"## 5. HƯỚNG DẪN TÁI LẬP & TÍCH HỢP HỆ THỐNG")
    md.append(f"")
    md.append(f"Để chạy phân tích cho bất kỳ thư mục ảnh xe nào khác trong tương lai, bạn chỉ cần thực hiện lệnh sau:")
    md.append(f"")
    md.append(f"```bash")
    md.append(f"python batch_analyze.py --input-dir <đường_dẫn_folder_ảnh> --output-dir <thư_mục_kết_quả>")
    md.append(f"```")
    md.append(f"")
    md.append(f"- Toàn bộ ảnh kết quả vẽ khung bao đã được lưu tại: `{output_dir / 'annotated_images'}`")
    md.append(f"- Các ảnh biển số cắt crop phục vụ kiểm tra được lưu tại: `{output_dir / 'crops'}`")
    md.append(f"")

    report_content = "\n".join(md)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    with open(report_file, "w", encoding="utf-8") as f:
        f.write(report_content)

    print(f"[+] Đã tạo báo cáo Markdown thành công tại: {report_file}")
    return report_content


# ==============================================================================
# 6. HÀM MAIN THỰC THI TOÀN BỘ CHƯƠNG TRÌNH
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(description="Chạy phân tích toàn bộ folder ảnh xe và xuất file markdown report.")
    parser.add_argument("--input-dir", type=str, default="example_images", help="Thư mục chứa các ảnh xe cần phân tích")
    parser.add_argument("--output-dir", type=str, default=None, help="Thư mục xuất kết quả (ảnh vẽ bounding box, crop, báo cáo)")
    parser.add_argument("--model", type=str, default="runs/detect/runs/yolov8s/weights/best.pt", help="Đường dẫn trọng số YOLO tốt nhất")
    parser.add_argument("--conf", type=float, default=0.25, help="Ngưỡng tin cậy của YOLO (mặc định 0.25)")
    parser.add_argument("--report-name", type=str, default="evaluation_report.md", help="Tên file markdown báo cáo")

    args = parser.parse_args()

    # Xử lý đường dẫn
    base_dir = Path(__file__).resolve().parent
    input_path = Path(args.input_dir)
    if not input_path.is_absolute():
        input_path = base_dir / input_path

    if not input_path.exists():
        print(f"[!] Lỗi: Thư mục đầu vào không tồn tại: {input_path}")
        sys.exit(1)

    if args.output_dir:
        output_path = Path(args.output_dir)
        if not output_path.is_absolute():
            output_path = base_dir / output_path
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = base_dir / "runs" / f"batch_report_{timestamp}"

    output_path.mkdir(parents=True, exist_ok=True)
    annotated_dir = output_path / "annotated_images"
    crops_dir = output_path / "crops"
    annotated_dir.mkdir(exist_ok=True)
    crops_dir.mkdir(exist_ok=True)

    # Lấy danh sách ảnh hợp lệ
    valid_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
    image_files = sorted([f for f in input_path.iterdir() if f.suffix.lower() in valid_exts])

    if not image_files:
        print(f"[!] Không tìm thấy ảnh hợp lệ nào trong thư mục: {input_path}")
        sys.exit(1)

    print(f"[*] Tìm thấy {len(image_files)} ảnh xe trong thư mục: {input_path}")
    print(f"[*] Thư mục lưu kết quả: {output_path}")

    # Khởi tạo pipeline ALPR
    analyzer = ALPRBatchAnalyzer(
        weights_path=args.model,
        conf_thresh=args.conf
    )

    all_results = []
    print("\n" + "=" * 60)
    print("BẮT ĐẦU QUÁ TRÌNH PHÂN TÍCH TỪNG ẢNH")
    print("=" * 60)

    for i, img_file in enumerate(image_files, start=1):
        print(f"[{i}/{len(image_files)}] Đang xử lý: {img_file.name}...", end=" ", flush=True)
        res = analyzer.process_single_image(img_file)
        
        if res.get("success", False):
            # Lưu ảnh vẽ kết quả
            annotated_file = annotated_dir / f"annotated_{img_file.name}"
            analyzer.render_annotated_image(res, annotated_file)
            
            # Lưu crop biển số
            if res["plate_crop"] is not None and res["plate_crop"].size > 0:
                crop_file = crops_dir / f"crop_{img_file.stem}.jpg"
                cv2.imwrite(str(crop_file), res["plate_crop"])

            # Log ngắn gọn ra console
            status = "KHỚP" if res["is_exact_match"] else ("KHÔNG NHÃN" if not res["has_label"] else f"LỆCH ({res['levenshtein_distance']})")
            print(f"-> Biển: {res['pred_display']} [{status}] ({res['time_total_ms']:.1f}ms)")
        else:
            print("-> LỖI ĐỌC ẢNH!")

        all_results.append(res)

    # Xuất báo cáo Markdown
    report_file = output_path / args.report_name
    generate_markdown_report(
        results=all_results,
        output_dir=output_path,
        report_file=report_file,
        model_name="YOLOv8s Detector (best.pt) + PaddleOCR",
        input_folder_str=str(input_path)
    )

    # Xuất thêm file JSON kết quả thô để dễ tích hợp hệ thống
    json_file = output_path / "results.json"
    
    def to_serializable(obj):
        if isinstance(obj, (np.integer, np.int32, np.int64)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float32, np.float64)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    serializable_results = []
    for r in all_results:
        copy_r = {}
        for k, v in r.items():
            if k in ["plate_crop", "detections"]:
                continue
            if isinstance(v, list):
                copy_r[k] = [to_serializable(x) for x in v]
            else:
                copy_r[k] = to_serializable(v)
        serializable_results.append(copy_r)

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("HOÀN THÀNH TOÀN BỘ QUÁ TRÌNH PHÂN TÍCH!")
    print(f"- File Báo cáo Markdown: {report_file}")
    print(f"- File Kết quả JSON:     {json_file}")
    print(f"- Thư mục ảnh minh họa:  {annotated_dir}")
    print("=" * 60)


if __name__ == "__main__":
    main()
