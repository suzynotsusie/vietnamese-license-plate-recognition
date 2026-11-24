#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE TRÊN VIDEO TOÀN DIỆN (ALPR VIDEO PIPELINE COMPLETE)
Tích hợp:
  - YOLOv8 (hoặc RT-DETR/YOLO11) phát hiện biển số
  - ByteTrack tracking theo dõi đa đối tượng với cấu hình tối ưu
  - Bộ tiền xử lý thích ứng đa biến thể (Adaptive Preprocessing: CLAHE, Bilateral, Gamma, Sharpen)
  - PaddleOCR nhận dạng ký tự
  - Thuật toán Bầu chọn thích ứng đa khung hình (Adaptive Multi-frame Voting)
  - Tự động chẩn đoán đứt gãy Track ID (Track Fragmentation Analysis)
  - Xuất báo cáo chuẩn: plate_results.csv, track_fragmentation.csv, detections_log.csv, run_summary.txt, result.mp4
"""

import os
import sys
import time
import json
import math
import argparse
from pathlib import Path
from collections import defaultdict, Counter
import cv2
import numpy as np
import torch
from ultralytics import YOLO
from paddleocr import PaddleOCR

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from alpr.plate_format import normalize, display, plate_format


def parse_args():
    parser = argparse.ArgumentParser(description="ALPR Video Pipeline Complete")
    parser.add_argument("--video", type=str, required=True, help="Đường dẫn video đầu vào (.mp4, .avi)")
    parser.add_argument("--config", type=str, default=str(PROJECT_ROOT / "configs" / "video_pipeline_config.json"),
                        help="Đường dẫn file cấu hình JSON")
    parser.add_argument("--model", type=str, default=str(PROJECT_ROOT / "weights" / "yolov8n.pt"),
                        help="Đường dẫn checkpoint (.pt)")
    parser.add_argument("--tracker-cfg", type=str, default=str(PROJECT_ROOT / "configs" / "bytetrack_custom.yaml"),
                        help="Đường dẫn cấu hình ByteTrack")
    parser.add_argument("--output-dir", type=str, default=str(PROJECT_ROOT / "reports"),
                        help="Thư mục xuất báo cáo")
    parser.add_argument("--save-video", action="store_true", help="Có render video kết quả hay không")
    parser.add_argument("--conf", type=float, default=0.05, help="Ngưỡng tin cậy YOLO")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Thiết bị tính toán (cuda hoặc cpu)")
    return parser.parse_args()


# ==============================================================================
# 1. BỘ TIỀN XỬ LÝ ẢNH & TÍNH CHẤT LƯỢNG CROP (CROP QUALITY HEURISTIC)
# ==============================================================================

def compute_crop_quality(crop: np.ndarray) -> float:
    """Tính điểm chất lượng vùng cắt (0.0 đến 1.0) dựa trên độ tương phản & độ nét."""
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
    # Độ sắc nét qua phương sai toán tử Laplacian
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharpness_score = min(1.0, lap_var / 500.0)
    # Độ tương phản RMS
    contrast = gray.std()
    contrast_score = min(1.0, contrast / 60.0)
    # Kích thước tối thiểu
    h, w = gray.shape[:2]
    size_score = min(1.0, (w * h) / (120.0 * 60.0))
    return round(float(0.4 * sharpness_score + 0.4 * contrast_score + 0.2 * size_score), 4)


def preprocess_plate_variants(crop: np.ndarray):
    """Tạo các biến thể tiền xử lý để OCR thử nghiệm khi ảnh mờ/lóa."""
    variants = {"original": crop}
    if crop is None or crop.size == 0:
        return variants
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # 1. CLAHE + Bilateral + Resize 2x + Sharpen
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    c_img = clahe.apply(gray)
    denoised = cv2.bilateralFilter(c_img, 7, 50, 50)
    resized = cv2.resize(denoised, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(resized, -1, kernel)
    variants["clahe_denoise_resize2x_sharpen"] = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)
    return variants


# ==============================================================================
# 2. THUẬT TOÁN BẦU CHỌN THÍCH ỨNG ĐA KHUNG HÌNH (ADAPTIVE MULTI-FRAME VOTER)
# ==============================================================================

class AdvancedPlateVoter:
    """Quản lý các quan sát theo Track ID, tính toán bầu chọn và phân loại trạng thái."""
    def __init__(self, cfg=None):
        cfg = cfg or {}
        thresh = cfg.get("adaptive_voting_thresholds", {})
        self.min_votes = thresh.get("multi_frame_min_votes", 3)
        self.two_frame_ocr = thresh.get("two_frame", {}).get("ocr", 0.85)
        self.single_frame_ocr = thresh.get("single_frame_confirmed", {}).get("ocr", 0.95)
        self.ocr_threshold = cfg.get("ocr_confidence_threshold", 0.6)

        # Lưu trữ lịch sử quan sát: track_id -> list of observation dict
        self.track_obs = defaultdict(list)

    def add_observation(self, track_id: int, plate_text: str, ocr_conf: float,
                        crop_quality: float, yolo_conf: float, frame_idx: int,
                        box: list, preprocess_agreed: bool = False):
        norm = normalize(plate_text)
        if not norm or ocr_conf < self.ocr_threshold:
            return

        self.track_obs[track_id].append({
            "frame": frame_idx,
            "plate": norm,
            "ocr_conf": ocr_conf,
            "crop_quality": crop_quality,
            "yolo_conf": yolo_conf,
            "box": box,
            "preprocess_agreed": preprocess_agreed
        })

    def evaluate_track(self, track_id: int):
        obs = self.track_obs[track_id]
        if not obs:
            return None

        # Gom nhóm theo chuỗi biển số xuất hiện
        counter = Counter([o["plate"] for o in obs])
        best_plate, count = counter.most_common(1)[0]
        matched_obs = [o for o in obs if o["plate"] == best_plate]

        avg_ocr = sum(o["ocr_conf"] for o in matched_obs) / len(matched_obs)
        avg_crop_q = sum(o["crop_quality"] for o in matched_obs) / len(matched_obs)
        avg_yolo_conf = sum(o["yolo_conf"] for o in matched_obs) / len(matched_obs)
        prep_agreements = sum(1 for o in matched_obs if o["preprocess_agreed"])

        first_f = min(o["frame"] for o in obs)
        last_f = max(o["frame"] for o in obs)
        all_frames_str = ";".join(str(o["frame"]) for o in obs)
        vote_score = count * avg_ocr * 0.95

        # Phân loại trạng thái
        if count >= self.min_votes:
            status = "CONFIRMED_MULTI_FRAME"
        elif count == 2 and avg_ocr >= self.two_frame_ocr:
            status = "CONFIRMED_MULTI_FRAME"
        elif count == 1 and avg_ocr >= self.single_frame_ocr and avg_crop_q >= 0.75:
            status = "PROVISIONAL_SINGLE_FRAME"
        else:
            status = "UNCONFIRMED"

        return {
            "identity": f"ID {track_id}" if track_id > 0 else f"ID -1, frame {first_f}",
            "track_id": track_id,
            "plate_text": display(best_plate) or best_plate,
            "raw_plate": best_plate,
            "observations": len(obs),
            "vote_score": round(vote_score, 4),
            "ocr_average": round(avg_ocr, 4),
            "crop_quality_average": round(avg_crop_q, 4),
            "yolo_confidence_average": round(avg_yolo_conf, 4),
            "preprocess_agreements": prep_agreements,
            "first_frame": first_f,
            "last_frame": last_f,
            "frames": all_frames_str,
            "status": status,
            "last_box": obs[-1]["box"]
        }


# ==============================================================================
# 3. CHẨN ĐOÁN HIỆN TƯỢNG ĐỨT GÃY TRACK ID (TRACK FRAGMENTATION DIAGNOSIS)
# ==============================================================================

def analyze_track_fragmentation(evaluated_tracks: list) -> list:
    """Phát hiện các track khác nhau nhưng đọc ra cùng biển số trong khoảng thời gian gần nhau."""
    fragmentations = []
    # Gom các track đã CONFIRMED theo raw_plate
    plate_map = defaultdict(list)
    for t in evaluated_tracks:
        if t["status"] == "CONFIRMED_MULTI_FRAME" and t["track_id"] > 0:
            plate_map[t["raw_plate"]].append(t)

    for plate, tracks in plate_map.items():
        if len(tracks) >= 2:
            tracks_sorted = sorted(tracks, key=lambda x: x["first_frame"])
            for i in range(len(tracks_sorted) - 1):
                t_a = tracks_sorted[i]
                t_b = tracks_sorted[i + 1]
                frame_gap = t_b["first_frame"] - t_a["last_frame"]

                # Tính khoảng cách tâm BBox giữa khung hình cuối của A và khung hình đầu của B
                box_a = t_a["last_box"]
                box_b = t_b["last_box"]
                c_a = ((box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0)
                c_b = ((box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0)
                center_dist = math.sqrt((c_a[0] - c_b[0])**2 + (c_a[1] - c_b[1])**2)

                fragmentations.append({
                    "plate_text": t_a["plate_text"],
                    "track_id_a": t_a["track_id"],
                    "track_id_b": t_b["track_id"],
                    "closest_frame_a": t_a["last_frame"],
                    "closest_frame_b": t_b["first_frame"],
                    "frame_gap": max(0, frame_gap),
                    "center_distance_px": round(center_dist, 2),
                    "assessment": "POSSIBLE_FRAGMENTATION_REVIEW_VIDEO"
                })
    return fragmentations


# ==============================================================================
# 4. HÀM MAIN THỰC THI TOÀN BỘ PIPELINE
# ==============================================================================

def main():
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        print(f"[LỖI] Không tìm thấy file video: {video_path}")
        return

    # Đọc cấu hình JSON nếu có
    cfg = {}
    cfg_file = Path(args.config)
    if cfg_file.exists():
        try:
            with open(cfg_file, "r", encoding="utf-8") as f:
                full_cfg = json.load(f)
                cfg = full_cfg.get("configuration", full_cfg)
        except Exception as e:
            print(f"[CẢNH BÁO] Không đọc được config JSON: {e}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] KHỞI CHẠY ALPR VIDEO PIPELINE HOÀN CHỈNH:")
    print(f"    - Video: {video_path}")
    print(f"    - YOLO Model: {args.model}")
    print(f"    - Tracker Config: {args.tracker_cfg}")
    print(f"    - Device: {args.device.upper()}")

    # Khởi tạo mô hình
    model = YOLO(args.model)
    ocr = PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False
    )

    cap = cv2.VideoCapture(str(video_path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    out_writer = None
    if args.save_video:
        out_video_path = output_dir / f"result_{video_path.name}"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        print(f"    - Lưu video kết quả tại: {out_video_path}")

    voter = AdvancedPlateVoter(cfg)
    detections_log = []
    start_time = time.time()
    frame_idx = 0

    print(f"[*] Bắt đầu xử lý {total_frames} frames...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # YOLO Tracking qua ByteTrack
        results = model.track(
            source=frame,
            conf=args.conf,
            persist=True,
            tracker=args.tracker_cfg,
            device=args.device,
            verbose=False
        )

        boxes = results[0].boxes
        if boxes is not None:
            xyxys = boxes.xyxy.int().cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [-1] * len(xyxys)

            for tid, box, yolo_c in zip(track_ids, xyxys, confs):
                x1, y1, x2, y2 = box
                # Padding theo cấu hình
                pad_x = int((x2 - x1) * cfg.get("crop_padding_x_ratio", 0.03))
                pad_y = int((y2 - y1) * cfg.get("crop_padding_y_ratio", 0.06))
                cx1 = max(0, x1 - pad_x)
                cy1 = max(0, y1 - pad_y)
                cx2 = min(width, x2 + pad_x)
                cy2 = min(height, y2 + pad_y)

                crop = frame[cy1:cy2, cx1:cx2]
                if crop.size > 0:
                    crop_q = compute_crop_quality(crop)
                    variants = preprocess_plate_variants(crop)

                    # 1. Chạy OCR trên ảnh gốc
                    res_orig = ocr.ocr(variants["original"], cls=False)
                    text_orig, score_orig = "", 0.0
                    if res_orig and res_orig[0]:
                        lines = [l[1][0] for l in res_orig[0]]
                        scores = [l[1][1] for l in res_orig[0]]
                        text_orig = "".join(lines)
                        score_orig = sum(scores) / len(scores)

                    final_text = text_orig
                    final_score = score_orig
                    prep_agreed = False

                    # 2. Nếu điểm OCR chưa đủ cao, thử bộ lọc clahe_denoise_sharpen
                    if final_score < 0.85 and "clahe_denoise_resize2x_sharpen" in variants:
                        res_p = ocr.ocr(variants["clahe_denoise_resize2x_sharpen"], cls=False)
                        if res_p and res_p[0]:
                            lines_p = [l[1][0] for l in res_p[0]]
                            scores_p = [l[1][1] for l in res_p[0]]
                            text_p = "".join(lines_p)
                            score_p = sum(scores_p) / len(scores_p)
                            if normalize(text_p) == normalize(text_orig):
                                prep_agreed = True
                            if score_p > final_score:
                                final_text = text_p
                                final_score = score_p

                    if final_text:
                        voter.add_observation(tid, final_text, final_score, crop_q, yolo_c, frame_idx, box, prep_agreed)

                    detections_log.append({
                        "frame": frame_idx,
                        "track_id": tid,
                        "yolo_conf": round(yolo_c, 4),
                        "ocr_raw": final_text,
                        "ocr_score": round(final_score, 4),
                        "crop_quality": crop_q,
                        "bbox": [x1, y1, x2, y2]
                    })

                # Trực quan hóa lên video
                res_eval = voter.evaluate_track(tid)
                disp_str = res_eval["plate_text"] if res_eval else "DETECTING"
                st = res_eval["status"] if res_eval else "SEARCHING"
                color = (0, 255, 0) if "CONFIRMED" in st else (0, 165, 255)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                tag = f"ID:{tid} | {disp_str}"
                cv2.putText(frame, tag, (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        if out_writer:
            out_writer.write(frame)

        if frame_idx % 100 == 0 or frame_idx == total_frames:
            print(f"  -> Đã xử lý {frame_idx}/{total_frames} frames ({(frame_idx/total_frames)*100:.1f}%)")

    cap.release()
    if out_writer:
        out_writer.release()

    total_time = time.time() - start_time
    avg_fps = frame_idx / total_time if total_time > 0 else 0

    print(f"\n[OK] Xử lý xong {frame_idx} frames trong {total_time:.2f}s ({avg_fps:.2f} FPS).")

    # ==============================================================================
    # 5. XUẤT CÁC TỆP BÁO CÁO TOÀN DIỆN
    # ==============================================================================
    all_tracks_evaluated = []
    for tid in sorted(voter.track_obs.keys()):
        ev = voter.evaluate_track(tid)
        if ev:
            all_tracks_evaluated.append(ev)

    # 1. plate_results.csv
    csv_plate = output_dir / "plate_results.csv"
    with open(csv_plate, "w", encoding="utf-8") as f:
        f.write("identity,track_id,plate_text,observations,vote_score,ocr_average,crop_quality_average,yolo_confidence_average,preprocess_agreements,first_frame,last_frame,frames,status\n")
        for t in all_tracks_evaluated:
            f.write(f'"{t["identity"]}",{t["track_id"]},{t["plate_text"]},{t["observations"]},{t["vote_score"]},{t["ocr_average"]},{t["crop_quality_average"]},{t["yolo_confidence_average"]},{t["preprocess_agreements"]},{t["first_frame"]},{t["last_frame"]},{t["frames"]},{t["status"]}\n')
    print(f"[OK] Đã lưu: {csv_plate}")

    # 2. track_fragmentation.csv
    frags = analyze_track_fragmentation(all_tracks_evaluated)
    csv_frag = output_dir / "track_fragmentation.csv"
    with open(csv_frag, "w", encoding="utf-8") as f:
        f.write("plate_text,track_id_a,track_id_b,closest_frame_a,closest_frame_b,frame_gap,center_distance_px,assessment\n")
        for fg in frags:
            f.write(f'{fg["plate_text"]},{fg["track_id_a"]},{fg["track_id_b"]},{fg["closest_frame_a"]},{fg["closest_frame_b"]},{fg["frame_gap"]},{fg["center_distance_px"]},{fg["assessment"]}\n')
    print(f"[OK] Đã lưu: {csv_frag}")

    # 3. detections_log.csv
    csv_log = output_dir / "detections_log.csv"
    with open(csv_log, "w", encoding="utf-8") as f:
        f.write("frame,track_id,yolo_conf,ocr_raw,ocr_score,crop_quality,bbox\n")
        for dl in detections_log:
            bbox_str = ";".join(map(str, dl["bbox"]))
            f.write(f'{dl["frame"]},{dl["track_id"]},{dl["yolo_conf"]},{dl["ocr_raw"]},{dl["ocr_score"]},{dl["crop_quality"]},{bbox_str}\n')
    print(f"[OK] Đã lưu: {csv_log}")

    # 4. run_summary.txt
    confirmed_cnt = sum(1 for t in all_tracks_evaluated if t["status"] == "CONFIRMED_MULTI_FRAME")
    unconfirmed_cnt = sum(1 for t in all_tracks_evaluated if t["status"] == "UNCONFIRMED")
    prov_cnt = sum(1 for t in all_tracks_evaluated if t["status"] == "PROVISIONAL_SINGLE_FRAME")

    txt_sum = output_dir / "video_run_summary.txt"
    with open(txt_sum, "w", encoding="utf-8") as f:
        f.write("LICENSE PLATE VIDEO PROCESSING - RUN SUMMARY\n")
        f.write(f"Input video: {video_path.name}\n")
        f.write(f"Total frames read: {frame_idx}\n")
        f.write(f"Processing seconds: {total_time:.3f}\n")
        f.write(f"Average processed FPS: {avg_fps:.4f}\n\n")
        f.write(f"Adaptive voting status counts:\n")
        f.write(f"CONFIRMED_MULTI_FRAME: {confirmed_cnt}\n")
        f.write(f"UNCONFIRMED: {unconfirmed_cnt}\n")
        f.write(f"PROVISIONAL_SINGLE_FRAME: {prov_cnt}\n")
    print(f"[OK] Đã lưu: {txt_sum}")


if __name__ == "__main__":
    main()
