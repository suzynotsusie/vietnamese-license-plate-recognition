#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HỆ THỐNG NHẬN DIỆN BIỂN SỐ XE TRÊN VIDEO TOÀN DIỆN (ALPR VIDEO PIPELINE COMPLETE)
Tích hợp:
  - YOLO (v8/11/26/RT-DETR) phát hiện biển số xe
  - ByteTrack tracking theo dõi đa đối tượng theo cấu hình configs/bytetrack_custom.yaml
  - PaddleOCREngine đa phiên bản (2.x/3.x, lang='en') + 4 biến thể tiền xử lý crop
  - Thuật toán Bầu chọn có trọng số thích ứng (Adaptive Weighted Multi-frame Voting)
  - Chẩn đoán đứt gãy Track ID (Track Fragmentation Analysis) dùng first_box -> last_box
  - Xuất báo cáo CSV & video kết quả
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpr.paths import default_model_path, resolve_project_path
from alpr.plate_format import display, is_valid, normalize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ALPR Video Pipeline Complete")
    parser.add_argument("--video", type=str, required=True, help="Đường dẫn video đầu vào (.mp4, .avi)")
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "video_pipeline_config.json"),
        help="Đường dẫn file cấu hình JSON",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=str(default_model_path("yolov8n.pt")),
        help="Đường dẫn checkpoint (.pt)",
    )
    parser.add_argument(
        "--tracker-cfg",
        type=str,
        default=str(PROJECT_ROOT / "configs" / "bytetrack_custom.yaml"),
        help="Đường dẫn cấu hình ByteTrack",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "video_run"),
        help="Thư mục xuất báo cáo",
    )
    parser.add_argument("--save-video", action="store_true", help="Xuất video kết quả đã gắn nhãn")
    parser.add_argument("--conf", type=float, default=None, help="Ngưỡng tin cậy YOLO (mặc định lấy từ config)")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị tính toán (auto, 0, cuda hoặc cpu)")
    return parser.parse_args()


# ==============================================================================
# 1. THUẬT TOÁN BẦU CHỌN CÓ TRỌNG SỐ THÍCH ỨNG (ADAPTIVE WEIGHTED VOTER)
# ==============================================================================

class AdvancedPlateVoter:
    """Quản lý quan sát theo Track ID, chấm điểm trọng số và phân loại trạng thái."""

    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        thresh = cfg.get("adaptive_voting_thresholds", {})
        self.min_votes = int(thresh.get("multi_frame_min_votes", 3))

        two = thresh.get("two_frame", {})
        self.two_ocr = float(two.get("ocr", 0.85))
        self.two_crop = float(two.get("crop_quality", 0.55))
        self.two_yolo = float(two.get("yolo_confidence", 0.35))

        sf_conf = thresh.get("single_frame_confirmed", {})
        self.sf_conf_ocr = float(sf_conf.get("ocr", 0.95))
        self.sf_conf_crop = float(sf_conf.get("crop_quality", 0.75))
        self.sf_conf_yolo = float(sf_conf.get("yolo_confidence", 0.50))

        sf_prov = thresh.get("single_frame_provisional", {})
        self.sf_prov_ocr = float(sf_prov.get("ocr", 0.95))
        self.sf_prov_crop = float(sf_prov.get("crop_quality", 0.85))
        self.sf_prov_yolo = float(sf_prov.get("yolo_confidence", 0.05))
        self.sf_prov_req_agree = bool(sf_prov.get("requires_variant_agreement", True))

        self.ocr_threshold = float(cfg.get("ocr_confidence_threshold", 0.6))
        self.track_obs: dict[int, list[dict]] = defaultdict(list)

    @staticmethod
    def _obs_weight(ocr_conf: float, crop_q: float, yolo_conf: float, valid_fmt: bool) -> float:
        fmt_bonus = 1.15 if valid_fmt else 0.85
        return ocr_conf * (0.60 + 0.40 * crop_q) * (0.70 + 0.30 * yolo_conf) * fmt_bonus

    def add_observation(
        self,
        track_id: int,
        plate_text: str,
        ocr_conf: float,
        crop_quality: float,
        yolo_conf: float,
        frame_idx: int,
        box: list[int],
        preprocess_agreed: bool = False,
    ) -> None:
        norm = normalize(plate_text)
        if not norm or ocr_conf < self.ocr_threshold:
            return
        valid_fmt = is_valid(norm, "car")
        weight = self._obs_weight(ocr_conf, crop_quality, yolo_conf, valid_fmt)
        self.track_obs[track_id].append(
            {
                "frame": frame_idx,
                "plate": norm,
                "ocr_conf": float(ocr_conf),
                "crop_quality": float(crop_quality),
                "yolo_conf": float(yolo_conf),
                "weight": float(weight),
                "box": list(box),
                "preprocess_agreed": bool(preprocess_agreed),
            }
        )

    def evaluate_track(self, track_id: int) -> dict | None:
        obs = self.track_obs.get(track_id)
        if not obs:
            return None

        # Bầu chọn theo tổng trọng số của từng chuỗi biển số
        plate_scores: dict[str, float] = defaultdict(float)
        plate_groups: dict[str, list[dict]] = defaultdict(list)
        for o in obs:
            plate_scores[o["plate"]] += o["weight"]
            plate_groups[o["plate"]].append(o)

        best_plate = max(plate_scores.keys(), key=lambda p: (plate_scores[p], len(plate_groups[p])))
        matched_obs = plate_groups[best_plate]
        count = len(matched_obs)
        vote_score = plate_scores[best_plate]

        avg_ocr = sum(o["ocr_conf"] for o in matched_obs) / count
        avg_crop_q = sum(o["crop_quality"] for o in matched_obs) / count
        avg_yolo_conf = sum(o["yolo_conf"] for o in matched_obs) / count
        max_yolo_conf = max(o["yolo_conf"] for o in matched_obs)
        prep_agreements = sum(1 for o in matched_obs if o["preprocess_agreed"])

        obs_sorted = sorted(obs, key=lambda o: o["frame"])
        first_f = obs_sorted[0]["frame"]
        last_f = obs_sorted[-1]["frame"]
        all_frames_str = ";".join(str(o["frame"]) for o in obs_sorted)

        if count >= self.min_votes:
            status = "CONFIRMED_MULTI_FRAME"
        elif (
            count == 2
            and avg_ocr >= self.two_ocr
            and avg_crop_q >= self.two_crop
            and max_yolo_conf >= self.two_yolo
        ):
            status = "CONFIRMED_MULTI_FRAME"
        elif (
            count == 1
            and avg_ocr >= self.sf_conf_ocr
            and avg_crop_q >= self.sf_conf_crop
            and max_yolo_conf >= self.sf_conf_yolo
        ):
            status = "CONFIRMED_SINGLE_FRAME"
        elif (
            count == 1
            and avg_ocr >= self.sf_prov_ocr
            and avg_crop_q >= self.sf_prov_crop
            and max_yolo_conf >= self.sf_prov_yolo
            and (not self.sf_prov_req_agree or prep_agreements >= 1)
        ):
            status = "PROVISIONAL_SINGLE_FRAME"
        else:
            status = "UNCONFIRMED"

        return {
            "identity": f"ID {track_id}" if track_id > 0 else f"ID -1, frame {first_f}",
            "track_id": track_id,
            "plate_text": display(best_plate) or best_plate,
            "raw_plate": best_plate,
            "observations": len(obs),
            "matched_observations": count,
            "vote_score": round(vote_score, 4),
            "ocr_average": round(avg_ocr, 4),
            "crop_quality_average": round(avg_crop_q, 4),
            "yolo_confidence_average": round(avg_yolo_conf, 4),
            "preprocess_agreements": prep_agreements,
            "first_frame": first_f,
            "last_frame": last_f,
            "frames": all_frames_str,
            "status": status,
            "first_box": obs_sorted[0]["box"],
            "last_box": obs_sorted[-1]["box"],
        }


# ==============================================================================
# 2. CHẨN ĐOÁN HIỆN TƯỢNG ĐỨT GÃY TRACK ID (TRACK FRAGMENTATION DIAGNOSIS)
# ==============================================================================

def analyze_track_fragmentation(evaluated_tracks: list[dict]) -> list[dict]:
    """Phát hiện các track khác nhau nhưng đọc ra cùng biển số trong khoảng thời gian gần nhau."""
    fragmentations: list[dict] = []
    plate_map: dict[str, list[dict]] = defaultdict(list)
    for t in evaluated_tracks:
        if t["status"].startswith("CONFIRMED") and t["track_id"] > 0:
            plate_map[t["raw_plate"]].append(t)

    for _, tracks in plate_map.items():
        if len(tracks) < 2:
            continue
        tracks_sorted = sorted(tracks, key=lambda x: x["first_frame"])
        for i in range(len(tracks_sorted) - 1):
            t_a = tracks_sorted[i]
            t_b = tracks_sorted[i + 1]
            frame_gap = t_b["first_frame"] - t_a["last_frame"]

            box_a = t_a["last_box"]
            box_b = t_b["first_box"]
            c_a = ((box_a[0] + box_a[2]) / 2.0, (box_a[1] + box_a[3]) / 2.0)
            c_b = ((box_b[0] + box_b[2]) / 2.0, (box_b[1] + box_b[3]) / 2.0)
            center_dist = math.hypot(c_a[0] - c_b[0], c_a[1] - c_b[1])

            fragmentations.append(
                {
                    "plate_text": t_a["plate_text"],
                    "track_id_a": t_a["track_id"],
                    "track_id_b": t_b["track_id"],
                    "closest_frame_a": t_a["last_frame"],
                    "closest_frame_b": t_b["first_frame"],
                    "frame_gap": max(0, frame_gap),
                    "center_distance_px": round(center_dist, 2),
                    "assessment": "POSSIBLE_FRAGMENTATION_REVIEW_VIDEO",
                }
            )
    return fragmentations


# ==============================================================================
# 3. HÀM MAIN THỰC THI TOÀN BỘ PIPELINE
# ==============================================================================

def main() -> int:
    args = parse_args()

    video_path = resolve_project_path(args.video, must_exist=True)
    if not video_path.is_file():
        print(f"[LỖI] Không tìm thấy file video: {video_path}")
        return 1

    model_path = resolve_project_path(args.model, must_exist=True)
    if not model_path.is_file():
        print(f"[LỖI] Không tìm thấy trọng số YOLO: {model_path}")
        return 1

    tracker_path = resolve_project_path(args.tracker_cfg, must_exist=True)
    if not tracker_path.is_file():
        print(f"[LỖI] Không tìm thấy file cấu hình ByteTrack: {tracker_path}")
        return 1

    cfg: dict = {}
    cfg_file = resolve_project_path(args.config, must_exist=True)
    if cfg_file.is_file():
        try:
            full_cfg = json.loads(cfg_file.read_text(encoding="utf-8-sig"))
            cfg = full_cfg.get("configuration", full_cfg)
        except Exception as exc:
            print(f"[CẢNH BÁO] Không đọc được config JSON: {exc}")

    import cv2
    import torch
    from ultralytics import YOLO

    from alpr.ocr_engine import PaddleOCREngine, recognize_plate_crop

    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    use_gpu_ocr = device != "cpu" and torch.cuda.is_available()
    conf_thresh = args.conf if args.conf is not None else float(cfg.get("yolo_confidence", 0.05))
    imgsz = cfg.get("yolo_imgsz", 640)
    max_det = int(cfg.get("yolo_max_detections", 20))
    frame_interval = max(1, int(cfg.get("frame_interval", 1)))
    pad_x_ratio = float(cfg.get("crop_padding_x_ratio", 0.03))
    pad_y_ratio = float(cfg.get("crop_padding_y_ratio", 0.06))

    output_dir = resolve_project_path(args.output_dir, must_exist=False)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("[*] KHỞI CHẠY ALPR VIDEO PIPELINE HOÀN CHỈNH:")
    print(f"    - Video         : {video_path}")
    print(f"    - YOLO Model    : {model_path} (conf={conf_thresh}, imgsz={imgsz})")
    print(f"    - Tracker Config: {tracker_path}")
    print(f"    - Device        : {device}")

    model = YOLO(str(model_path))
    ocr = PaddleOCREngine(lang="en", use_gpu=use_gpu_ocr)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[LỖI] Không thể mở video: {video_path}")
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    out_writer = None
    if args.save_video:
        out_video_path = output_dir / f"result_{video_path.name}"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (width, height))
        print(f"    - Lưu video tại : {out_video_path}")

    voter = AdvancedPlateVoter(cfg)
    detections_log: list[dict] = []
    start_time = time.time()
    frame_idx = 0

    print(f"[*] Bắt đầu xử lý {total_frames if total_frames > 0 else '?'} frames...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if frame_interval > 1 and (frame_idx - 1) % frame_interval != 0:
            if out_writer:
                out_writer.write(frame)
            continue

        results = model.track(
            source=frame,
            conf=conf_thresh,
            imgsz=imgsz,
            max_det=max_det,
            persist=True,
            tracker=str(tracker_path),
            device=device,
            verbose=False,
        )

        boxes = results[0].boxes if results else None
        if boxes is not None and len(boxes) > 0:
            xyxys = boxes.xyxy.int().cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            track_ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [-1] * len(xyxys)

            for tid, box, yolo_c in zip(track_ids, xyxys, confs):
                x1, y1, x2, y2 = box
                pad_x = int((x2 - x1) * pad_x_ratio)
                pad_y = int((y2 - y1) * pad_y_ratio)
                cx1 = max(0, x1 - pad_x)
                cy1 = max(0, y1 - pad_y)
                cx2 = min(width, x2 + pad_x)
                cy2 = min(height, y2 + pad_y)

                crop = frame[cy1:cy2, cx1:cx2]
                if crop.size > 0:
                    ocr_info = recognize_plate_crop(ocr, crop, vehicle="car", try_variants=True, min_conf=0.85)
                    final_text = ocr_info["normalized"]
                    final_score = ocr_info["confidence"]
                    crop_q = ocr_info["crop_quality"]
                    v_results = ocr_info["variant_results"]
                    prep_agreed = (
                        len(v_results) >= 2
                        and bool(final_text)
                        and sum(1 for val in v_results.values() if val == final_text) >= 2
                    )

                    if final_text:
                        voter.add_observation(
                            tid, final_text, final_score, crop_q, yolo_c, frame_idx, box, prep_agreed
                        )

                    detections_log.append(
                        {
                            "frame": frame_idx,
                            "track_id": tid,
                            "yolo_conf": round(yolo_c, 4),
                            "ocr_raw": ocr_info["raw_text"],
                            "ocr_norm": final_text,
                            "ocr_score": round(final_score, 4),
                            "ocr_source": ocr_info["source"],
                            "crop_quality": crop_q,
                            "bbox": [x1, y1, x2, y2],
                        }
                    )

                res_eval = voter.evaluate_track(tid)
                disp_str = res_eval["plate_text"] if res_eval else "DETECTING"
                st = res_eval["status"] if res_eval else "SEARCHING"

                # Xác định mã trạng thái ngắn gọn và màu sắc
                if st == "CONFIRMED_MULTI_FRAME":
                    st_code = "[MF]"
                    box_color = (0, 255, 0)      # Xanh lá cây (Confirmed)
                elif st == "CONFIRMED_SINGLE_FRAME":
                    st_code = "[SF]"
                    box_color = (0, 255, 0)      # Xanh lá cây
                elif "PROVISIONAL" in st:
                    st_code = "[PSF]"
                    box_color = (0, 215, 255)    # Vàng cam (Provisional)
                else:
                    st_code = "[UC]" if res_eval else "[DET]"
                    box_color = (0, 165, 255)    # Cam (Unconfirmed / Detecting)

                # Điểm số hiển thị (trung bình OCR hoặc YOLO confidence)
                if res_eval and res_eval.get("ocr_average", 0) > 0:
                    score_val = res_eval["ocr_average"]
                elif final_score > 0:
                    score_val = final_score
                else:
                    score_val = yolo_c

                # Chuỗi nhãn đầy đủ: ID:<track_id> <biển số> [<trạng thái>] <điểm số>
                # Ví dụ: "ID:4 99C-012.34 [MF] 0.86"
                label_text = f"ID:{tid} {disp_str} {st_code} {score_val:.2f}"

                # 1. Vẽ khung viền bao quanh biển số
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                # 2. Vẽ badge nền đặc (filled rectangle) phía trên viền biển số
                font = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.55
                font_thick = 2
                (tw, th), baseline = cv2.getTextSize(label_text, font, font_scale, font_thick)

                badge_h = th + baseline + 6
                badge_w = tw + 8

                if y1 - badge_h >= 0:
                    bx1 = x1
                    by1 = y1 - badge_h
                    bx2 = x1 + badge_w
                    by2 = y1
                    ty = by2 - baseline - 2
                else:
                    bx1 = x1
                    by1 = y2
                    bx2 = x1 + badge_w
                    by2 = y2 + badge_h
                    ty = by2 - baseline - 2

                # Vẽ nền badge cùng màu với viền
                cv2.rectangle(frame, (bx1, by1), (bx2, by2), box_color, cv2.FILLED)
                # Chữ màu đen sắc nét bên trong badge nền đặc
                cv2.putText(
                    frame,
                    label_text,
                    (bx1 + 4, ty),
                    font,
                    font_scale,
                    (0, 0, 0),
                    font_thick,
                    cv2.LINE_AA,
                )

        # 3. Vẽ thanh trạng thái trên cùng: CPU/GPU | YOLO imgsz=(w, h) | Proc FPS=...
        elapsed_now = time.time() - start_time
        proc_fps = frame_idx / elapsed_now if elapsed_now > 0 else 0.0
        dev_display = "CPU" if str(device).lower() == "cpu" else f"GPU:{device}"
        if isinstance(imgsz, (list, tuple)):
            imgsz_display = f"({imgsz[0]}, {imgsz[1]})"
        else:
            imgsz_display = f"({imgsz}, {imgsz})"

        banner_text = f"{dev_display} | YOLO imgsz={imgsz_display} | Proc FPS={proc_fps:.2f}"
        
        # Viền đen dày để chữ vàng nổi bật trên mọi cảnh nền
        cv2.putText(frame, banner_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        # Chữ vàng sáng chuẩn màu
        cv2.putText(frame, banner_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

        if out_writer:
            out_writer.write(frame)

        if frame_idx % 100 == 0 or (total_frames > 0 and frame_idx == total_frames):
            pct = f" ({(frame_idx / total_frames) * 100:.1f}%)" if total_frames > 0 else ""
            print(f"  -> Đã xử lý {frame_idx}/{total_frames or '?'} frames{pct}")

    cap.release()
    if out_writer:
        out_writer.release()

    total_time = time.time() - start_time
    avg_fps = frame_idx / total_time if total_time > 0 else 0.0
    print(f"\n[OK] Xử lý xong {frame_idx} frames trong {total_time:.2f}s ({avg_fps:.2f} FPS).")

    # ==============================================================================
    # 4. XUẤT CÁC TỆP BÁO CÁO
    # ==============================================================================
    all_tracks_evaluated = []
    for tid in sorted(voter.track_obs.keys()):
        ev = voter.evaluate_track(tid)
        if ev:
            all_tracks_evaluated.append(ev)

    csv_plate = output_dir / "plate_results.csv"
    with csv_plate.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "identity",
                "track_id",
                "plate_text",
                "observations",
                "vote_score",
                "ocr_average",
                "crop_quality_average",
                "yolo_confidence_average",
                "preprocess_agreements",
                "first_frame",
                "last_frame",
                "frames",
                "status",
            ]
        )
        for t in all_tracks_evaluated:
            writer.writerow(
                [
                    t["identity"],
                    t["track_id"],
                    t["plate_text"],
                    t["observations"],
                    t["vote_score"],
                    t["ocr_average"],
                    t["crop_quality_average"],
                    t["yolo_confidence_average"],
                    t["preprocess_agreements"],
                    t["first_frame"],
                    t["last_frame"],
                    t["frames"],
                    t["status"],
                ]
            )
    print(f"[OK] Đã lưu: {csv_plate}")

    frags = analyze_track_fragmentation(all_tracks_evaluated)
    csv_frag = output_dir / "track_fragmentation.csv"
    with csv_frag.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "plate_text",
                "track_id_a",
                "track_id_b",
                "closest_frame_a",
                "closest_frame_b",
                "frame_gap",
                "center_distance_px",
                "assessment",
            ]
        )
        for fg in frags:
            writer.writerow(
                [
                    fg["plate_text"],
                    fg["track_id_a"],
                    fg["track_id_b"],
                    fg["closest_frame_a"],
                    fg["closest_frame_b"],
                    fg["frame_gap"],
                    fg["center_distance_px"],
                    fg["assessment"],
                ]
            )
    print(f"[OK] Đã lưu: {csv_frag}")

    csv_log = output_dir / "detections_log.csv"
    with csv_log.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["frame", "track_id", "yolo_conf", "ocr_raw", "ocr_norm", "ocr_score", "ocr_source", "crop_quality", "bbox"]
        )
        for dl in detections_log:
            writer.writerow(
                [
                    dl["frame"],
                    dl["track_id"],
                    dl["yolo_conf"],
                    dl["ocr_raw"],
                    dl["ocr_norm"],
                    dl["ocr_score"],
                    dl["ocr_source"],
                    dl["crop_quality"],
                    ";".join(map(str, dl["bbox"])),
                ]
            )
    print(f"[OK] Đã lưu: {csv_log}")

    confirmed_multi = sum(1 for t in all_tracks_evaluated if t["status"] == "CONFIRMED_MULTI_FRAME")
    confirmed_single = sum(1 for t in all_tracks_evaluated if t["status"] == "CONFIRMED_SINGLE_FRAME")
    prov_cnt = sum(1 for t in all_tracks_evaluated if t["status"] == "PROVISIONAL_SINGLE_FRAME")
    unconfirmed_cnt = sum(1 for t in all_tracks_evaluated if t["status"] == "UNCONFIRMED")

    txt_sum = output_dir / "video_run_summary.txt"
    with txt_sum.open("w", encoding="utf-8") as f:
        f.write("LICENSE PLATE VIDEO PROCESSING - RUN SUMMARY\n")
        f.write(f"Input video: {video_path.name}\n")
        f.write(f"Total frames read: {frame_idx}\n")
        f.write(f"Processing seconds: {total_time:.3f}\n")
        f.write(f"Average processed FPS: {avg_fps:.4f}\n\n")
        f.write("Adaptive voting status counts:\n")
        f.write(f"CONFIRMED_MULTI_FRAME: {confirmed_multi}\n")
        f.write(f"CONFIRMED_SINGLE_FRAME: {confirmed_single}\n")
        f.write(f"PROVISIONAL_SINGLE_FRAME: {prov_cnt}\n")
        f.write(f"UNCONFIRMED: {unconfirmed_cnt}\n")
    print(f"[OK] Đã lưu: {txt_sum}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
