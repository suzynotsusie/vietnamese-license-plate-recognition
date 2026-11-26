"""Đánh giá và so sánh các checkpoint phát hiện biển số (.pt) trên tập test/val."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpr.paths import default_dataset_yaml, load_paths, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Đánh giá các mô hình detection trong weights/")
    parser.add_argument("--data", type=str, default="", help="Đường dẫn tới data.yaml (mặc định tự tìm)")
    parser.add_argument("--split", choices=["val", "test"], default="test", help="Tập dùng để đánh giá")
    parser.add_argument("--models", nargs="*", default=[], help="Danh sách đường dẫn .pt cần đánh giá (mặc định toàn bộ weights/*.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào")
    parser.add_argument("--batch", type=int, default=16, help="Kích thước batch đánh giá")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị (auto, 0, cpu)")
    parser.add_argument(
        "--output-csv",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "detector_benchmark_check.csv"),
        help="Tệp CSV lưu kết quả tổng hợp",
    )
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra checkpoint và data.yaml, không chạy val()")
    return parser.parse_args()


def _resolve_models(raw_models: list[str]) -> list[Path]:
    if raw_models:
        resolved = []
        for m in raw_models:
            p = resolve_project_path(m, must_exist=True)
            if not p.is_file():
                raise FileNotFoundError(f"Không tìm thấy checkpoint: {p}")
            resolved.append(p)
        return resolved
    weights_dir = PROJECT_ROOT / "weights"
    pts = sorted(weights_dir.glob("*.pt"))
    if not pts:
        raise FileNotFoundError(f"Không tìm thấy tệp .pt nào trong {weights_dir}")
    return pts


def main() -> int:
    args = parse_args()
    paths = load_paths(verbose=False)
    data_yaml = resolve_project_path(args.data, must_exist=True) if args.data else default_dataset_yaml(paths)
    if data_yaml is None or not data_yaml.is_file():
        print("[LỖI] Không tìm thấy tệp data.yaml để đánh giá.")
        return 1

    models = _resolve_models(args.models)

    import torch

    cuda_ok = torch.cuda.is_available()
    device = ("0" if cuda_ok else "cpu") if args.device == "auto" else args.device

    print("=" * 64)
    print("ĐÁNH GIÁ BENCHMARK CÁC MÔ HÌNH PHÁT HIỆN BIỂN SỐ")
    print("=" * 64)
    print(f"Data YAML : {data_yaml} (split={args.split})")
    print(f"Device    : {device} (CUDA: {cuda_ok})")
    print("Checkpoints:")
    for m in models:
        print(f"  - {m.name} ({m.stat().st_size / (1024 * 1024):.2f} MB)")

    if args.dry_run:
        print("\n[OK] Kiểm tra checkpoint và cấu hình hợp lệ (--dry-run).")
        return 0

    from ultralytics import RTDETR, YOLO

    rows = []
    for m_path in models:
        cls = RTDETR if "rtdetr" in m_path.stem.lower() else YOLO
        print(f"\n[*] Đang đánh giá: {m_path.name} ...")
        model = cls(str(m_path))
        params = sum(p.numel() for p in model.model.parameters())
        metrics = model.val(
            data=str(data_yaml),
            split=args.split,
            imgsz=args.imgsz,
            batch=args.batch,
            device=device,
            plots=False,
            save_json=False,
            verbose=False,
        )
        res = metrics.results_dict
        speed = getattr(metrics, "speed", {})
        row = {
            "model": m_path.stem,
            "checkpoint_mb": round(m_path.stat().st_size / (1024 * 1024), 2),
            "parameters": int(params),
            "precision": round(float(res.get("metrics/precision(B)", 0.0)), 6),
            "recall": round(float(res.get("metrics/recall(B)", 0.0)), 6),
            "map50": round(float(res.get("metrics/mAP50(B)", 0.0)), 6),
            "map50_95": round(float(res.get("metrics/mAP50-95(B)", 0.0)), 6),
            "inference_ms": round(float(speed.get("inference", 0.0)), 3),
        }
        rows.append(row)
        print(
            f"  Precision={row['precision']:.4f} | Recall={row['recall']:.4f} | "
            f"mAP50={row['map50']:.4f} | mAP50-95={row['map50_95']:.4f} | Infer={row['inference_ms']:.2f} ms"
        )

    out_csv = resolve_project_path(args.output_csv, must_exist=False)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    out_json = out_csv.with_suffix(".json")
    out_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[OK] Đã lưu kết quả đánh giá tại: {out_csv} và {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
