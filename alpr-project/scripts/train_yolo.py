"""Huấn luyện mô hình phát hiện biển số xe (YOLOv8, YOLO11, YOLO26, RT-DETR).

Hỗ trợ tự động tìm ``data.yaml`` từ cấu hình dự án (``data/VNLP_detection/data.yaml`` hoặc
``datasets_dir/vnlp_det/data.yaml``), tùy chọn CPU/CUDA, resume từ checkpoint và ``--dry-run``.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpr.paths import default_dataset_yaml, load_paths, resolve_project_path


def parse_args(default_model: str = "yolov8n.pt", default_name: str = "yolov8n") -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình phát hiện biển số ALPR")
    parser.add_argument("--model", type=str, default=default_model, help="Trọng số khởi tạo (.pt) hoặc cấu hình mô hình")
    parser.add_argument("--data", type=str, default="", help="Đường dẫn tệp data.yaml (tự động tìm nếu bỏ trống)")
    parser.add_argument("--epochs", type=int, default=100, help="Số epoch huấn luyện")
    parser.add_argument("--imgsz", type=int, default=640, help="Kích thước ảnh đầu vào")
    parser.add_argument("--batch", type=int, default=8, help="Kích thước batch (hoặc -1 cho AutoBatch)")
    parser.add_argument("--device", type=str, default="auto", help="Thiết bị tính toán (auto, 0, cpu)")
    parser.add_argument("--workers", type=int, default=2, help="Số luồng nạp dữ liệu")
    parser.add_argument("--patience", type=int, default=20, help="Số epoch chờ early stopping")
    parser.add_argument("--project", type=str, default=str(PROJECT_ROOT / "runs" / "detect"), help="Thư mục lưu kết quả")
    parser.add_argument("--name", type=str, default=default_name, help="Tên phiên huấn luyện")
    parser.add_argument("--resume", action="store_true", help="Huấn luyện tiếp từ checkpoint --model")
    parser.add_argument("--no-plots", action="store_true", help="Tắt vẽ biểu đồ cuối quá trình train")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ kiểm tra cấu hình và dataset, không huấn luyện")
    return parser.parse_args()


def resolve_data_yaml(raw_data: str) -> Path:
    if raw_data:
        cand = resolve_project_path(raw_data, must_exist=True)
        if cand.is_file():
            return cand
        raise FileNotFoundError(f"Không tìm thấy tệp data.yaml: {cand}")
    paths = load_paths(verbose=False)
    auto_yaml = default_dataset_yaml(paths)
    if auto_yaml is not None:
        return auto_yaml
    raise FileNotFoundError(
        "Không tìm thấy data.yaml (đã kiểm tra data/VNLP_detection/data.yaml và datasets_dir/vnlp_det/data.yaml). "
        "Hãy chạy scripts/prepare_dataset.py trước."
    )


def run_training(args: argparse.Namespace) -> int:
    data_yaml = resolve_data_yaml(args.data)

    import torch

    cuda_ok = torch.cuda.is_available()
    device = ("0" if cuda_ok else "cpu") if args.device == "auto" else args.device

    print("=" * 64)
    print("CẤU HÌNH HUẤN LUYỆN MÔ HÌNH PHÁT HIỆN BIỂN SỐ")
    print("=" * 64)
    print(f"Model      : {args.model}")
    print(f"Data YAML  : {data_yaml}")
    print(f"Epochs     : {args.epochs} | ImgSz: {args.imgsz} | Batch: {args.batch}")
    print(f"Device     : {device} (CUDA available: {cuda_ok})")
    if cuda_ok:
        print(f"GPU        : {torch.cuda.get_device_name(0)}")
    print(f"Output dir : {Path(args.project) / args.name}")

    if args.dry_run:
        print("\n[OK] Kiểm tra cấu hình và data.yaml hợp lệ (--dry-run).")
        return 0

    from ultralytics import RTDETR, YOLO

    model_str = str(args.model)
    model_path = resolve_project_path(model_str, must_exist=True)
    load_target = str(model_path) if model_path.is_file() else model_str

    model_cls = RTDETR if "rtdetr" in Path(load_target).stem.lower() else YOLO
    print(f"\n[*] Khởi tạo {model_cls.__name__} từ: {load_target}")
    model = model_cls(load_target)

    start_time = time.time()
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        patience=args.patience,
        project=str(resolve_project_path(args.project, must_exist=False)),
        name=args.name,
        resume=args.resume,
        save=True,
        plots=not args.no_plots,
        pretrained=True,
    )
    elapsed_hours = (time.time() - start_time) / 3600.0
    print(f"\n[OK] Huấn luyện hoàn tất sau {elapsed_hours:.2f} giờ.")
    return 0


def main() -> int:
    return run_training(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
