"""Kiểm tra tính toàn vẹn của dataset VNLP gốc và/hoặc dataset YOLO đã tạo."""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpr.paths import default_dataset_yaml, load_paths, resolve_vnlp_detection_dir
from alpr.plate_format import normalize

VNLP_FILENAME_RE = re.compile(r"^(\d+)_(\d+)_([01])_([A-Za-z0-9]+)_(\d+)_(\d+)_(\d+)_(\d+)$")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def check_raw_vnlp(vnlp_root: Path) -> bool:
    """Kiểm tra cấu trúc và số lượng ảnh trong thư mục VNLP gốc."""
    det_dir = resolve_vnlp_detection_dir(vnlp_root)
    print("\n" + "=" * 64)
    print(f"KIỂM TRA DATASET VNLP GỐC: {det_dir}")
    print("=" * 64)
    if not det_dir.is_dir():
        print(f"[LỖI] Không tìm thấy thư mục detection tại: {det_dir}")
        return False

    folders = [
        ("one_row", "list_one_row.txt"),
        ("two_rows", "list_two_row.txt"),
        ("two_rows_label_xe_may", "list_two_rows_label_xe_may.txt"),
    ]
    total_imgs = 0
    invalid_names = 0
    ok = True
    for folder_name, list_name in folders:
        fdir = det_dir / folder_name
        if not fdir.is_dir():
            print(f"  [THIEU] {fdir}")
            ok = False
            continue
        imgs = [e.name for e in os.scandir(fdir) if e.is_file() and Path(e.name).suffix.lower() in IMAGE_EXTS]
        bad = sum(1 for name in imgs if not VNLP_FILENAME_RE.match(Path(name).stem))
        total_imgs += len(imgs)
        invalid_names += bad

        list_file = det_dir / list_name
        list_count = None
        if list_file.is_file():
            with list_file.open("r", encoding="utf-8", errors="ignore") as f:
                list_count = sum(1 for line in f if line.strip())
        list_info = f" | {list_name}: {list_count:,}" if list_count is not None else ""
        print(f"  [OK] {folder_name:23s}: {len(imgs):6,d} ảnh (sai định dạng tên: {bad}){list_info}")

    print(f"  Tổng số ảnh VNLP gốc: {total_imgs:,} (sai tên: {invalid_names})")
    return ok and total_imgs > 0


def check_yolo_dataset(data_yaml_path: Path, check_coords: bool = True) -> bool:
    """Kiểm tra bộ dữ liệu YOLO (train/val/test, nhãn, bbox hợp lệ, rò rỉ biển số)."""
    print("\n" + "=" * 64)
    print(f"KIỂM TRA DATASET YOLO: {data_yaml_path}")
    print("=" * 64)
    if not data_yaml_path.is_file():
        print(f"[LỖI] Không tìm thấy tệp {data_yaml_path}")
        return False

    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8-sig")) or {}
    base_path = Path(cfg.get("path", "."))
    if not base_path.is_absolute():
        base_path = (data_yaml_path.parent / base_path).resolve()

    names = cfg.get("names", {})
    num_classes = len(names) if isinstance(names, (dict, list)) else int(cfg.get("nc", 1))
    print(f"Base dir : {base_path}")
    print(f"Classes  : {num_classes} -> {names}")

    split_plates: dict[str, set[str]] = defaultdict(set)
    has_error = False

    for split in ("train", "val", "test"):
        rel = cfg.get(split)
        if not rel:
            continue
        img_dir = (base_path / rel).resolve()
        lbl_dir = (base_path / str(rel).replace("images", "labels", 1)).resolve()
        if not img_dir.is_dir():
            print(f"  [{split.upper():5s}] THIẾU thư mục ảnh: {img_dir}")
            has_error = True
            continue

        imgs = [e for e in os.scandir(img_dir) if e.is_file() and Path(e.name).suffix.lower() in IMAGE_EXTS]
        missing_lbl = 0
        empty_lbl = 0
        bad_bbox = 0
        class_counts: dict[int, int] = defaultdict(int)

        for entry in imgs:
            stem = Path(entry.name).stem
            m = VNLP_FILENAME_RE.match(stem)
            if m:
                split_plates[split].add(normalize(m.group(4)))

            lbl_path = lbl_dir / f"{stem}.txt"
            if not lbl_path.is_file():
                missing_lbl += 1
                continue
            lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
            if not lines:
                empty_lbl += 1
                continue
            if check_coords:
                for ln in lines:
                    parts = ln.split()
                    if len(parts) < 5:
                        bad_bbox += 1
                        continue
                    try:
                        cls_id = int(float(parts[0]))
                        xc, yc, w, h = map(float, parts[1:5])
                    except ValueError:
                        bad_bbox += 1
                        continue
                    class_counts[cls_id] += 1
                    if not (0 <= cls_id < num_classes and 0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                        bad_bbox += 1

        if missing_lbl or bad_bbox:
            has_error = True
        cls_str = ", ".join(f"cls{k}={v:,}" for k, v in sorted(class_counts.items()))
        print(
            f"  [{split.upper():5s}] ảnh: {len(imgs):6,d} | thiếu nhãn: {missing_lbl} | "
            f"nhãn rỗng: {empty_lbl} | bbox lỗi: {bad_bbox} | {cls_str}"
        )

    # Kiểm tra rò rỉ biển số giữa các tập
    splits_present = [s for s in ("train", "val", "test") if s in split_plates]
    leak_total = 0
    if len(splits_present) >= 2:
        print("\n--- Kiểm tra rò rỉ biển số (Zero-Leakage) ---")
        for i in range(len(splits_present)):
            for j in range(i + 1, len(splits_present)):
                s1, s2 = splits_present[i], splits_present[j]
                inter = split_plates[s1] & split_plates[s2]
                leak_total += len(inter)
                print(f"  {s1:5s} ∩ {s2:5s}: {len(inter)} biển số trùng")
        if leak_total > 0:
            print("  [CẢNH BÁO] Phát hiện rò rỉ biển số giữa các tập. Nên chạy scripts/prepare_dataset.py để chia lại.")

    return not has_error


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra dữ liệu VNLP gốc và bộ dữ liệu YOLO")
    parser.add_argument("--vnlp-root", type=str, default="", help="Thư mục VNLP gốc (chứa detection/one_row,...)")
    parser.add_argument("--data", type=str, default="", help="Đường dẫn tới data.yaml của bộ YOLO")
    parser.add_argument("--skip-raw", action="store_true", help="Bỏ qua kiểm tra thư mục VNLP gốc")
    parser.add_argument("--skip-yolo", action="store_true", help="Bỏ qua kiểm tra dataset YOLO")
    args = parser.parse_args()

    paths = load_paths(verbose=False)
    ok = True

    if not args.skip_raw:
        vnlp_root = Path(args.vnlp_root) if args.vnlp_root else paths["vnlp_root"]
        ok = check_raw_vnlp(vnlp_root) and ok

    if not args.skip_yolo:
        data_yaml = Path(args.data) if args.data else default_dataset_yaml(paths)
        if data_yaml is None:
            print("\n[THÔNG BÁO] Chưa tìm thấy dataset YOLO. Chạy scripts/prepare_dataset.py để tạo.")
        else:
            ok = check_yolo_dataset(data_yaml) and ok

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
