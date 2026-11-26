"""Tạo bộ dữ liệu YOLO hoàn chỉnh (chống rò rỉ biển số - Zero-Leakage) từ thư mục VNLP gốc.

Quy trình thực hiện:
  1. Quét thư mục VNLP gốc (one_row, two_rows, tùy chọn two_rows_label_xe_may).
  2. Áp dụng bảng hiệu đính nhãn (data/labels/label_fixes.csv nếu có).
  3. Loại bỏ ảnh lỗi/xoay dọc làm lệch bbox (H > W) hoặc bbox nằm ngoài ảnh.
  4. Gom nhóm theo biển số chuẩn hóa (và gộp thêm cặp ảnh trùng nếu bật --use-duplicates)
     bằng Union-Find trước khi chia Train/Val/Test -> bảo đảm rò rỉ biển số = 0.
  5. Xuất bộ YOLO (1 class hoặc 2 class) kèm data.yaml, dùng hardlink cùng ổ hoặc copy khác ổ.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpr.paths import load_paths, resolve_vnlp_detection_dir
from alpr.plate_format import normalize

VNLP_FILENAME_RE = re.compile(r"^(\d+)_(\d+)_([01])_([A-Za-z0-9]+)_(\d+)_(\d+)_(\d+)_(\d+)$")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

FOLDER_META = {
    "one_row": ("car", "1_row"),
    "two_rows": ("car", "2_row"),
    "two_rows_label_xe_may": ("moto", "2_row"),
}


class UnionFind:
    """Cấu trúc gộp nhóm để khóa chặt cả cụm biển số + ảnh trùng về cùng một split."""

    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def load_label_fixes(fixes_csv: Path) -> dict[str, dict]:
    """Đọc bảng hiệu đính nhãn biển số (nếu tồn tại)."""
    fixes: dict[str, dict] = {}
    if not fixes_csv.is_file():
        return fixes
    with fixes_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rel = row.get("rel_path", "").strip().replace("\\", "/")
            if rel:
                fixes[rel] = row
    return fixes


def read_image_size_exif_aware(img_path: Path) -> tuple[int, int] | None:
    """Đọc kích thước (W, H) theo EXIF từ header mà không giải mã pixel ảnh."""
    try:
        with Image.open(img_path) as im:
            w, h = im.size
            try:
                exif = im.getexif()
                if exif and exif.get(274) in (5, 6, 7, 8):
                    return h, w
            except Exception:
                pass
            return w, h
    except Exception:
        return None


def scan_vnlp_samples(
    det_dir: Path,
    vehicle_scope: str,
    fixes: dict[str, dict],
    filter_portrait: bool = True,
) -> tuple[list[dict], Counter]:
    """Quét và kiểm tra toàn bộ ảnh hợp lệ từ thư mục detection VNLP."""
    folders = ["one_row", "two_rows"]
    if vehicle_scope == "all":
        folders.append("two_rows_label_xe_may")

    samples: list[dict] = []
    stats: Counter = Counter()

    for folder_name in folders:
        fdir = det_dir / folder_name
        if not fdir.is_dir():
            print(f"[CẢNH BÁO] Không tìm thấy thư mục: {fdir}")
            continue

        vehicle, layout = FOLDER_META[folder_name]
        entries = sorted(
            (e for e in os.scandir(fdir) if e.is_file() and Path(e.name).suffix.lower() in IMAGE_EXTS),
            key=lambda e: e.name,
        )
        for entry in entries:
            stats["scanned"] += 1
            img_path = Path(entry.path)
            stem = img_path.stem
            m = VNLP_FILENAME_RE.match(stem)
            if not m:
                stats["invalid_filename"] += 1
                continue

            _, _, _, raw_plate, sx1, sy1, sx2, sy2 = m.groups()
            x1, y1, x2, y2 = int(sx1), int(sy1), int(sx2), int(sy2)
            xmin, xmax = min(x1, x2), max(x1, x2)
            ymin, ymax = min(y1, y2), max(y1, y2)

            size = read_image_size_exif_aware(img_path)
            if size is None:
                stats["corrupt_image"] += 1
                continue
            w, h = size

            if filter_portrait and h > w:
                stats["portrait_rotated_filtered"] += 1
                continue

            # Chuẩn hóa và kẹp nhẹ tọa độ vào khung ảnh
            xmin_c = max(0, min(w - 1, xmin))
            ymin_c = max(0, min(h - 1, ymin))
            xmax_c = max(0, min(w, xmax))
            ymax_c = max(0, min(h, ymax))
            bw, bh = xmax_c - xmin_c, ymax_c - ymin_c
            if bw <= 2 or bh <= 2:
                stats["invalid_bbox"] += 1
                continue

            rel_path = f"/detection/{folder_name}/{entry.name}"
            fix_row = fixes.get(rel_path)
            plate = normalize(fix_row["fixed_label"]) if (fix_row and fix_row.get("fixed_label")) else normalize(raw_plate)
            group_key = plate if plate else f"UNREADABLE_{stem}"

            samples.append(
                {
                    "src_path": img_path,
                    "rel_path": rel_path,
                    "filename": entry.name,
                    "stem": stem,
                    "folder": folder_name,
                    "vehicle": vehicle,
                    "layout": layout,
                    "plate": plate,
                    "group": group_key,
                    "w": w,
                    "h": h,
                    "xc": round((xmin_c + xmax_c) / (2.0 * w), 6),
                    "yc": round((ymin_c + ymax_c) / (2.0 * h), 6),
                    "bw": round(bw / float(w), 6),
                    "bh": round(bh / float(h), 6),
                }
            )
            stats["valid"] += 1

    return samples, stats


def assign_zero_leakage_splits(
    samples: list[dict],
    train_ratio: float,
    val_ratio: float,
    seed: int,
    duplicates_csv: Path | None = None,
) -> dict[str, int]:
    """Gán split theo thành phần liên thông (biển số + cặp ảnh trùng) để không rò rỉ dữ liệu."""
    groups = sorted({s["group"] for s in samples})
    uf = UnionFind(groups)

    # Nếu có báo cáo cặp ảnh trùng (duplicates.csv), gộp 2 nhóm biển số đó vào cùng cụm
    if duplicates_csv and duplicates_csv.is_file():
        rel_to_group = {s["rel_path"]: s["group"] for s in samples}
        with duplicates_csv.open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                ga = rel_to_group.get(row.get("a", "").strip())
                gb = rel_to_group.get(row.get("b", "").strip())
                if ga and gb:
                    uf.union(ga, gb)

    comp_samples: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        root = uf.find(s["group"])
        s["component"] = root
        comp_samples[root].append(s)

    components = sorted(comp_samples.keys())
    rng = random.Random(seed)
    rng.shuffle(components)

    total = len(samples)
    target_train = int(round(total * train_ratio))
    target_val = int(round(total * val_ratio))

    counts = {"train": 0, "val": 0, "test": 0}
    for comp in components:
        items = comp_samples[comp]
        if counts["train"] < target_train:
            split = "train"
        elif counts["val"] < target_val:
            split = "val"
        else:
            split = "test"
        for item in items:
            item["split"] = split
        counts[split] += len(items)

    return counts


def link_or_copy(src: Path, dst: Path, mode: str) -> str:
    """Liên kết cứng nếu cùng ổ đĩa (auto/hardlink), ngược lại sao chép an toàn."""
    if dst.exists():
        dst.unlink()
    if mode in ("auto", "hardlink"):
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            if mode == "hardlink":
                raise
    shutil.copy2(src, dst)
    return "copy"


def class_id_for(sample: dict, num_classes: int) -> int:
    if num_classes == 1:
        return 0
    if sample["vehicle"] == "moto":
        return 2
    return 0 if sample["layout"] == "1_row" else 1


def export_yolo_dataset(
    samples: list[dict],
    output_dir: Path,
    num_classes: int,
    vehicle_scope: str,
    link_mode: str,
    overwrite: bool,
) -> None:
    """Xuất cấu trúc YOLO images/{train,val,test}, labels/{train,val,test} và data.yaml."""
    if overwrite and output_dir.exists():
        for sub in ("images", "labels"):
            sub_dir = output_dir / sub
            if sub_dir.exists():
                shutil.rmtree(sub_dir)

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    transfer_counts: Counter = Counter()
    for s in samples:
        split = s["split"]
        dst_img = output_dir / "images" / split / s["filename"]
        dst_lbl = output_dir / "labels" / split / f"{s['stem']}.txt"

        used = link_or_copy(s["src_path"], dst_img, link_mode)
        transfer_counts[used] += 1

        cls_id = class_id_for(s, num_classes)
        dst_lbl.write_text(
            f"{cls_id} {s['xc']:.6f} {s['yc']:.6f} {s['bw']:.6f} {s['bh']:.6f}\n",
            encoding="utf-8",
        )

    if num_classes == 1:
        names_block = "names:\n  0: license_plate\n"
    elif vehicle_scope == "all":
        names_block = "names:\n  0: car_plate_long\n  1: car_plate_square\n  2: moto_plate\n"
    else:
        names_block = "names:\n  0: car_plate_long\n  1: car_plate_square\n"

    yaml_text = (
        f"path: {output_dir.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        + names_block
    )
    (output_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")

    # Lưu manifest sạch đi kèm dataset
    manifest_path = output_dir / "clean_manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rel_path", "split", "vehicle", "layout", "plate", "class_id", "w", "h"])
        for s in samples:
            writer.writerow(
                [
                    s["rel_path"],
                    s["split"],
                    s["vehicle"],
                    s["layout"],
                    s["plate"],
                    class_id_for(s, num_classes),
                    s["w"],
                    s["h"],
                ]
            )

    print(f"[+] Đã xuất {len(samples):,} ảnh vào: {output_dir} ({dict(transfer_counts)})")
    print(f"[+] Đã tạo tệp cấu hình: {output_dir / 'data.yaml'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chuẩn bị dataset YOLO Zero-Leakage từ VNLP gốc")
    parser.add_argument("--vnlp-root", type=str, default="", help="Đường dẫn thư mục VNLP gốc")
    parser.add_argument("--output-dir", type=str, default="", help="Thư mục xuất dataset YOLO")
    parser.add_argument("--vehicle", choices=["car", "all"], default="car", help="Phạm vi phương tiện")
    parser.add_argument("--num-classes", type=int, choices=[1, 2], default=1, help="Số lớp detector (1 hoặc 2)")
    parser.add_argument("--train-ratio", type=float, default=0.80, help="Tỷ lệ tập train")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Tỷ lệ tập val")
    parser.add_argument("--seed", type=int, default=42, help="Seed chia ngẫu nhiên theo nhóm")
    parser.add_argument("--link-mode", choices=["auto", "copy", "hardlink"], default="auto", help="Cách chuyển ảnh")
    parser.add_argument("--keep-portrait", action="store_true", help="Giữ lại ảnh dọc H > W (mặc định lọc bỏ)")
    parser.add_argument("--no-duplicates", action="store_true", help="Không dùng reports/duplicates.csv khi gộp nhóm")
    parser.add_argument("--overwrite", action="store_true", help="Xóa images/labels cũ trong output-dir trước khi tạo")
    parser.add_argument("--dry-run", action="store_true", help="Chỉ quét, chia tập và kiểm tra rò rỉ, không ghi tệp ảnh")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = load_paths(verbose=False)

    vnlp_root = Path(args.vnlp_root) if args.vnlp_root else paths["vnlp_root"]
    det_dir = resolve_vnlp_detection_dir(vnlp_root)
    if not det_dir.is_dir():
        print(f"[LỖI] Không tìm thấy thư mục detection của VNLP tại: {det_dir}")
        return 1

    output_dir = Path(args.output_dir) if args.output_dir else (paths["datasets_dir"] / "vnlp_det")
    fixes_csv = PROJECT_ROOT / "data" / "labels" / "label_fixes.csv"
    dups_csv = None if args.no_duplicates else (PROJECT_ROOT / "reports" / "duplicates.csv")

    print("=" * 64)
    print("CHUẨN BỊ DATASET YOLO TỪ VNLP GỐC (ZERO-LEAKAGE)")
    print("=" * 64)
    print(f"VNLP detection : {det_dir}")
    print(f"Vehicle scope  : {args.vehicle} | Classes: {args.num_classes}")
    print(f"Label fixes    : {fixes_csv if fixes_csv.is_file() else '(không dùng)'}")
    print(f"Output dir     : {output_dir} {'[DRY-RUN]' if args.dry_run else ''}")

    fixes = load_label_fixes(fixes_csv)
    samples, scan_stats = scan_vnlp_samples(
        det_dir=det_dir,
        vehicle_scope=args.vehicle,
        fixes=fixes,
        filter_portrait=not args.keep_portrait,
    )
    print("\n--- Thống kê quét VNLP ---")
    for k, v in sorted(scan_stats.items()):
        print(f"  {k:28s}: {v:,}")

    if not samples:
        print("[LỖI] Không có mẫu hợp lệ nào để xuất.")
        return 1

    split_counts = assign_zero_leakage_splits(
        samples=samples,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
        duplicates_csv=dups_csv,
    )

    # Kiểm chứng rò rỉ biển số = 0
    split_plates: dict[str, set[str]] = defaultdict(set)
    for s in samples:
        if s["plate"]:
            split_plates[s["split"]].add(s["plate"])
    tv = len(split_plates["train"] & split_plates["val"])
    tt = len(split_plates["train"] & split_plates["test"])
    vt = len(split_plates["val"] & split_plates["test"])

    print("\n--- Kết quả chia tập ---")
    print(f"  train: {split_counts['train']:,} | val: {split_counts['val']:,} | test: {split_counts['test']:,}")
    print(f"  Rò rỉ biển số: train∩val={tv}, train∩test={tt}, val∩test={vt}")
    if tv + tt + vt > 0:
        print("[LỖI] Vẫn phát hiện rò rỉ biển số giữa các tập!")
        return 1

    if args.dry_run:
        print("\n[OK] Hoàn tất chạy thử (--dry-run), không ghi tệp ra đĩa.")
        return 0

    export_yolo_dataset(
        samples=samples,
        output_dir=output_dir,
        num_classes=args.num_classes,
        vehicle_scope=args.vehicle,
        link_mode=args.link_mode,
        overwrite=args.overwrite,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
