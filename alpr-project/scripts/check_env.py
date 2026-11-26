"""Kiểm tra môi trường Python, thư viện AI, cấu hình đường dẫn và tệp trọng số."""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alpr.paths import default_dataset_yaml, load_paths, resolve_vnlp_detection_dir


def check_package(import_name: str, label: str = None) -> tuple[bool, str]:
    label = label or import_name
    try:
        mod = importlib.import_module(import_name)
        ver = getattr(mod, "__version__", "OK")
        mod_file = getattr(mod, "__file__", None)
        if mod_file is None and not hasattr(mod, "__path__"):
            return False, f"{label}: module rỗng (__file__=None)"
        return True, f"{label}: {ver}"
    except Exception as exc:
        return False, f"{label}: LỖI ({type(exc).__name__}: {exc})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Kiểm tra môi trường ALPR")
    parser.add_argument("--strict", action="store_true", help="Trả về mã lỗi != 0 nếu thiếu gói bắt buộc")
    args = parser.parse_args()

    print("=" * 64)
    print("KIỂM TRA MÔI TRƯỜNG HỆ THỐNG ALPR")
    print("=" * 64)
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"Project root : {PROJECT_ROOT}")

    required_checks = [
        ("torch", "PyTorch"),
        ("ultralytics", "Ultralytics"),
        ("cv2", "OpenCV"),
        ("numpy", "NumPy"),
        ("pandas", "Pandas"),
        ("yaml", "PyYAML"),
        ("PIL", "Pillow"),
        ("paddle", "PaddlePaddle"),
        ("paddleocr", "PaddleOCR"),
    ]
    optional_checks = [
        ("onnxruntime", "ONNX Runtime"),
        ("matplotlib.pyplot", "Matplotlib"),
        ("tqdm", "tqdm"),
        ("scipy", "SciPy"),
    ]

    missing_required = 0
    print("\n--- Thư viện bắt buộc ---")
    for mod_name, label in required_checks:
        ok, msg = check_package(mod_name, label)
        status = "[OK]" if ok else "[THIEU]"
        print(f"  {status:7s} {msg}")
        if not ok:
            missing_required += 1

    print("\n--- Thư viện mở rộng ---")
    for mod_name, label in optional_checks:
        ok, msg = check_package(mod_name, label)
        status = "[OK]" if ok else "[CANH BAO]"
        print(f"  {status:11s} {msg}")

    try:
        import torch

        cuda_ok = torch.cuda.is_available()
        print(f"\nCUDA available: {cuda_ok}")
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            vram_gb = props.total_memory / (1024**3)
            print(f"GPU device    : {torch.cuda.get_device_name(0)} ({vram_gb:.2f} GB VRAM)")
    except Exception:
        pass

    print("\n--- Cấu hình đường dẫn (config.json / env vars) ---")
    paths = load_paths(verbose=True)
    det_dir = resolve_vnlp_detection_dir(paths["vnlp_root"])
    print(f"vnlp_det_dir : {det_dir}  ({'OK' if det_dir.is_dir() else 'CHUA CO'})")
    data_yaml = default_dataset_yaml(paths)
    print(f"dataset_yaml : {data_yaml or '(Chưa tìm thấy data.yaml)'}")

    weights_dir = PROJECT_ROOT / "weights"
    pts = sorted(weights_dir.glob("*.pt")) if weights_dir.is_dir() else []
    print(f"\n--- Trọng số tại {weights_dir} ({len(pts)} tệp) ---")
    for pt in pts:
        print(f"  - {pt.name} ({pt.stat().st_size / (1024 * 1024):.2f} MB)")

    if args.strict and missing_required > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
