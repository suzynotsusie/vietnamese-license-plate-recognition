"""Wrapper huấn luyện YOLOv8s (chuyển tiếp tham số sang train_yolo.py)."""
from __future__ import annotations

import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from train_yolo import parse_args, run_training


def main() -> int:
    args = parse_args(default_model="yolov8s.pt", default_name="yolov8s")
    return run_training(args)


if __name__ == "__main__":
    raise SystemExit(main())
