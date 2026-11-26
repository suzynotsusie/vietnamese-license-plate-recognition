"""Đường dẫn dữ liệu của project.

Project (mã nguồn, notebook) và dữ liệu nằm ở hai ổ khác nhau:
  D:\\vietnamese-license-plate-recognition\\alpr-project   <- project
  E:\\vietnamese-license-plate-recognition\\VNLP           <- dữ liệu gốc (không chép sang D)

Thứ tự ưu tiên khi tìm đường dẫn:
  1. Biến môi trường VNLP_ROOT, DATASETS_DIR
  2. Tệp config.json ở thư mục gốc project (mỗi máy tự tạo, không đưa lên Git)
  3. Tệp config.example.json (mặc định của nhóm)
"""
import json
import os
import sys
from pathlib import Path
from typing import Optional, Union

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PROJECT_ROOT.parent
KEYS = ("vnlp_root", "datasets_dir")


def configure_utf8_stdio() -> None:
    """Đảm bảo stdout/stderr hỗ trợ xuất tiếng Việt UTF-8 trên Windows console/pipe."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


configure_utf8_stdio()


def load_paths(verbose: bool = True) -> dict:
    """Nạp đường dẫn dữ liệu từ env vars hoặc config.json (hỗ trợ cả config ở root repo)."""
    cfg = {}
    candidates = (
        PROJECT_ROOT / "config.example.json",
        REPO_ROOT / "config.json",
        PROJECT_ROOT / "config.json",
    )
    for f in candidates:
        if f.exists():
            cfg.update(json.loads(f.read_text(encoding="utf-8-sig")))
    for k in KEYS:
        if os.environ.get(k.upper()):
            cfg[k] = os.environ[k.upper()]
    paths = {}
    for k in KEYS:
        p = Path(cfg[k])
        paths[k] = p if p.is_absolute() else (PROJECT_ROOT / p).resolve()
    paths["project_root"] = PROJECT_ROOT
    if verbose:
        for k, v in paths.items():
            status = "(OK)" if v.exists() else "(CHUA CO)"
            print(f"{k:13s}: {v}  {status}")
    if not paths["vnlp_root"].exists():
        print("\nKhông tìm thấy dữ liệu VNLP. Tạo config.json (chép từ config.example.json) và sửa vnlp_root.")
    return paths


def resolve_vnlp_detection_dir(vnlp_root: Optional[Union[str, Path]] = None) -> Path:
    """Tìm thư mục chứa one_row / two_rows / two_rows_label_xe_may từ vnlp_root."""
    if vnlp_root is None:
        base = load_paths(verbose=False)["vnlp_root"]
    else:
        base = Path(vnlp_root).expanduser().resolve()
    if (base / "detection" / "one_row").is_dir():
        return base / "detection"
    if (base / "one_row").is_dir():
        return base
    return base / "detection"


def resolve_project_path(raw_path: Union[str, Path], must_exist: bool = False) -> Path:
    """Giải quyết đường dẫn: ưu tiên CWD/tuyệt đối, nếu chưa có thì thử tính từ PROJECT_ROOT."""
    p = Path(raw_path).expanduser()
    if p.is_absolute():
        return p
    cwd_p = (Path.cwd() / p).resolve()
    if cwd_p.exists() or not must_exist:
        if cwd_p.exists():
            return cwd_p
    proj_p = (PROJECT_ROOT / p).resolve()
    if proj_p.exists():
        return proj_p
    return cwd_p if not must_exist else proj_p


def default_model_path(prefer: str = "yolov8n.pt") -> Path:
    """Tìm tệp trọng số YOLO mặc định trong alpr-project/weights/."""
    weights_dir = PROJECT_ROOT / "weights"
    for name in (prefer, "yolov8n.pt", "yolov8s.pt", "bestyolo11s.pt", "bestyolo26s.pt", "bestrtdetr.pt"):
        candidate = weights_dir / name
        if candidate.is_file():
            return candidate
    return weights_dir / prefer


def default_dataset_yaml(paths: Optional[dict] = None) -> Optional[Path]:
    """Tìm tệp data.yaml sẵn có (ưu tiên data/VNLP_detection rồi đến datasets_dir/vnlp_det)."""
    if paths is None:
        paths = load_paths(verbose=False)
    candidates = [
        PROJECT_ROOT / "data" / "VNLP_detection" / "data.yaml",
        Path(paths["datasets_dir"]) / "vnlp_det" / "data.yaml",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None
