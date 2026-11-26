"""Tiện ích OCR và hậu xử lý biển số xe Việt Nam dùng chung cho ảnh và video.

Hỗ trợ cả PaddleOCR 2.x (.ocr(img, cls=False)) và PaddleOCR 3.x (.predict(img)),
luôn ép ngôn ngữ nhận diện ``lang='en'`` để tránh nhận nhầm ký tự Hoa.
"""
from __future__ import annotations

import inspect
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from alpr.plate_format import display, is_valid, normalize, plate_format

_DIGIT_AMBIGUOUS = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "T": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "b": "6",
    "B": "8",
}

_LETTER_AMBIGUOUS = {
    "0": "D",
    "8": "B",
    "5": "S",
    "1": "T",
    "4": "A",
    "6": "G",
    "2": "Z",
}

_NOISE_TOKENS = {"VN", "VIE", "VIETNAM"}


def _box_metrics(box: Any) -> Tuple[float, float, float]:
    """Trả về (avg_x, avg_y, height) của polygon/bbox OCR."""
    if box is None:
        return 0.0, 0.0, 10.0
    arr = np.asarray(box, dtype=float)
    if arr.ndim == 2 and arr.shape[0] >= 4:
        avg_x = float(arr[:, 0].mean())
        avg_y = float(arr[:, 1].mean())
        height = float(max(1.0, arr[:, 1].max() - arr[:, 1].min()))
        return avg_x, avg_y, height
    if arr.ndim == 1 and arr.size >= 4:
        avg_x = float((arr[0] + arr[2]) / 2.0)
        avg_y = float((arr[1] + arr[3]) / 2.0)
        height = float(max(1.0, abs(arr[3] - arr[1])))
        return avg_x, avg_y, height
    return 0.0, 0.0, 10.0


def sort_ocr_lines(ocr_lines: Sequence[Tuple[Any, str, float]]) -> List[Tuple[Any, str, float]]:
    """Sắp xếp các dòng OCR theo không gian (trên -> dưới, trái -> phải trong cùng hàng)."""
    if not ocr_lines:
        return []
    enriched = []
    heights = []
    for box, text, conf in ocr_lines:
        ax, ay, h = _box_metrics(box)
        enriched.append((ay, ax, h, (box, text, conf)))
        heights.append(h)
    median_h = float(np.median(heights)) if heights else 10.0
    row_tol = max(6.0, 0.45 * median_h)

    enriched.sort(key=lambda item: item[0])
    rows: List[List[Tuple[float, float, Tuple[Any, str, float]]]] = []
    for ay, ax, _, orig in enriched:
        if not rows or abs(ay - rows[-1][0][0]) > row_tol:
            rows.append([(ay, ax, orig)])
        else:
            rows[-1].append((ay, ax, orig))

    ordered: List[Tuple[Any, str, float]] = []
    for row in rows:
        row.sort(key=lambda item: item[1])
        ordered.extend(item[2] for item in row)
    return ordered


def _to_digits(chars: List[str], indices: Sequence[int]) -> List[str]:
    out = list(chars)
    for idx in indices:
        if 0 <= idx < len(out):
            out[idx] = _DIGIT_AMBIGUOUS.get(out[idx], out[idx])
    return out


def _to_letter(chars: List[str], idx: int) -> List[str]:
    out = list(chars)
    if 0 <= idx < len(out):
        out[idx] = _LETTER_AMBIGUOUS.get(out[idx], out[idx])
    return out


def disambiguate_plate_text(raw_joined: str, vehicle: str = "car") -> str:
    """Sửa nhầm lẫn ký tự thường gặp dựa trên cấu trúc biển số Việt Nam."""
    joined = normalize(raw_joined)
    if not joined:
        return ""
    if is_valid(joined, vehicle) or (vehicle == "all" and plate_format(joined) is not None):
        return joined

    chars = _to_digits(list(joined), [0, 1])
    chars = _to_letter(chars, 2)
    n = len(chars)

    if n < 7:
        return "".join(chars)

    # Thử cả 2 giả thuyết cho ký tự thứ 4 (số hoặc chữ) rồi ưu tiên mẫu hợp lệ
    candidates: List[str] = []
    # Giả thuyết A: seri 1 chữ (vd: 30A12345 hoặc 30A1234) -> từ index 3 trở đi là số
    cand_a = "".join(_to_digits(chars, range(3, n)))
    candidates.append(cand_a)

    # Giả thuyết B: seri 2 ký tự (xe LD/ngoại giao/người đặc biệt hoặc xe máy) -> từ index 4 trở đi là số
    if n >= 8:
        cand_b = "".join(_to_digits(_to_letter(chars, 3), range(4, n)))
        candidates.append(cand_b)
        # Giả thuyết C (xe máy): ký tự 3 là chữ, ký tự 4 có thể là chữ hoặc số
        cand_c = "".join(_to_digits(chars, [i for i in range(4, n)]))
        candidates.append(cand_c)

    for cand in candidates:
        if is_valid(cand, vehicle):
            return cand
    for cand in candidates:
        if plate_format(cand) is not None:
            return cand
    return cand_a


def postprocess_plate_text(
    ocr_lines: Sequence[Tuple[Any, str, float]],
    vehicle: str = "car",
) -> Tuple[str, float, str]:
    """Ghép dòng OCR theo thứ tự không gian, khử nhiễu và tính độ tin cậy trung bình.

    Returns:
        (normalized_plate, avg_confidence, raw_joined)
    """
    ordered = sort_ocr_lines(ocr_lines)
    raw_parts: List[str] = []
    confs: List[float] = []
    for _, text, conf in ordered:
        norm = normalize(text)
        if not norm or norm in _NOISE_TOKENS:
            continue
        raw_parts.append(norm)
        confs.append(float(conf))

    raw_joined = "".join(raw_parts)
    if not raw_joined:
        return "", 0.0, ""
    avg_conf = float(sum(confs) / len(confs)) if confs else 0.0
    fixed = disambiguate_plate_text(raw_joined, vehicle=vehicle)
    return fixed, avg_conf, raw_joined


def compute_crop_quality(crop_bgr: np.ndarray) -> float:
    """Ước lượng chất lượng ảnh cắt biển số trong thang [0.0, 1.0] từ độ nét và tương phản."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    h, w = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast = float(gray.std())
    sharp_score = min(1.0, lap_var / 350.0)
    contrast_score = min(1.0, contrast / 65.0)
    size_score = min(1.0, min(w / 90.0, h / 28.0))
    return round(0.5 * sharp_score + 0.3 * contrast_score + 0.2 * size_score, 4)


def preprocess_plate_variants(crop_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Tạo tối đa 4 biến thể tiền xử lý cho ảnh biển số mờ, ngược sáng hoặc kích thước nhỏ."""
    variants: dict[str, np.ndarray] = {}
    if crop_bgr is None or crop_bgr.size == 0:
        return variants
    variants["original"] = crop_bgr

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    c_img = clahe.apply(gray)
    denoised = cv2.bilateralFilter(c_img, 7, 50, 50)
    resized = cv2.resize(denoised, (0, 0), fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32)
    sharpened = cv2.filter2D(resized, -1, kernel)
    variants["clahe_denoise_resize2x_sharpen"] = cv2.cvtColor(sharpened, cv2.COLOR_GRAY2BGR)

    _, otsu = cv2.threshold(resized, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants["otsu_threshold_resize2x"] = cv2.cvtColor(otsu, cv2.COLOR_GRAY2BGR)

    adaptive = cv2.adaptiveThreshold(
        resized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 19, 9
    )
    variants["adaptive_threshold"] = cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)
    return variants


class PaddleOCREngine:
    """Bộ bọc thống nhất cho PaddleOCR 2.x và 3.x với ngôn ngữ mặc định ``lang='en'``."""

    def __init__(self, lang: str = "en", use_gpu: bool = False):
        from paddleocr import PaddleOCR  # import trễ để --help chạy nhanh

        sig = inspect.signature(PaddleOCR.__init__)
        params = set(sig.parameters.keys())
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        self.is_v3 = "use_textline_orientation" in params or "use_doc_orientation_classify" in params

        kwargs: dict[str, Any] = {"lang": lang}
        if self.is_v3:
            for k, v in (
                ("use_doc_orientation_classify", False),
                ("use_doc_unwarping", False),
                ("use_textline_orientation", False),
            ):
                if k in params or accepts_kwargs:
                    kwargs[k] = v
        else:
            for k, v in (
                ("use_angle_cls", False),
                ("show_log", False),
                ("enable_mkldnn", False),
                ("use_gpu", use_gpu),
            ):
                if k in params or accepts_kwargs:
                    kwargs[k] = v

        self._ocr = PaddleOCR(**kwargs)
        self._has_predict = hasattr(self._ocr, "predict") and self.is_v3

    def read_lines(self, image_bgr: np.ndarray) -> List[Tuple[Any, str, float]]:
        """Đọc văn bản từ ảnh BGR, trả về danh sách ``[(box, text, score), ...]``."""
        if image_bgr is None or image_bgr.size == 0:
            return []
        lines: List[Tuple[Any, str, float]] = []

        if self._has_predict:
            results = self._ocr.predict(image_bgr)
            for res in results or []:
                payload = getattr(res, "json", None)
                if isinstance(payload, dict) and "res" in payload:
                    payload = payload["res"]
                elif isinstance(res, dict):
                    payload = res.get("res", res)
                if isinstance(payload, dict):
                    texts = payload.get("rec_texts") or []
                    scores = payload.get("rec_scores") or []
                    polys = payload.get("dt_polys") or payload.get("rec_boxes") or [None] * len(texts)
                    for poly, txt, sc in zip(polys, texts, scores):
                        if str(txt).strip():
                            lines.append((poly, str(txt), float(sc)))
            return lines

        raw = self._ocr.ocr(image_bgr, cls=False)
        if not raw:
            return []
        items = raw[0] if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], list) else raw
        for entry in items or []:
            if not entry or len(entry) < 2:
                continue
            box = entry[0]
            text_info = entry[1]
            if isinstance(text_info, (list, tuple)) and len(text_info) >= 2:
                lines.append((box, str(text_info[0]), float(text_info[1])))
        return lines


def recognize_plate_crop(
    engine: PaddleOCREngine,
    crop_bgr: np.ndarray,
    vehicle: str = "car",
    try_variants: bool = True,
    min_conf: float = 0.6,
) -> dict[str, Any]:
    """Chạy OCR trên vùng cắt biển số (có tùy chọn thử các biến thể tiền xử lý)."""
    crop_q = compute_crop_quality(crop_bgr)
    variants = preprocess_plate_variants(crop_bgr) if try_variants else {"original": crop_bgr}

    best: Optional[dict[str, Any]] = None
    variant_results: dict[str, str] = {}

    # Luôn chạy original trước; nếu đã hợp lệ và conf >= min_conf thì dừng sớm để giữ tốc độ
    for idx, (v_name, v_img) in enumerate(variants.items()):
        lines = engine.read_lines(v_img)
        norm_text, conf, raw_joined = postprocess_plate_text(lines, vehicle=vehicle)
        valid_fmt = is_valid(norm_text, vehicle) if norm_text else False
        variant_results[v_name] = norm_text

        score_rank = (1 if valid_fmt else 0, round(conf, 4), len(norm_text))
        cand = {
            "normalized": norm_text,
            "formatted": display(norm_text) or norm_text,
            "raw_text": raw_joined,
            "confidence": conf,
            "source": v_name,
            "is_valid": valid_fmt,
            "crop_quality": crop_q,
            "lines": lines,
            "variant_results": variant_results,
            "_rank": score_rank,
        }
        if best is None or cand["_rank"] > best["_rank"]:
            best = cand
        if idx == 0 and valid_fmt and conf >= min_conf:
            break

    if best is None:
        return {
            "normalized": "",
            "formatted": "",
            "raw_text": "",
            "confidence": 0.0,
            "source": "none",
            "is_valid": False,
            "crop_quality": crop_q,
            "lines": [],
            "variant_results": {},
        }
    best.pop("_rank", None)
    best["variant_results"] = variant_results
    return best
