"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and not math.isnan(v) and not math.isinf(v)


def _as_box(box):
    """Trả list 4 float nếu box dùng được cho IoU, ngược lại None."""
    if box is None:
        return None
    try:
        vals = list(box)
    except TypeError:
        return None
    if len(vals) != 4 or not all(_is_number(v) for v in vals):
        return None
    return [float(v) for v in vals]


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    a = _as_box(box_a)
    b = _as_box(box_b)
    if a is None or b is None:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    if area_a <= 0 or area_b <= 0:
        return 0.0
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = area_a + area_b - inter
    return max(0.0, min(1.0, inter / union)) if union > 0 else 0.0


def box_area_ratio(box) -> float:
    """Tỉ lệ diện tích box (0–1000) so với toàn ảnh."""
    x1, y1, x2, y2 = map(float, box)
    return max(0.0, x2 - x1) * max(0.0, y2 - y1) / 1_000_000.0


def box_errors(box) -> list[str]:
    """Danh sách lỗi của một box chuẩn 0–1000 (rỗng = hợp lệ).

    Quy tắc (theo đề, Bước 5 – quy tắc 2):
      * đúng 4 số (int/float, không phải bool, không NaN)
      * 0 <= xmin < xmax <= 1000 và 0 <= ymin < ymax <= 1000
      * BOX_AREA_MIN < area_ratio < BOX_AREA_MAX
    """
    if not isinstance(box, (list, tuple)):
        return [f"box phải là list 4 số, nhận {type(box).__name__}"]
    if len(box) != 4:
        return [f"box phải có đúng 4 số, nhận {len(box)}"]
    for v in box:
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            return [f"toạ độ không phải số: {v!r}"]
        if not math.isfinite(v):
            return [f"toạ độ không hữu hạn: {v!r}"]

    errors = []
    x1, y1, x2, y2 = (float(v) for v in box)
    if not (0 <= x1 < x2 <= 1000):
        errors.append(f"cần 0 <= xmin < xmax <= 1000, nhận xmin={x1:g}, xmax={x2:g}")
    if not (0 <= y1 < y2 <= 1000):
        errors.append(f"cần 0 <= ymin < ymax <= 1000, nhận ymin={y1:g}, ymax={y2:g}")
    area = box_area_ratio(box)
    if not (BOX_AREA_MIN < area < BOX_AREA_MAX):
        errors.append(f"tỉ lệ diện tích {area:.4f} ngoài khoảng ({BOX_AREA_MIN}, {BOX_AREA_MAX})")
    return errors


def prediction_errors(pred: dict) -> list[str]:
    """Kiểm tra schema + nhất quán abstain/box của 1 dòng prediction (rỗng = hợp lệ).

    Quy tắc 1: abstain == True  -> decision == "ABSTAIN", abstain_reason ∈ ABSTAIN_REASONS,
                                   box_norm1000 là None hoặc [].
    Quy tắc 2: abstain == False -> decision ∈ {APPROVE, REJECT}, abstain_reason là None,
                                   box_norm1000 hợp lệ theo box_errors().
    Cũng yêu cầu: image_id (str), category (str), latency_ms > 0, model_name (str).
    """
    if not isinstance(pred, dict):
        return ["prediction is not a dict"]
    errs: list[str] = []
    if not isinstance(pred.get("image_id"), str) or not pred.get("image_id"):
        errs.append("image_id must be a non-empty str")
    if not isinstance(pred.get("category"), str) or not pred.get("category"):
        errs.append("category must be a non-empty str")
    if not isinstance(pred.get("model_name"), str) or not pred.get("model_name"):
        errs.append("model_name must be a non-empty str")
    lat = pred.get("latency_ms")
    if not _is_number(lat) or lat <= 0:
        errs.append("latency_ms must be a number > 0")
    abstain = pred.get("abstain")
    if not isinstance(abstain, bool):
        errs.append("abstain must be a bool")
        return errs
    decision = pred.get("decision")
    box = pred.get("box_norm1000")
    if abstain:
        if decision != "ABSTAIN":
            errs.append("abstain=True requires decision == 'ABSTAIN'")
        if pred.get("abstain_reason") not in ABSTAIN_REASONS:
            errs.append(f"abstain_reason must be one of {ABSTAIN_REASONS}")
        if box not in (None, []):
            errs.append("abstain=True requires box_norm1000 None or []")
    else:
        if decision not in ("APPROVE", "REJECT"):
            errs.append("abstain=False requires decision in {APPROVE, REJECT}")
        if pred.get("abstain_reason") is not None:
            errs.append("abstain=False requires abstain_reason None")
        errs.extend(f"box_norm1000: {e}" for e in box_errors(box))
    return errs


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1 + z2 / n
    centre = (p + z2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))
