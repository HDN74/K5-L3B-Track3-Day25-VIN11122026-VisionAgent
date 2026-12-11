"""Hình học box & thống kê. Hệ chuẩn duy nhất: [xmin, ymin, xmax, ymax] trong 0–1000."""
from __future__ import annotations

import math

from .constants import ABSTAIN_REASONS, BOX_AREA_MAX, BOX_AREA_MIN, DECISIONS


def iou(box_a, box_b) -> float:
    """IoU của 2 box [xmin, ymin, xmax, ymax] (cùng hệ toạ độ).

    - Trả 0.0 nếu một trong hai box là None / rỗng / suy biến (diện tích 0).
    - Kết quả nằm trong [0, 1].
    """
    # TODO(student): implement theo docstring ở trên.
    raise NotImplementedError("TODO: iou")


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
    # TODO(student): implement theo docstring ở trên.
    raise NotImplementedError("TODO: prediction_errors")


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Khoảng tin cậy Wilson score cho tỉ lệ k/n. n == 0 -> (0.0, 1.0)."""
    # TODO(student): implement theo docstring ở trên.
    raise NotImplementedError("TODO: wilson_ci")
