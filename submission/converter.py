"""converter.py — quy đổi box thô của model về chuẩn DUY NHẤT của Lab 25:
[xmin, ymin, xmax, ymax] trong hệ 0–1000.

Điền 2 hằng số theo KẾT QUẢ convention_probe.json (đừng đoán!), rồi hoàn thiện to_standard_box.
Script chấm của TA import file này và kiểm tra nó khớp với convention_probe.json.
"""

# Kết quả thăm dò trên Qwen3-VL-4B (xem convention_probe.json -> inferred_scale / inferred_order)
INFERRED_SCALE = "norm1000"  # do tu convention_probe.json (mean IoU cao nhat)
INFERRED_ORDER = "xyxy"  # do tu convention_probe.json


def to_standard_box(raw_box, img_w, img_h):
    """raw_box (4 số theo quy ước của model) -> [xmin, ymin, xmax, ymax] 0–1000 (float).

    - Đổi thứ tự trục theo INFERRED_ORDER, đổi thang đo theo INFERRED_SCALE
      (absolute_pixels: chia cho img_w / img_h rồi × 1000).
    - Sắp xếp lại để xmin <= xmax, ymin <= ymax; clip vào [0, 1000].
    """
    if INFERRED_SCALE not in ("norm1000", "relative01", "absolute_pixels"):
        raise ValueError("INFERRED_SCALE chua duoc dien theo convention_probe.json")
    if INFERRED_ORDER not in ("xyxy", "yxyx"):
        raise ValueError("INFERRED_ORDER chua duoc dien theo convention_probe.json")
    vals = [float(v) for v in raw_box]
    if len(vals) != 4:
        raise ValueError("raw_box phai co 4 so")
    if INFERRED_ORDER == "yxyx":
        vals = [vals[1], vals[0], vals[3], vals[2]]  # -> x1, y1, x2, y2
    if INFERRED_SCALE == "relative01":
        vals = [v * 1000.0 for v in vals]
    elif INFERRED_SCALE == "absolute_pixels":
        vals = [vals[0] * 1000.0 / img_w, vals[1] * 1000.0 / img_h,
                vals[2] * 1000.0 / img_w, vals[3] * 1000.0 / img_h]
    x1, x2 = sorted((vals[0], vals[2]))
    y1, y2 = sorted((vals[1], vals[3]))
    return [round(min(1000.0, max(0.0, v)), 1) for v in (x1, y1, x2, y2)]
