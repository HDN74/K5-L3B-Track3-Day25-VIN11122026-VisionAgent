"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    sx, sy = img_w / 1000.0, img_h / 1000.0

    def clip(v, hi):
        return max(0, min(int(round(v)), hi))

    return [clip(x1 * sx, img_w), clip(y1 * sy, img_h), clip(x2 * sx, img_w), clip(y2 * sy, img_h)]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im = ImageOps.exif_transpose(Image.open(image_path)).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    width = max(3, round(min(w, h) / 150))
    try:
        font = ImageFont.load_default(size=max(12, round(min(w, h) / 30)))
    except TypeError:  # Pillow cũ không nhận size
        font = ImageFont.load_default()

    def label(xy, text, color):
        x, y = xy
        l, t, r, b = draw.textbbox((x, y), text, font=font)
        draw.rectangle([l - 2, t - 2, r + 2, b + 2], fill=color)
        draw.text((x, y), text, fill=(255, 255, 255), font=font)

    for box, color, name in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        th = draw.textbbox((0, 0), name, font=font)[3] + 4
        # nhãn GOLD đặt trên-trái box, PRED đặt dưới-phải để không đè nhau khi 2 box trùng
        if name == "GOLD":
            label((x1 + width, max(0, y1 - th) if y1 >= th else y1 + width), name, color)
        else:
            tw = draw.textbbox((0, 0), name, font=font)[2] + 4
            label((max(0, x2 - tw - width), min(h - th, y2 + 2) if y2 + th <= h else y2 - th - width), name, color)

    if caption:
        l, t, r, b = draw.textbbox((6, 6), caption, font=font)
        draw.rectangle([0, 0, r + 6, b + 6], fill=(0, 0, 0))
        draw.text((6, 6), caption, fill=(255, 255, 255), font=font)

    im.save(out_path, format="PNG")
    return out_path
