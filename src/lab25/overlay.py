"""Bước 6 — Visual overlay: Gold box (xanh lá) + Predicted box (đỏ)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

GOLD_COLOR = (0, 200, 0)
PRED_COLOR = (230, 0, 0)


def norm1000_to_pixels(box, img_w: int, img_h: int) -> list[int]:
    """[xmin, ymin, xmax, ymax] 0–1000 -> pixel của ảnh kích thước (img_w, img_h)."""
    x1, y1, x2, y2 = map(float, box)
    return [
        max(0, min(img_w, round(x1 * img_w / 1000.0))),
        max(0, min(img_h, round(y1 * img_h / 1000.0))),
        max(0, min(img_w, round(x2 * img_w / 1000.0))),
        max(0, min(img_h, round(y2 * img_h / 1000.0))),
    ]


def draw_overlay(image_path, gold_box, pred_box, out_path, caption: str = "") -> Path:
    """Vẽ gold (xanh lá) và pred (đỏ) lên ảnh gốc, lưu PNG vào out_path.

    - gold_box / pred_box: box 0–1000 hoặc None (bỏ qua box None).
    - Độ dày nét tỉ lệ với kích thước ảnh (≥ 3 px), có nhãn "GOLD"/"PRED".
    - caption (tuỳ chọn) in ở góc trên trái trên nền đen.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        img = ImageOps.exif_transpose(im).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    width = max(3, round(min(w, h) / 200))

    for box, color, label in ((gold_box, GOLD_COLOR, "GOLD"), (pred_box, PRED_COLOR, "PRED")):
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = norm1000_to_pixels(box, w, h)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
        tx = max(0, min(w - 40, x1))
        ty = y1 - 14 if y1 >= 14 else min(h - 14, y1 + 2)
        draw.rectangle([tx, ty, tx + len(label) * 7 + 4, ty + 13], fill=color)
        draw.text((tx + 2, ty + 1), label, fill=(255, 255, 255), font=font)

    if caption:
        cw = min(w, len(caption) * 7 + 10)
        draw.rectangle([0, 0, cw, 16], fill=(0, 0, 0))
        draw.text((4, 2), caption, fill=(255, 255, 255), font=font)

    img.save(out_path, format="PNG")
    return out_path
