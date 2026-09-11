"""Deterministic raster overlays for numbered objects and placement keypoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True, slots=True)
class OverlayItem:
    item_id: str
    bbox_xyxy: tuple[int, int, int, int] | None = None
    keypoint_xy: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if (self.bbox_xyxy is None) == (self.keypoint_xy is None):
            raise ValueError("overlay item requires exactly one geometry")


def render_numbered_overlay(
    source_path: Path,
    output_path: Path,
    items: tuple[OverlayItem, ...],
) -> None:
    with Image.open(source_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = _font(max(16, round(min(image.size) * 0.026)))
    line_width = max(3, round(min(image.size) * 0.005))

    for item in items:
        if item.bbox_xyxy is not None:
            color = (255, 45, 45)
            draw.rectangle(item.bbox_xyxy, outline=color, width=line_width)
            anchor = (item.bbox_xyxy[0], item.bbox_xyxy[1])
        else:
            assert item.keypoint_xy is not None
            color = (30, 220, 80)
            radius = max(8, line_width * 3)
            x, y = item.keypoint_xy
            draw.ellipse(
                (x - radius, y - radius, x + radius, y + radius),
                fill=color,
                outline=(0, 0, 0),
                width=max(1, line_width // 2),
            )
            anchor = (x + radius, y - radius)
        _draw_label(draw, anchor, item.item_id, font, color)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=94)


def _font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.truetype("DejaVuSans-Bold.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _draw_label(
    draw: ImageDraw.ImageDraw,
    anchor: tuple[int, int],
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    color: tuple[int, int, int],
) -> None:
    left, top, right, bottom = draw.textbbox(anchor, text, font=font, stroke_width=1)
    draw.rectangle((left - 3, top - 2, right + 3, bottom + 2), fill=color)
    draw.text(anchor, text, fill=(0, 0, 0), font=font, stroke_width=1)
