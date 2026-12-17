"""Set-of-Mark (SoM) and spatial-grid overlays for discrete decision models.

Perplexity Decider models pick from up to 255 discrete named choices in a single
forward pass. This module maps either macOS Accessibility UI elements or an
R x C spatial grid onto numbered badges drawn directly on the frame so the
decision model can select exact screen targets with calibrated probabilities.
"""

from __future__ import annotations

import io
from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont


@dataclass(frozen=True, slots=True)
class UIElement:
    """Clickable target in display pixel coordinates."""

    id: str
    label: str
    role: str
    x: float
    y: float
    w: float
    h: float

    @property
    def center_x(self) -> float:
        return self.x + self.w / 2.0

    @property
    def center_y(self) -> float:
        return self.y + self.h / 2.0

    def description(self) -> str:
        clean_label = " ".join(self.label.split())[:80]
        if clean_label:
            return f"{self.role} '{clean_label}' at ({int(self.center_x)}, {int(self.center_y)})"
        return f"{self.role} at ({int(self.center_x)}, {int(self.center_y)})"


def build_grid_elements(
    display_width: int,
    display_height: int,
    rows: int = 6,
    cols: int = 8,
) -> list[UIElement]:
    """Create an R x C grid of clickable screen cells (default 48 cells <= 255)."""
    if rows * cols > 240:
        raise ValueError("Grid cell count must stay <= 240 to leave room for control actions")
    cell_w = display_width / cols
    cell_h = display_height / rows
    elements: list[UIElement] = []
    for r in range(rows):
        for c in range(cols):
            cell_id = f"g{r}_{c}"
            elements.append(
                UIElement(
                    id=cell_id,
                    label=f"row {r} col {c}",
                    role="grid_cell",
                    x=c * cell_w,
                    y=r * cell_h,
                    w=cell_w,
                    h=cell_h,
                )
            )
    return elements


def build_zoom_crop_and_grid(
    jpeg_bytes: bytes,
    region: UIElement,
    display_width: int,
    display_height: int,
    *,
    rows: int = 4,
    cols: int = 4,
    pad_fraction: float = 0.25,
    jpeg_quality: int = 82,
) -> tuple[bytes, list[UIElement]]:
    """Crop & upscale around a coarse cell and draw a fine R x C sub-grid.

    Returns `(zoomed_annotated_jpeg, fine_elements)` where each fine UIElement's
    `(x, y, w, h)` is already mapped back into full display coordinates so clicking
    `elem.center_x, elem.center_y` hits the exact screen pixel.
    """
    pad_x = region.w * pad_fraction
    pad_y = region.h * pad_fraction
    rx0 = max(0.0, region.x - pad_x)
    ry0 = max(0.0, region.y - pad_y)
    rx1 = min(float(display_width), region.x + region.w + pad_x)
    ry1 = min(float(display_height), region.y + region.h + pad_y)
    rw = max(16.0, rx1 - rx0)
    rh = max(16.0, ry1 - ry0)

    cell_w = rw / cols
    cell_h = rh / rows
    fine_elements: list[UIElement] = []
    for r in range(rows):
        for c in range(cols):
            fine_elements.append(
                UIElement(
                    id=f"z{r}_{c}",
                    label=f"zoom row {r} col {c}",
                    role="zoom_cell",
                    x=rx0 + c * cell_w,
                    y=ry0 + r * cell_h,
                    w=cell_w,
                    h=cell_h,
                )
            )

    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        rgb = img.convert("RGB")
        img_w, img_h = rgb.size
        sx = img_w / max(1, display_width)
        sy = img_h / max(1, display_height)

        cx0 = max(0, int(round(rx0 * sx)))
        cy0 = max(0, int(round(ry0 * sy)))
        cx1 = min(img_w, max(cx0 + 4, int(round(rx1 * sx))))
        cy1 = min(img_h, max(cy0 + 4, int(round(ry1 * sy))))

        cropped = rgb.crop((cx0, cy0, cx1, cy1))
        # Upscale so labels and tiny icons are razor-sharp for the vision model
        target_w = 640
        scale = target_w / max(1, cropped.width)
        target_h = max(160, int(round(cropped.height * scale)))
        zoomed = cropped.resize((target_w, target_h), Image.Resampling.BICUBIC)

        draw = ImageDraw.Draw(zoomed, "RGBA")
        font = ImageFont.load_default()
        zw, zh = zoomed.size
        step_x = zw / cols
        step_y = zh / rows

        for r in range(rows):
            for c in range(cols):
                x0 = int(round(c * step_x))
                y0 = int(round(r * step_y))
                x1 = int(round((c + 1) * step_x))
                y1 = int(round((r + 1) * step_y))
                draw.rectangle([x0, y0, x1, y1], outline=(255, 215, 0, 200), width=2)
                tag = f"z{r}_{c}"
                tw = len(tag) * 6 + 6
                th = 14
                mid_x = (x0 + x1) // 2
                mid_y = (y0 + y1) // 2
                draw.rectangle(
                    [mid_x - tw // 2, mid_y - th // 2, mid_x + tw // 2, mid_y + th // 2],
                    fill=(0, 0, 0, 195),
                )
                draw.text(
                    (mid_x - tw // 2 + 3, mid_y - th // 2 + 2),
                    tag,
                    fill=(255, 255, 0, 255),
                    font=font,
                )

        out = io.BytesIO()
        zoomed.save(out, format="JPEG", quality=jpeg_quality, optimize=False)
        return out.getvalue(), fine_elements


def annotate_frame_jpeg(
    jpeg_bytes: bytes,
    elements: list[UIElement],
    display_width: int,
    display_height: int,
    *,
    is_grid: bool = False,
    jpeg_quality: int = 75,
) -> bytes:
    """Draw numbered Set-of-Mark badges or grid labels onto a JPEG frame."""
    if not elements:
        return jpeg_bytes

    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        rgb = img.convert("RGB")
        img_w, img_h = rgb.size
        sx = img_w / max(1, display_width)
        sy = img_h / max(1, display_height)

        draw = ImageDraw.Draw(rgb, "RGBA")
        font = ImageFont.load_default()

        for elem in elements:
            x0 = int(round(elem.x * sx))
            y0 = int(round(elem.y * sy))
            x1 = int(round((elem.x + elem.w) * sx))
            y1 = int(round((elem.y + elem.h) * sy))

            if is_grid:
                draw.rectangle([x0, y0, x1, y1], outline=(0, 220, 255, 130), width=1)
                cx = int(round((x0 + x1) / 2))
                cy = int(round((y0 + y1) / 2))
                tag = elem.id
                tw = len(tag) * 6 + 6
                th = 14
                draw.rectangle(
                    [cx - tw // 2, cy - th // 2, cx + tw // 2, cy + th // 2],
                    fill=(0, 0, 0, 175),
                )
                draw.text((cx - tw // 2 + 3, cy - th // 2 + 2), tag, fill=(255, 255, 0, 255), font=font)
            else:
                draw.rectangle([x0, y0, x1, y1], outline=(255, 64, 64, 210), width=2)
                tag = elem.id
                tw = len(tag) * 6 + 6
                th = 14
                bx = max(0, min(img_w - tw, x0))
                by = max(0, min(img_h - th, y0 - th if y0 >= th else y0))
                draw.rectangle([bx, by, bx + tw, by + th], fill=(220, 38, 38, 225))
                draw.text((bx + 3, by + 2), tag, fill=(255, 255, 255, 255), font=font)

        out = io.BytesIO()
        rgb.save(out, format="JPEG", quality=jpeg_quality, optimize=False)
        return out.getvalue()
