"""Tests for grid/SoM overlays and AX diff tracking."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from skydive_decider.ax_tree import AXDiffTracker
from skydive_decider.decider import extract_typeable_candidates
from skydive_decider.overlay import (
    UIElement,
    annotate_frame_jpeg,
    build_grid_elements,
    build_zoom_crop_and_grid,
)


def _blank_jpeg(w: int = 640, h: int = 360) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (30, 30, 40)).save(buf, format="JPEG")
    return buf.getvalue()


def test_build_grid_elements_geometry_and_cap() -> None:
    elems = build_grid_elements(1280, 720, rows=6, cols=8)
    assert len(elems) == 48
    assert elems[0].id == "g0_0"
    assert elems[-1].id == "g5_7"
    assert elems[0].center_x == pytest.approx(80.0)
    assert elems[0].center_y == pytest.approx(60.0)

    with pytest.raises(ValueError):
        build_grid_elements(1280, 720, rows=20, cols=20)


def test_annotate_frame_jpeg_both_modes() -> None:
    raw = _blank_jpeg(640, 360)
    grid = build_grid_elements(1280, 720, rows=4, cols=4)
    out_grid = annotate_frame_jpeg(raw, grid, 1280, 720, is_grid=True)
    with Image.open(io.BytesIO(out_grid)) as im:
        assert im.size == (640, 360)
        assert im.format == "JPEG"

    som = [UIElement(id="e00", label="Save", role="Button", x=100, y=100, w=120, h=40)]
    out_som = annotate_frame_jpeg(raw, som, 1280, 720, is_grid=False)
    with Image.open(io.BytesIO(out_som)) as im:
        assert im.size == (640, 360)
        assert out_som != raw


def test_ax_diff_tracker() -> None:
    tracker = AXDiffTracker()
    e1 = [UIElement(id="e00", label="Search", role="TextField", x=10, y=10, w=200, h=30)]
    d1 = tracker.update(e1)
    assert "+1 appeared" in d1
    assert tracker.update(e1) == "no_ax_change"
    e2 = [UIElement(id="e00", label="Submit", role="Button", x=300, y=300, w=80, h=30)]
    d2 = tracker.update(e2)
    assert "+1 appeared" in d2 and "-1 disappeared" in d2


def test_build_zoom_crop_and_grid_maps_back_to_display_coords() -> None:
    raw = _blank_jpeg(960, 540)
    coarse = build_grid_elements(960, 540, rows=6, cols=8)[14]  # g1_6
    zoom_jpeg, fine = build_zoom_crop_and_grid(raw, coarse, 960, 540, rows=4, cols=4)
    assert len(fine) == 16
    assert fine[0].id == "z0_0"
    assert fine[-1].id == "z3_3"
    with Image.open(io.BytesIO(zoom_jpeg)) as im:
        assert im.width == 640
        assert im.format == "JPEG"
    # Fine cell centers must lie inside the padded coarse bounding box
    for f in fine:
        assert coarse.x - coarse.w * 0.26 <= f.center_x <= coarse.x + coarse.w * 1.26
        assert coarse.y - coarse.h * 0.26 <= f.center_y <= coarse.y + coarse.h * 1.26


def test_extract_typeable_candidates() -> None:
    c1 = extract_typeable_candidates("Open Chrome and go to YouTube")
    assert "Google Chrome" in c1
    assert "youtube.com" in c1
    c2 = extract_typeable_candidates("Search reinforcement learning on YouTube")
    assert "reinforcement learning" in c2
    assert "youtube.com" in c2
