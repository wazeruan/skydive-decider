"""macOS Accessibility (AX) tree extraction + incremental diff tracking.

Inspired by Skydive's ComputerUseCore dual-channel design: extracts compact
interactive UI elements from the frontmost macOS window and summarizes what
changed since the previous tick.
"""

from __future__ import annotations

import sys
from typing import Any

from skydive_decider.overlay import UIElement

INTERACTIVE_ROLES = frozenset(
    {
        "AXButton",
        "AXDockItem",
        "AXLink",
        "AXTextField",
        "AXTextArea",
        "AXSearchField",
        "AXMenuItem",
        "AXMenuButton",
        "AXPopUpButton",
        "AXCheckBox",
        "AXRadioButton",
        "AXTab",
        "AXTabGroup",
        "AXComboBox",
        "AXSlider",
    }
)


def _append_dock_elements(
    found: list[UIElement],
    seen_boxes: set[tuple[int, int, int, int]],
    display_width: int,
    display_height: int,
    max_elements: int,
) -> None:
    """Append macOS Dock app icons so the model can visually click Dock apps directly."""
    try:
        from ApplicationServices import (  # type: ignore[import-not-found]
            AXUIElementCopyAttributeValue,
            AXUIElementCreateApplication,
        )
        from Cocoa import NSRunningApplication  # type: ignore[import-not-found]
    except Exception:
        return

    dock_apps = NSRunningApplication.runningApplicationsWithBundleIdentifier_("com.apple.dock")
    if not dock_apps:
        return
    dock_ax = AXUIElementCreateApplication(dock_apps[0].processIdentifier())
    stack: list[tuple[Any, int]] = [(dock_ax, 0)]
    while stack and len(found) < max_elements:
        node, depth = stack.pop()
        if depth > 4:
            continue
        _, role_val = AXUIElementCopyAttributeValue(node, "AXRole", None)
        role = str(role_val or "")
        if role == "AXDockItem":
            rect = _extract_point_and_size(node)
            if rect is not None:
                x, y, w, h = rect
                if w >= 8 and h >= 8 and x + w > 0 and y + h > 0 and x < display_width and y < display_height:
                    box_key = (int(x // 8), int(y // 8), int(w // 8), int(h // 8))
                    if box_key not in seen_boxes:
                        seen_boxes.add(box_key)
                        _, title = AXUIElementCopyAttributeValue(node, "AXTitle", None)
                        label = str(title or "").strip()
                        found.append(
                            UIElement(
                                id=f"e{len(found):02d}",
                                label=f"Dock:{label}" if label else "DockItem",
                                role="DockItem",
                                x=max(0.0, x),
                                y=max(0.0, y),
                                w=min(w, display_width - max(0.0, x)),
                                h=min(h, display_height - max(0.0, y)),
                            )
                        )
        if depth < 4:
            err_c, children = AXUIElementCopyAttributeValue(node, "AXChildren", None)
            if err_c == 0 and children:
                for child in reversed(children[:60]):
                    stack.append((child, depth + 1))


def _extract_point_and_size(elem: Any) -> tuple[float, float, float, float] | None:
    """Read AXPosition and AXSize from an AXUIElement via Quartz/ApplicationServices."""
    try:
        from ApplicationServices import (  # type: ignore[import-not-found]
            AXUIElementCopyAttributeValue,
            AXValueGetValue,
            kAXValueCGPointType,
            kAXValueCGSizeType,
        )
    except Exception:
        return None

    err_p, pos_val = AXUIElementCopyAttributeValue(elem, "AXPosition", None)
    err_s, size_val = AXUIElementCopyAttributeValue(elem, "AXSize", None)
    if err_p != 0 or err_s != 0 or pos_val is None or size_val is None:
        return None

    ok_p, pt = AXValueGetValue(pos_val, kAXValueCGPointType, None)
    ok_s, sz = AXValueGetValue(size_val, kAXValueCGSizeType, None)
    if not ok_p or not ok_s:
        return None
    return float(pt.x), float(pt.y), float(sz.width), float(sz.height)


def extract_frontmost_elements(
    display_width: int,
    display_height: int,
    *,
    max_elements: int = 50,
    max_depth: int = 8,
) -> tuple[str, list[UIElement]]:
    """Return (app_name, clickable UIElements) from the frontmost macOS window.

    Returns ("", []) cleanly if Accessibility permission is not granted or on non-macOS.
    """
    if sys.platform != "darwin":
        return "", []

    try:
        from ApplicationServices import (  # type: ignore[import-not-found]
            AXUIElementCopyAttributeValue,
            AXUIElementCreateSystemWide,
        )
    except Exception:
        return "", []

    system = AXUIElementCreateSystemWide()
    err, app = AXUIElementCopyAttributeValue(system, "AXFocusedApplication", None)
    if err != 0 or app is None:
        return "", []

    _, app_title = AXUIElementCopyAttributeValue(app, "AXTitle", None)
    app_name = str(app_title or "UnknownApp")

    err_w, window = AXUIElementCopyAttributeValue(app, "AXFocusedWindow", None)
    root = window if (err_w == 0 and window is not None) else app

    found: list[UIElement] = []
    seen_boxes: set[tuple[int, int, int, int]] = set()
    stack: list[tuple[Any, int]] = [(root, 0)]

    while stack and len(found) < max_elements:
        node, depth = stack.pop()
        if depth > max_depth:
            continue

        _, role_val = AXUIElementCopyAttributeValue(node, "AXRole", None)
        role = str(role_val or "")

        if role in INTERACTIVE_ROLES:
            rect = _extract_point_and_size(node)
            if rect is not None:
                x, y, w, h = rect
                if (
                    w >= 6
                    and h >= 6
                    and x + w > 0
                    and y + h > 0
                    and x < display_width
                    and y < display_height
                ):
                    box_key = (int(x // 8), int(y // 8), int(w // 8), int(h // 8))
                    if box_key not in seen_boxes:
                        seen_boxes.add(box_key)
                        label = ""
                        for attr in ("AXTitle", "AXDescription", "AXValue", "AXHelp"):
                            e_a, val = AXUIElementCopyAttributeValue(node, attr, None)
                            if e_a == 0 and val:
                                s = str(val).strip()
                                if s:
                                    label = s
                                    break
                        elem_id = f"e{len(found):02d}"
                        found.append(
                            UIElement(
                                id=elem_id,
                                label=label,
                                role=role.removeprefix("AX"),
                                x=max(0.0, x),
                                y=max(0.0, y),
                                w=min(w, display_width - max(0.0, x)),
                                h=min(h, display_height - max(0.0, y)),
                            )
                        )

        if depth < max_depth:
            err_c, children = AXUIElementCopyAttributeValue(node, "AXChildren", None)
            if err_c == 0 and children:
                # Push reversed so DFS preserves top-to-bottom UI order
                for child in reversed(children[:60]):
                    stack.append((child, depth + 1))

    if len(found) < max_elements:
        _append_dock_elements(found, seen_boxes, display_width, display_height, max_elements)

    return app_name, found


class AXDiffTracker:
    """Computes concise incremental diffs between consecutive AX element sets."""

    def __init__(self) -> None:
        self._prev_signatures: set[str] = set()

    def update(self, elements: list[UIElement]) -> str:
        cur = {f"{e.role}:{e.label[:40]}@{int(e.center_x // 20)},{int(e.center_y // 20)}" for e in elements}
        added = sorted(cur - self._prev_signatures)
        removed = sorted(self._prev_signatures - cur)
        self._prev_signatures = cur
        if not added and not removed:
            return "no_ax_change"
        parts: list[str] = []
        if added:
            parts.append(f"+{len(added)} appeared ({', '.join(added[:4])})")
        if removed:
            parts.append(f"-{len(removed)} disappeared")
        return "; ".join(parts)
