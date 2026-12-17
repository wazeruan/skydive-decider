"""Safe macOS input executor (dry-run by default; live CGEvent optional).

Includes physical-mouse preemption detection (Skydive-style human priority):
if the user moves their physical mouse away from the last injected cursor
position, live execution immediately halts.
"""

from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    executed: bool
    action: str
    detail: str
    preempted: bool = False


def get_mouse_position() -> tuple[float, float] | None:
    if sys.platform != "darwin":
        return None
    try:
        from Quartz import CGEventCreate, CGEventGetLocation  # type: ignore[import-not-found]

        ev = CGEventCreate(None)
        loc = CGEventGetLocation(ev)
        return float(loc.x), float(loc.y)
    except Exception:
        return None


def is_escape_pressed() -> bool:
    """Check if macOS Escape key (virtual keycode 53) is currently held down."""
    if sys.platform != "darwin":
        return False
    try:
        from Quartz import (  # type: ignore[import-not-found]
            CGEventSourceKeyState,
            kCGEventSourceStateCombinedSessionState,
        )

        return bool(CGEventSourceKeyState(kCGEventSourceStateCombinedSessionState, 53))
    except Exception:
        return False


class ActionExecutor:
    """Executes clicks/scrolls in dry-run (default) or live CGEvent mode."""

    def __init__(self, *, execute: bool = False, preempt_threshold_px: float = 45.0) -> None:
        self.execute = execute
        self.preempt_threshold_px = preempt_threshold_px
        self._last_injected_pos: tuple[float, float] | None = None

    def check_preempted(self) -> str | None:
        """Return reason string if user pressed Esc or physically moved the mouse."""
        if not self.execute:
            return None
        if is_escape_pressed():
            return "Escape key pressed"
        if self._last_injected_pos is not None:
            cur = get_mouse_position()
            if cur is not None:
                dist = math.hypot(
                    cur[0] - self._last_injected_pos[0],
                    cur[1] - self._last_injected_pos[1],
                )
                if dist > self.preempt_threshold_px:
                    return f"Physical mouse moved ({dist:.0f}px)"
        return None

    def click(self, x: float, y: float, label: str = "") -> ExecutionResult:
        preempt = self.check_preempted()
        if preempt:
            return ExecutionResult(False, "click", f"Preempted: {preempt}", preempted=True)
        if not self.execute:
            return ExecutionResult(False, "click", f"[dry-run] click({int(x)}, {int(y)}) {label}".strip())

        if sys.platform != "darwin":
            return ExecutionResult(False, "click", "Live CGEvent click only supported on macOS")

        from Quartz import (  # type: ignore[import-not-found]
            CGEventCreateMouseEvent,
            CGEventPost,
            kCGEventLeftMouseDown,
            kCGEventLeftMouseUp,
            kCGEventMouseMoved,
            kCGHIDEventTap,
            kCGMouseButtonLeft,
        )

        pt = (float(x), float(y))
        move = CGEventCreateMouseEvent(None, kCGEventMouseMoved, pt, kCGMouseButtonLeft)
        down = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, pt, kCGMouseButtonLeft)
        up = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, pt, kCGMouseButtonLeft)
        CGEventPost(kCGHIDEventTap, move)
        time.sleep(0.01)
        CGEventPost(kCGHIDEventTap, down)
        time.sleep(0.01)
        CGEventPost(kCGHIDEventTap, up)
        self._last_injected_pos = pt
        return ExecutionResult(True, "click", f"click({int(x)}, {int(y)}) {label}".strip())

    def scroll(self, dy: int) -> ExecutionResult:
        preempt = self.check_preempted()
        if preempt:
            return ExecutionResult(False, "scroll", f"Preempted: {preempt}", preempted=True)
        if not self.execute:
            return ExecutionResult(False, "scroll", f"[dry-run] scroll(dy={dy})")

        if sys.platform != "darwin":
            return ExecutionResult(False, "scroll", "Live CGEvent scroll only supported on macOS")

        from Quartz import (  # type: ignore[import-not-found]
            CGEventCreateScrollWheelEvent,
            CGEventPost,
            kCGHIDEventTap,
            kCGScrollEventUnitLine,
        )

        ev = CGEventCreateScrollWheelEvent(None, kCGScrollEventUnitLine, 1, int(dy))
        CGEventPost(kCGHIDEventTap, ev)
        return ExecutionResult(True, "scroll", f"scroll(dy={dy})")
