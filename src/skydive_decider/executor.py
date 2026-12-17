"""Safe macOS input & OS-action executor (dry-run by default; live --execute optional).

Supports:
- Mouse click & scroll (`CGEvent`)
- Keyboard typing & hotkeys (`CGEventKeyboardSetUnicodeString` / virtual keycodes)
- Native macOS app launch (`open -a <App>`) and safe http/https URL launch
- Physical-mouse & Escape-key preemption (Skydive-style human priority)
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from urllib.parse import urlparse

APP_ALIASES: dict[str, str] = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "firefox": "Firefox",
    "arc": "Arc",
    "finder": "Finder",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "notes": "Notes",
    "mail": "Mail",
    "messages": "Messages",
    "calendar": "Calendar",
    "music": "Music",
    "spotify": "Spotify",
    "slack": "Slack",
    "discord": "Discord",
    "wechat": "WeChat",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "cursor": "Cursor",
    "settings": "System Settings",
    "system settings": "System Settings",
    "calculator": "Calculator",
    "preview": "Preview",
    "obsidian": "Obsidian",
    "chatgpt": "ChatGPT",
}

# macOS virtual keycodes (Carbon HIToolbox Events.h)
KEYCODES: dict[str, int] = {
    "a": 0,
    "s": 1,
    "d": 2,
    "f": 3,
    "h": 4,
    "g": 5,
    "z": 6,
    "x": 7,
    "c": 8,
    "v": 9,
    "b": 11,
    "q": 12,
    "w": 13,
    "e": 14,
    "r": 15,
    "y": 16,
    "t": 17,
    "o": 31,
    "u": 32,
    "i": 34,
    "p": 35,
    "return": 36,
    "enter": 36,
    "l": 37,
    "j": 38,
    "k": 40,
    "n": 45,
    "m": 46,
    "tab": 48,
    "space": 49,
    "backspace": 51,
    "delete": 51,
    "escape": 53,
    "esc": 53,
    "left": 123,
    "right": 124,
    "down": 125,
    "up": 126,
}


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    executed: bool
    action: str
    detail: str
    preempted: bool = False


_APP_SUFFIX_RE = re.compile(r"\s+(?:app|application|browser|program|client|window)$", re.IGNORECASE)


def resolve_app_name(name: str) -> str:
    clean = " ".join(name.strip().strip(".,!?").split())
    stripped = _APP_SUFFIX_RE.sub("", clean).strip()
    if stripped.lower() in APP_ALIASES:
        return APP_ALIASES[stripped.lower()]
    if clean.lower() in APP_ALIASES:
        return APP_ALIASES[clean.lower()]
    return stripped or clean


def validate_http_url(url: str) -> str:
    """Validate and normalize an http(s) URL; raises ValueError for unsafe schemes."""
    raw = url.strip()
    if not raw:
        raise ValueError("Empty URL")
    scheme_match = re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*):", raw)
    if scheme_match and not raw.lower().startswith(("http://", "https://")):
        # Allow host:port like localhost:8080 only if followed by digits
        rest = raw[scheme_match.end() :]
        if not re.match(r"^\d+(/|$)", rest):
            raise ValueError(f"Unsupported URL scheme: {url!r}")
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported or invalid URL: {url!r}")
    return raw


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
    """Executes clicks, scrolls, typing, hotkeys, and app/URL launches."""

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

    def click(self, x: float, y: float, label: str = "", *, smooth: bool = True) -> ExecutionResult:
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

        target = (float(x), float(y))
        start = get_mouse_position()
        if smooth and start is not None:
            dist = math.hypot(target[0] - start[0], target[1] - start[1])
            steps = max(4, min(14, int(dist / 65)))
            for i in range(1, steps + 1):
                if is_escape_pressed():
                    return ExecutionResult(False, "click", "Preempted: Escape key pressed", preempted=True)
                frac = i / steps
                # Smooth ease-out curve
                ease = 1.0 - (1.0 - frac) ** 2
                ix = start[0] + (target[0] - start[0]) * ease
                iy = start[1] + (target[1] - start[1]) * ease
                ev_m = CGEventCreateMouseEvent(None, kCGEventMouseMoved, (ix, iy), kCGMouseButtonLeft)
                CGEventPost(kCGHIDEventTap, ev_m)
                time.sleep(0.012)
        else:
            move = CGEventCreateMouseEvent(None, kCGEventMouseMoved, target, kCGMouseButtonLeft)
            CGEventPost(kCGHIDEventTap, move)
            time.sleep(0.01)

        down = CGEventCreateMouseEvent(None, kCGEventLeftMouseDown, target, kCGMouseButtonLeft)
        up = CGEventCreateMouseEvent(None, kCGEventLeftMouseUp, target, kCGMouseButtonLeft)
        CGEventPost(kCGHIDEventTap, down)
        time.sleep(0.015)
        CGEventPost(kCGHIDEventTap, up)
        self._last_injected_pos = target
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

    def open_app(self, app_name: str) -> ExecutionResult:
        resolved = resolve_app_name(app_name)
        preempt = self.check_preempted()
        if preempt:
            return ExecutionResult(False, "open_app", f"Preempted: {preempt}", preempted=True)
        if not self.execute:
            return ExecutionResult(False, "open_app", f"[dry-run] open_app({resolved!r})")

        if sys.platform != "darwin":
            return ExecutionResult(False, "open_app", "Live open_app only supported on macOS")

        res = subprocess.run(["/usr/bin/open", "-a", resolved], capture_output=True, text=True)
        if res.returncode != 0:
            err = res.stderr.strip() or f"exit {res.returncode}"
            return ExecutionResult(False, "open_app", f"open_app({resolved!r}) failed: {err}")
        return ExecutionResult(True, "open_app", f"open_app({resolved!r})")

    def open_url(self, url: str, *, browser: str | None = "Google Chrome") -> ExecutionResult:
        try:
            safe_url = validate_http_url(url)
        except ValueError as exc:
            return ExecutionResult(False, "open_url", f"Rejected URL: {exc}")

        preempt = self.check_preempted()
        if preempt:
            return ExecutionResult(False, "open_url", f"Preempted: {preempt}", preempted=True)
        if not self.execute:
            return ExecutionResult(False, "open_url", f"[dry-run] open_url({safe_url!r})")

        if sys.platform != "darwin":
            return ExecutionResult(False, "open_url", "Live open_url only supported on macOS")

        if browser:
            res = subprocess.run(
                ["/usr/bin/open", "-a", resolve_app_name(browser), safe_url],
                capture_output=True,
                text=True,
            )
            if res.returncode == 0:
                return ExecutionResult(True, "open_url", f"open_url({safe_url!r}) in {browser}")
        res = subprocess.run(["/usr/bin/open", safe_url], capture_output=True, text=True)
        if res.returncode != 0:
            err = res.stderr.strip() or f"exit {res.returncode}"
            return ExecutionResult(False, "open_url", f"open_url({safe_url!r}) failed: {err}")
        return ExecutionResult(True, "open_url", f"open_url({safe_url!r})")

    def hotkey(self, keys: list[str]) -> ExecutionResult:
        label = "+".join(keys)
        preempt = self.check_preempted()
        if preempt:
            return ExecutionResult(False, "hotkey", f"Preempted: {preempt}", preempted=True)
        if not self.execute:
            return ExecutionResult(False, "hotkey", f"[dry-run] hotkey({label})")
        if sys.platform != "darwin":
            return ExecutionResult(False, "hotkey", "Live hotkey only supported on macOS")

        from Quartz import (  # type: ignore[import-not-found]
            CGEventCreateKeyboardEvent,
            CGEventPost,
            CGEventSetFlags,
            kCGEventFlagMaskAlternate,
            kCGEventFlagMaskCommand,
            kCGEventFlagMaskControl,
            kCGEventFlagMaskShift,
            kCGHIDEventTap,
        )

        mod_map = {
            "cmd": kCGEventFlagMaskCommand,
            "command": kCGEventFlagMaskCommand,
            "shift": kCGEventFlagMaskShift,
            "alt": kCGEventFlagMaskAlternate,
            "opt": kCGEventFlagMaskAlternate,
            "option": kCGEventFlagMaskAlternate,
            "ctrl": kCGEventFlagMaskControl,
            "control": kCGEventFlagMaskControl,
        }
        flags = 0
        main_key: str | None = None
        for k in keys:
            low = k.strip().lower()
            if low in mod_map:
                flags |= mod_map[low]
            else:
                main_key = low

        if main_key is None or main_key not in KEYCODES:
            return ExecutionResult(False, "hotkey", f"Unsupported hotkey: {label}")

        code = KEYCODES[main_key]
        down = CGEventCreateKeyboardEvent(None, code, True)
        up = CGEventCreateKeyboardEvent(None, code, False)
        if flags:
            CGEventSetFlags(down, flags)
            CGEventSetFlags(up, flags)
        CGEventPost(kCGHIDEventTap, down)
        time.sleep(0.01)
        CGEventPost(kCGHIDEventTap, up)
        return ExecutionResult(True, "hotkey", f"hotkey({label})")

    def type_text(self, text: str, *, press_enter: bool = False) -> ExecutionResult:
        preempt = self.check_preempted()
        if preempt:
            return ExecutionResult(False, "type_text", f"Preempted: {preempt}", preempted=True)
        if not self.execute:
            suffix = " + Enter" if press_enter else ""
            return ExecutionResult(False, "type_text", f"[dry-run] type_text({text!r}){suffix}")
        if sys.platform != "darwin":
            return ExecutionResult(False, "type_text", "Live type_text only supported on macOS")

        from Quartz import (  # type: ignore[import-not-found]
            CGEventCreateKeyboardEvent,
            CGEventKeyboardSetUnicodeString,
            CGEventPost,
            kCGHIDEventTap,
        )

        for ch in text:
            down = CGEventCreateKeyboardEvent(None, 0, True)
            up = CGEventCreateKeyboardEvent(None, 0, False)
            CGEventKeyboardSetUnicodeString(down, len(ch), ch)
            CGEventKeyboardSetUnicodeString(up, len(ch), ch)
            CGEventPost(kCGHIDEventTap, down)
            CGEventPost(kCGHIDEventTap, up)
            time.sleep(0.005)

        if press_enter:
            self.hotkey(["enter"])
        return ExecutionResult(True, "type_text", f"type_text({text!r})")
