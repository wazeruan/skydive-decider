"""Size-1 latest-frame overwrite mailbox for real-time streaming capture.

Guarantees bounded memory (queue length <= 1) and bounded staleness: whenever
capture FPS exceeds model inference FPS, older unread frames are overwritten
instead of building up a FIFO backlog.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Frame:
    """Single captured desktop frame in compressed JPEG bytes."""

    seq: int
    timestamp_ms: float
    width: int
    height: int
    jpeg_bytes: bytes
    display_width: int = 0
    display_height: int = 0

    @property
    def age_ms(self) -> float:
        return max(0.0, time.time() * 1000.0 - self.timestamp_ms)


@dataclass(frozen=True, slots=True)
class MailboxStats:
    received: int
    consumed: int
    dropped: int
    has_unread: bool
    capture_fps: float


class LatestFrameMailbox:
    """Thread-safe capacity-1 overwrite slot (drop-oldest)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: Frame | None = None
        self._received = 0
        self._consumed = 0
        self._dropped = 0
        self._first_ts: float | None = None
        self._last_ts: float | None = None
        self._closed = False

    def put(self, frame: Frame) -> None:
        """Store the newest frame, overwriting any unread older frame."""
        now = time.monotonic()
        with self._cond:
            if self._closed:
                return
            if self._latest is not None:
                self._dropped += 1
            self._latest = frame
            self._received += 1
            if self._first_ts is None:
                self._first_ts = now
            self._last_ts = now
            self._cond.notify_all()

    def take(self, timeout: float | None = 5.0) -> Frame | None:
        """Block until a fresh frame is available, then atomically pop it."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._cond:
            while self._latest is None and not self._closed:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return None
                    self._cond.wait(timeout=remaining)
                else:
                    self._cond.wait()
            if self._latest is None:
                return None
            frame = self._latest
            self._latest = None
            self._consumed += 1
            return frame

    def peek(self) -> Frame | None:
        """Inspect current unread frame without consuming it."""
        with self._lock:
            return self._latest

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def stats(self) -> MailboxStats:
        with self._lock:
            fps = 0.0
            if (
                self._received > 1
                and self._first_ts is not None
                and self._last_ts is not None
                and self._last_ts > self._first_ts
            ):
                fps = (self._received - 1) / (self._last_ts - self._first_ts)
            return MailboxStats(
                received=self._received,
                consumed=self._consumed,
                dropped=self._dropped,
                has_unread=self._latest is not None,
                capture_fps=fps,
            )
