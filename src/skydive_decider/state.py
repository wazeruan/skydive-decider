"""Thread-safe shared control state for full-duplex voice/text steering.

Implements Skydive-style goal-generation fencing: whenever the user speaks a
new command or interrupts mid-action, `goal_version` increments so any in-flight
decision computed for an older goal is discarded instead of executing stale clicks.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ControlSnapshot:
    goal: str
    goal_version: int
    paused: bool
    stopped: bool
    last_transcript: str
    updated_at_ms: float


class LiveControlState:
    """Thread-safe live goal, pause/stop flags, and generation fence."""

    def __init__(self, initial_goal: str = "") -> None:
        self._lock = threading.Lock()
        self._changed = threading.Condition(self._lock)
        self._goal = initial_goal.strip()
        self._goal_version = 1 if self._goal else 0
        self._paused = False
        self._stopped = False
        self._last_transcript = initial_goal.strip()
        self._updated_at_ms = time.time() * 1000.0

    def snapshot(self) -> ControlSnapshot:
        with self._lock:
            return ControlSnapshot(
                goal=self._goal,
                goal_version=self._goal_version,
                paused=self._paused,
                stopped=self._stopped,
                last_transcript=self._last_transcript,
                updated_at_ms=self._updated_at_ms,
            )

    def set_goal(self, goal: str, *, transcript: str = "") -> int:
        clean = goal.strip()
        if not clean:
            return self.snapshot().goal_version
        with self._changed:
            self._goal = clean
            self._goal_version += 1
            self._paused = False
            if transcript:
                self._last_transcript = transcript.strip()
            self._updated_at_ms = time.time() * 1000.0
            self._changed.notify_all()
            return self._goal_version

    def steer(self, instruction: str, *, transcript: str = "") -> int:
        """Append or refine the active goal mid-task and bump the fence version."""
        clean = instruction.strip()
        if not clean:
            return self.snapshot().goal_version
        with self._changed:
            if self._goal:
                self._goal = f"{self._goal} (Correction: {clean})"
            else:
                self._goal = clean
            self._goal_version += 1
            self._paused = False
            if transcript:
                self._last_transcript = transcript.strip()
            self._updated_at_ms = time.time() * 1000.0
            self._changed.notify_all()
            return self._goal_version

    def pause(self, *, transcript: str = "") -> int:
        with self._changed:
            self._paused = True
            self._goal_version += 1
            if transcript:
                self._last_transcript = transcript.strip()
            self._updated_at_ms = time.time() * 1000.0
            self._changed.notify_all()
            return self._goal_version

    def pause_if_version(self, expected_version: int, *, transcript: str = "") -> bool:
        """Atomically pause only if `goal_version` has not advanced past `expected_version`."""
        with self._changed:
            if self._stopped or self._goal_version != expected_version:
                return False
            self._paused = True
            self._goal_version += 1
            if transcript:
                self._last_transcript = transcript.strip()
            self._updated_at_ms = time.time() * 1000.0
            self._changed.notify_all()
            return True

    def resume(self, *, transcript: str = "") -> int:
        with self._changed:
            self._paused = False
            if transcript:
                self._last_transcript = transcript.strip()
            self._updated_at_ms = time.time() * 1000.0
            self._changed.notify_all()
            return self._goal_version

    def stop(self, *, transcript: str = "") -> int:
        with self._changed:
            self._stopped = True
            self._paused = True
            self._goal_version += 1
            if transcript:
                self._last_transcript = transcript.strip()
            self._updated_at_ms = time.time() * 1000.0
            self._changed.notify_all()
            return self._goal_version

    def is_stale(self, version: int) -> bool:
        """True if goal changed, paused, or stopped since `version` was captured."""
        with self._lock:
            return self._stopped or self._paused or self._goal_version != version

    def wait_until_active(self, timeout: float | None = 1.0) -> ControlSnapshot:
        """Wait until there is a non-empty unpaused goal or stop is requested."""
        deadline = None if timeout is None else time.monotonic() + timeout
        with self._changed:
            while not self._stopped and (self._paused or not self._goal):
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        break
                    self._changed.wait(timeout=rem)
                else:
                    self._changed.wait()
            return ControlSnapshot(
                goal=self._goal,
                goal_version=self._goal_version,
                paused=self._paused,
                stopped=self._stopped,
                last_transcript=self._last_transcript,
                updated_at_ms=self._updated_at_ms,
            )
