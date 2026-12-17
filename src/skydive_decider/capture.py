"""Live macOS screen capture producers feeding LatestFrameMailbox.

Primary producer: native Swift ScreenCaptureKit (SCStream) running at 30 FPS
and streaming binary-framed JPEGs into the size-1 overwrite mailbox.
Fallbacks: `screencapture` CLI loop and a deterministic synthetic 30 FPS stream
for offline unit tests and API latency benchmarking.
"""

from __future__ import annotations

import io
import os
import re
import struct
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from skydive_decider.mailbox import Frame, LatestFrameMailbox

MAGIC = b"SKDV"
HEADER_FMT = ">4sQIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)  # 24 bytes


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def ensure_sc_stream_binary(root: Path | None = None) -> Path:
    """Compile native/sc_stream.swift into native/bin/sc_stream if needed."""
    base = root or project_root()
    src = base / "native" / "sc_stream.swift"
    bin_dir = base / "native" / "bin"
    binary = bin_dir / "sc_stream"
    if not src.exists():
        raise FileNotFoundError(f"Missing Swift capture source: {src}")

    if binary.exists() and binary.stat().st_mtime >= src.stat().st_mtime:
        return binary

    bin_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "swiftc",
        "-O",
        "-parse-as-library",
        str(src),
        "-o",
        str(binary),
        "-framework",
        "ScreenCaptureKit",
        "-framework",
        "CoreMedia",
        "-framework",
        "CoreVideo",
        "-framework",
        "CoreImage",
        "-framework",
        "ImageIO",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile sc_stream.swift:\n{res.stderr}")
    return binary


def _read_exact(stream, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


class ScreenCaptureKitProducer:
    """Runs native Swift ScreenCaptureKit at target FPS and feeds LatestFrameMailbox."""

    def __init__(
        self,
        mailbox: LatestFrameMailbox,
        *,
        fps: int = 30,
        max_width: int = 1280,
        quality: float = 0.72,
    ) -> None:
        self.mailbox = mailbox
        self.fps = fps
        self.max_width = max_width
        self.quality = quality
        self._proc: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.display_width: int = 0
        self.display_height: int = 0
        self.last_error: str | None = None
        self._ready = threading.Event()

    def start(self) -> None:
        if sys.platform != "darwin":
            raise RuntimeError("ScreenCaptureKit is only supported on macOS.")
        binary = ensure_sc_stream_binary()
        cmd = [
            str(binary),
            "--fps",
            str(self.fps),
            "--width",
            str(self.max_width),
            "--quality",
            f"{self.quality:.2f}",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

        # Wait briefly for READY or early permission failure
        self._ready.wait(timeout=4.0)
        rc = self._proc.poll()
        if (self.last_error or (rc is not None and rc != 0)) and self.mailbox.stats().received == 0:
            err = self.last_error or f"sc_stream exited with status {rc}"
            self.stop()
            raise RuntimeError(err)

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in self._proc.stderr:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            m = re.search(r"display=(\d+)x(\d+)", line)
            if m:
                self.display_width = int(m.group(1))
                self.display_height = int(m.group(2))
                self._ready.set()
            elif line.startswith("ERROR:") or "stopped with error" in line:
                self.last_error = line
                self._ready.set()

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        stdout = self._proc.stdout
        seq = 0
        while not self._stop.is_set():
            hdr = _read_exact(stdout, HEADER_SIZE)
            if hdr is None:
                break
            magic, ts_ms, width, height, payload_len = struct.unpack(HEADER_FMT, hdr)
            if magic != MAGIC or payload_len == 0 or payload_len > 25_000_000:
                self.last_error = f"Invalid stream framing (magic={magic!r}, len={payload_len})"
                break
            payload = _read_exact(stdout, payload_len)
            if payload is None:
                break
            seq += 1
            self.mailbox.put(
                Frame(
                    seq=seq,
                    timestamp_ms=float(ts_ms),
                    width=width,
                    height=height,
                    jpeg_bytes=payload,
                    display_width=self.display_width or width,
                    display_height=self.display_height or height,
                )
            )
            self._ready.set()

    def stop(self) -> None:
        self._stop.set()
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=2.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.5)
            self._stderr_thread = None


class ScreencaptureFallbackProducer:
    """Fallback macOS producer using `/usr/sbin/screencapture` CLI."""

    def __init__(
        self,
        mailbox: LatestFrameMailbox,
        *,
        fps: int = 5,
        max_width: int = 1280,
        quality: int = 72,
    ) -> None:
        self.mailbox = mailbox
        self.fps = fps
        self.max_width = max_width
        self.quality = quality
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        seq = 0
        interval = 1.0 / max(1, self.fps)
        with tempfile.TemporaryDirectory(prefix="skydive_cap_") as tmpdir:
            path = os.path.join(tmpdir, "frame.jpg")
            while not self._stop.is_set():
                t0 = time.monotonic()
                res = subprocess.run(
                    ["/usr/sbin/screencapture", "-x", "-C", "-t", "jpg", path],
                    capture_output=True,
                )
                if res.returncode == 0 and os.path.exists(path):
                    with Image.open(path) as img:
                        disp_w, disp_h = img.size
                        if disp_w > self.max_width:
                            scale = self.max_width / disp_w
                            resized = img.resize(
                                (self.max_width, int(disp_h * scale)),
                                Image.Resampling.BILINEAR,
                            )
                        else:
                            resized = img
                        out = io.BytesIO()
                        resized.convert("RGB").save(out, format="JPEG", quality=self.quality)
                        w, h = resized.size
                    seq += 1
                    self.mailbox.put(
                        Frame(
                            seq=seq,
                            timestamp_ms=time.time() * 1000.0,
                            width=w,
                            height=h,
                            jpeg_bytes=out.getvalue(),
                            display_width=disp_w,
                            display_height=disp_h,
                        )
                    )
                sleep_s = interval - (time.monotonic() - t0)
                if sleep_s > 0:
                    self._stop.wait(timeout=sleep_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None


class SyntheticFrameProducer:
    """Deterministic 30 FPS synthetic desktop stream for testing & benchmarking."""

    def __init__(
        self,
        mailbox: LatestFrameMailbox,
        *,
        fps: int = 30,
        width: int = 960,
        height: int = 540,
    ) -> None:
        self.mailbox = mailbox
        self.fps = fps
        self.width = width
        self.height = height
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        seq = 0
        interval = 1.0 / max(1, self.fps)
        font = ImageFont.load_default()
        while not self._stop.is_set():
            t0 = time.monotonic()
            seq += 1
            img = Image.new("RGB", (self.width, self.height), (24, 28, 36))
            draw = ImageDraw.Draw(img)
            # Mock browser bar + two buttons ("Settings", "Submit") + moving badge
            draw.rectangle([0, 0, self.width, 48], fill=(38, 44, 58))
            draw.text((16, 18), f"Synthetic macOS Desktop  |  frame={seq}", fill=(230, 235, 245), font=font)

            # Button A (top-right): Settings
            draw.rectangle([740, 80, 910, 140], fill=(59, 130, 246), outline=(147, 197, 253), width=2)
            draw.text((795, 104), "Settings", fill=(255, 255, 255), font=font)

            # Button B (bottom-left): Submit
            draw.rectangle([80, 380, 260, 445], fill=(34, 197, 94), outline=(134, 239, 172), width=2)
            draw.text((145, 407), "Submit", fill=(10, 25, 15), font=font)

            # Animated pulse dot so consecutive frames visually evolve
            dot_x = 80 + ((seq * 14) % (self.width - 160))
            draw.ellipse([dot_x - 10, 250, dot_x + 10, 270], fill=(250, 204, 21))

            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            self.mailbox.put(
                Frame(
                    seq=seq,
                    timestamp_ms=time.time() * 1000.0,
                    width=self.width,
                    height=self.height,
                    jpeg_bytes=buf.getvalue(),
                    display_width=self.width,
                    display_height=self.height,
                )
            )
            sleep_s = interval - (time.monotonic() - t0)
            if sleep_s > 0:
                self._stop.wait(timeout=sleep_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
