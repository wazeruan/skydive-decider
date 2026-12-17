"""Real-time voice input & steering controllers for skydive-decider.

Supports three live steering backends:
- `openrouter`: macOS AVAudioEngine VAD -> 16 kHz PCM WAV -> OpenRouter free
  multimodal audio model (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`)
  returning structured intent + updated desktop goal.
- `local`: macOS on-device SFSpeechRecognizer streaming transcripts (<100 ms, $0).
- `text`: interactive terminal lines while the live video/Decider loop runs.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from skydive_decider.capture import project_root
from skydive_decider.state import LiveControlState

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_VOICE_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

_STOP_WORDS = frozenset({"stop", "quit", "exit", "cancel", "abort", "halt"})
_PAUSE_WORDS = frozenset({"pause", "hold", "freeze", "wait"})
_RESUME_WORDS = frozenset({"resume", "continue", "go", "unpause", "start"})
_STEER_PREFIXES = ("no ", "no,", "wait ", "wait,", "instead", "actually", "not that", "click the other")


@dataclass(frozen=True, slots=True)
class VoiceCommand:
    intent: str  # "set_goal" | "steer" | "pause" | "resume" | "stop" | "noop"
    goal: str
    transcript: str
    reply: str = ""
    voice_ms: float = 0.0
    model: str = "local"


def ensure_voice_stream_binary(root: Path | None = None) -> Path:
    """Compile native/voice_stream.swift into native/bin/voice_stream if needed."""
    base = root or project_root()
    src = base / "native" / "voice_stream.swift"
    bin_dir = base / "native" / "bin"
    binary = bin_dir / "voice_stream"
    if not src.exists():
        raise FileNotFoundError(f"Missing Swift voice source: {src}")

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
        "AVFoundation",
        "-framework",
        "Speech",
        "-framework",
        "Foundation",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed to compile voice_stream.swift:\n{res.stderr}")
    return binary


def parse_local_transcript(text: str, *, current_goal: str = "") -> VoiceCommand:
    """Interpret a plain transcript into a structured desktop control command."""
    clean = " ".join(text.strip().split())
    if not clean:
        return VoiceCommand(intent="noop", goal="", transcript="", model="local")

    low = clean.lower().strip(" .,!?")
    if low in _STOP_WORDS or low.startswith("stop "):
        return VoiceCommand(intent="stop", goal="", transcript=clean, reply="Stopping.", model="local")
    if low in _PAUSE_WORDS:
        return VoiceCommand(intent="pause", goal="", transcript=clean, reply="Paused.", model="local")
    if low in _RESUME_WORDS:
        return VoiceCommand(intent="resume", goal=current_goal, transcript=clean, reply="Resuming.", model="local")

    if current_goal and any(low.startswith(pfx) for pfx in _STEER_PREFIXES):
        return VoiceCommand(
            intent="steer",
            goal=clean,
            transcript=clean,
            reply="Got it, adjusting.",
            model="local",
        )
    return VoiceCommand(
        intent="set_goal",
        goal=clean,
        transcript=clean,
        reply=f"On it: {clean[:60]}",
        model="local",
    )


def build_voice_payload(
    *,
    model: str,
    wav_bytes: bytes,
    current_goal: str,
) -> dict[str, Any]:
    """Build an OpenRouter /api/v1/chat/completions multimodal input_audio request."""
    b64_wav = base64.b64encode(wav_bytes).decode("ascii")
    system_prompt = (
        "You are the fast voice command interpreter for a real-time macOS desktop agent.\n"
        "Listen to the user's audio and output ONLY a compact JSON object with keys:\n"
        '  "intent": one of "set_goal", "steer", "pause", "resume", "stop", "noop"\n'
        '  "transcript": exact brief transcription of what the user said\n'
        '  "goal": clear actionable desktop goal (empty if pause/resume/stop/noop)\n'
        '  "reply": ultra-short <=6 word confirmation\n'
        "Rules: Use 'steer' if the user is correcting an active goal; 'set_goal' for a new task; "
        "'stop' if they say stop/quit/cancel; 'pause' if they say pause/hold. Output JSON only."
    )
    user_context = f"Current active goal: {current_goal or '(none)'}"

    return {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 180,
        "reasoning": {"effort": "none"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_context},
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": b64_wav,
                            "format": "wav",
                        },
                    },
                ],
            },
        ],
    }


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Extract the first JSON object from model text (stripping think tags/fences)."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None


def parse_voice_response(
    data: dict[str, Any],
    *,
    voice_ms: float,
    current_goal: str,
    model: str,
) -> VoiceCommand:
    choices = data.get("choices") or []
    content = ""
    if choices:
        msg = choices[0].get("message") or {}
        raw_content = msg.get("content")
        if isinstance(raw_content, str):
            content = raw_content
        elif isinstance(raw_content, list):
            content = " ".join(
                str(p.get("text", "")) for p in raw_content if isinstance(p, dict)
            )

    parsed = _extract_json_object(content)
    if parsed is None:
        # Graceful fallback: treat plain text output as a transcript
        cmd = parse_local_transcript(content, current_goal=current_goal)
        return VoiceCommand(
            intent=cmd.intent,
            goal=cmd.goal,
            transcript=cmd.transcript,
            reply=cmd.reply,
            voice_ms=voice_ms,
            model=model,
        )

    intent = str(parsed.get("intent") or "noop").strip().lower()
    if intent not in {"set_goal", "steer", "pause", "resume", "stop", "noop"}:
        intent = "set_goal" if parsed.get("goal") else "noop"
    transcript = str(parsed.get("transcript") or "").strip()
    goal = str(parsed.get("goal") or "").strip() or transcript
    reply = str(parsed.get("reply") or "").strip()
    return VoiceCommand(
        intent=intent,
        goal=goal if intent in {"set_goal", "steer", "resume"} else "",
        transcript=transcript,
        reply=reply,
        voice_ms=voice_ms,
        model=model,
    )


class OpenRouterVoiceClient:
    """OpenRouter multimodal audio client (default: Nemotron 3 Nano Omni free)."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_VOICE_MODEL,
        endpoint: str = OPENROUTER_CHAT_URL,
        timeout: float = 25.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouterVoiceClient")
        self.model = model
        self.endpoint = endpoint
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/wazeruan/skydive-decider",
                "X-Title": "skydive-decider",
            },
            limits=httpx.Limits(max_keepalive_connections=2, max_connections=4),
            transport=transport,
        )

    def interpret_wav(self, wav_bytes: bytes, *, current_goal: str = "") -> VoiceCommand:
        payload = build_voice_payload(
            model=self.model,
            wav_bytes=wav_bytes,
            current_goal=current_goal,
        )
        t0 = time.perf_counter()
        resp = self._client.post(self.endpoint, json=payload)
        voice_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(
                f"OpenRouter Voice API error {resp.status_code}: {resp.text[:500]}"
            )
        return parse_voice_response(
            resp.json(),
            voice_ms=voice_ms,
            current_goal=current_goal,
            model=self.model,
        )

    def close(self) -> None:
        self._client.close()


def synthesize_test_wav(text: str) -> bytes:
    """Generate a 16 kHz mono 16-bit PCM WAV of spoken English using macOS `say` + `afconvert`."""
    if sys.platform != "darwin":
        raise RuntimeError("synthesize_test_wav requires macOS `say` and `afconvert`")
    with tempfile.TemporaryDirectory(prefix="skydive_tts_") as tmpdir:
        aiff = os.path.join(tmpdir, "speech.aiff")
        wav = os.path.join(tmpdir, "speech.wav")
        r1 = subprocess.run(["/usr/bin/say", "-o", aiff, text], capture_output=True, text=True)
        if r1.returncode != 0:
            raise RuntimeError(f"`say` failed: {r1.stderr}")
        r2 = subprocess.run(
            ["/usr/bin/afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", aiff, wav],
            capture_output=True,
            text=True,
        )
        if r2.returncode != 0:
            raise RuntimeError(f"`afconvert` failed: {r2.stderr}")
        return Path(wav).read_bytes()


class NonBlockingSpeaker:
    """Speaks brief agent replies via macOS `say` without blocking the decision loop."""

    def __init__(self, *, enabled: bool = False) -> None:
        self.enabled = enabled and sys.platform == "darwin"
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()

    def _stop_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=0.5)
            except Exception:
                try:
                    self._proc.kill()
                    self._proc.wait(timeout=0.5)
                except Exception:
                    pass
            self._proc = None

    def speak(self, text: str) -> None:
        if not self.enabled or not text.strip():
            return
        with self._lock:
            self._stop_locked()
            try:
                self._proc = subprocess.Popen(
                    ["/usr/bin/say", "-r", "210", text.strip()],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                self._proc = None

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()


def apply_voice_command(state: LiveControlState, cmd: VoiceCommand) -> None:
    """Apply a structured VoiceCommand onto LiveControlState (bumping fence version)."""
    if cmd.intent == "set_goal" and cmd.goal:
        state.set_goal(cmd.goal, transcript=cmd.transcript)
    elif cmd.intent == "steer" and cmd.goal:
        state.steer(cmd.goal, transcript=cmd.transcript)
    elif cmd.intent == "pause":
        state.pause(transcript=cmd.transcript)
    elif cmd.intent == "resume":
        state.resume(transcript=cmd.transcript)
    elif cmd.intent == "stop":
        state.stop(transcript=cmd.transcript)


class VoiceController:
    """Background voice/text steering thread updating LiveControlState in real time."""

    def __init__(
        self,
        *,
        backend: str,  # "openrouter" | "local" | "text"
        control_state: LiveControlState,
        voice_client: OpenRouterVoiceClient | None = None,
        speaker: NonBlockingSpeaker | None = None,
        on_command: Callable[[VoiceCommand], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.backend = backend
        self.control_state = control_state
        self.voice_client = voice_client
        self.speaker = speaker
        self.on_command = on_command
        self.on_error = on_error
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self.last_error: str | None = None

    def start(self) -> None:
        if self.backend == "text":
            self._thread = threading.Thread(target=self._run_text_loop, daemon=True)
            self._thread.start()
            return

        if self.backend == "openrouter" and self.voice_client is None:
            raise ValueError("OpenRouterVoiceClient is required when backend='openrouter'")

        binary = ensure_voice_stream_binary()
        swift_mode = "vad-wav" if self.backend == "openrouter" else "speech"
        self._proc = subprocess.Popen(
            [str(binary), "--mode", swift_mode],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()
        self._thread = threading.Thread(target=self._read_stdout, daemon=True)
        self._thread.start()

        self._ready.wait(timeout=4.0)
        rc = self._proc.poll()
        if self.last_error or (rc is not None and rc != 0):
            err = self.last_error or f"voice_stream exited with status {rc}"
            self.stop()
            raise RuntimeError(err)

    def _read_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        for raw in self._proc.stderr:
            line = raw.strip()
            if not line:
                continue
            if line.startswith("ERROR:"):
                self.last_error = line
                self._ready.set()
                if self.on_error:
                    self.on_error(line)

    def _read_stdout(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop.is_set():
                break
            line = line.strip()
            if not line:
                continue
            try:
                evt = json.loads(line)
            except json.JSONDecodeError:
                continue

            etype = evt.get("type")
            if etype == "ready":
                self._ready.set()
            elif etype == "final" and self.backend == "local":
                text = str(evt.get("text", "")).strip()
                if text:
                    cmd = parse_local_transcript(
                        text,
                        current_goal=self.control_state.snapshot().goal,
                    )
                    self._handle_command(cmd)
            elif etype == "partial" and self.backend == "local":
                # Instant barge-in stop/pause even on partial speech!
                low = str(evt.get("text", "")).strip().lower()
                if low in _STOP_WORDS:
                    self._handle_command(
                        VoiceCommand(intent="stop", goal="", transcript=low, reply="Stopping.", model="local-partial")
                    )
                elif low in _PAUSE_WORDS:
                    self._handle_command(
                        VoiceCommand(intent="pause", goal="", transcript=low, reply="Paused.", model="local-partial")
                    )
            elif etype == "utterance" and self.backend == "openrouter":
                wav_b64 = str(evt.get("wav_base64", ""))
                if wav_b64 and self.voice_client is not None:
                    try:
                        wav_bytes = base64.b64decode(wav_b64)
                        cmd = self.voice_client.interpret_wav(
                            wav_bytes,
                            current_goal=self.control_state.snapshot().goal,
                        )
                        self._handle_command(cmd)
                    except Exception as exc:
                        if self.on_error:
                            self.on_error(f"Voice API error: {exc}")

    def _run_text_loop(self) -> None:
        while not self._stop.is_set():
            line = sys.stdin.readline()
            if not line:
                break
            text = line.strip()
            if not text:
                continue
            cmd = parse_local_transcript(
                text,
                current_goal=self.control_state.snapshot().goal,
            )
            self._handle_command(cmd)

    def _handle_command(self, cmd: VoiceCommand) -> None:
        apply_voice_command(self.control_state, cmd)
        if self.on_command:
            self.on_command(cmd)
        if self.speaker and cmd.reply:
            self.speaker.speak(cmd.reply)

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
        if self._thread is not None and self.backend != "text":
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=1.5)
            self._stderr_thread = None
        if self.speaker is not None:
            self.speaker.stop()
