"""Real-time voice input, direct OS command parsing, echo suppression & OpenRouter audio client.

Supports three live steering backends:
- `openrouter`: macOS AVAudioEngine VAD -> 16 kHz PCM WAV -> OpenRouter free
  multimodal audio model (`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`).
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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote_plus

import httpx

from skydive_decider.capture import project_root
from skydive_decider.executor import APP_ALIASES, resolve_app_name
from skydive_decider.state import DirectAction, LiveControlState

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_VOICE_MODEL = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"

_STOP_WORDS = frozenset({"stop", "quit", "exit", "cancel", "abort", "halt"})
_PAUSE_WORDS = frozenset({"pause", "hold", "freeze", "wait"})
_RESUME_WORDS = frozenset({"resume", "continue", "go", "unpause", "start"})
_STEER_PREFIXES = ("no ", "no,", "wait ", "wait,", "instead", "actually", "not that", "click the other")

KNOWN_SITES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "gmail": "https://mail.google.com",
    "github": "https://github.com",
    "chatgpt": "https://chatgpt.com",
    "openrouter": "https://openrouter.ai",
    "arxiv": "https://arxiv.org",
    "reddit": "https://www.reddit.com",
    "wikipedia": "https://en.wikipedia.org",
    "notion": "https://www.notion.so",
    "bilibili": "https://www.bilibili.com",
    "google scholar": "https://scholar.google.com",
    "scholar": "https://scholar.google.com",
    "x": "https://x.com",
    "twitter": "https://x.com",
}

_DOMAIN_RE = re.compile(r"\b([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/[^\s]*)?)\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class VoiceCommand:
    intent: str  # "set_goal" | "steer" | "pause" | "resume" | "stop" | "noop"
    goal: str
    transcript: str
    reply: str = ""
    voice_ms: float = 0.0
    model: str = "local"
    direct_actions: tuple[DirectAction, ...] = field(default_factory=tuple)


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


def _parse_single_clause(clause: str) -> DirectAction | None:
    """Try to parse one short spoken clause into a direct OS action."""
    c = " ".join(clause.strip().strip(".,!?").split())
    low = c.lower()
    if not low:
        return None

    # 1. Search on YouTube / Google
    m_yt = re.match(r"^(?:search(?: for)?|find|look up)\s+(.+?)\s+(?:on|in)\s+youtube$", low)
    if not m_yt:
        m_yt = re.match(r"^youtube\s+(?:search(?: for)?\s+)?(.+)$", low)
    if m_yt:
        q = m_yt.group(1).strip()
        return DirectAction("open_url", f"https://www.youtube.com/results?search_query={quote_plus(q)}")

    m_gg = re.match(r"^(?:search(?: for)?|look up)\s+(.+?)\s+(?:on|in)\s+google$", low)
    if not m_gg:
        m_gg = re.match(r"^google\s+(.+)$", low)
    if m_gg:
        q = m_gg.group(1).strip()
        return DirectAction("open_url", f"https://www.google.com/search?q={quote_plus(q)}")

    # 2. Direct scroll / hotkeys
    if low in {"scroll down", "page down"}:
        return DirectAction("scroll", "down")
    if low in {"scroll up", "page up"}:
        return DirectAction("scroll", "up")
    if low in {"press enter", "hit enter", "enter", "press return"}:
        return DirectAction("hotkey", "enter")
    if low in {"new tab", "open new tab"}:
        return DirectAction("hotkey", "cmd+t")
    if low in {"close tab", "close this tab"}:
        return DirectAction("hotkey", "cmd+w")
    if low in {"address bar", "focus address bar", "url bar"}:
        return DirectAction("hotkey", "cmd+l")

    # 3. Direct typing: "type hello world"
    m_type = re.match(r"^type\s+(.+)$", c, flags=re.IGNORECASE)
    if m_type:
        txt = m_type.group(1).strip()
        press_enter = False
        if txt.lower().endswith(" and press enter"):
            txt = txt[: -len(" and press enter")].strip()
            press_enter = True
        return DirectAction("type_text", txt, extra="enter" if press_enter else "")

    # 4. Open/go to website or macOS app
    m_open = re.match(
        r"^(?:open|launch|start|switch to|go to|visit|navigate to)\s+(?:the\s+)?(.+)$",
        low,
    )
    if m_open:
        target_raw = m_open.group(1).strip().strip(".,!?")
        target = re.sub(
            r"\s+(?:app|application|browser|program|client|window|website|web\s+site|site|homepage|page)$",
            "",
            target_raw,
            flags=re.IGNORECASE,
        ).strip()
        if target in KNOWN_SITES:
            return DirectAction("open_url", KNOWN_SITES[target])
        if target in APP_ALIASES:
            return DirectAction("open_app", APP_ALIASES[target])
        dm = _DOMAIN_RE.search(target_raw)
        if dm:
            return DirectAction("open_url", f"https://{dm.group(1)}")
        # Generic "open <AppName>" (short 1-2 word app name, not "open the first video")
        words = target.split()
        if 1 <= len(words) <= 2 and not any(
            w in {"first", "second", "third", "video", "link", "button", "tab", "file", "menu", "page"}
            for w in words
        ):
            orig_target = re.sub(
                r"^(?:open|launch|start|switch to|go to|visit|navigate to)\s+(?:the\s+)?",
                "",
                c,
                flags=re.IGNORECASE,
            ).strip()
            return DirectAction("open_app", resolve_app_name(orig_target))

    return None


def parse_direct_os_actions(text: str) -> tuple[list[DirectAction], str]:
    """Split a goal into leading instant OS actions + optional visual follow-up goal.

    Examples:
    - "Open Chrome" -> ([open_app("Google Chrome")], "")
    - "Open Chrome and go to YouTube" -> ([open_app("Google Chrome"), open_url("https://www.youtube.com")], "")
    - "Open YouTube and click the first video" -> ([open_url("https://www.youtube.com")], "click the first video")
    - "Click the blue Settings button" -> ([], "Click the blue Settings button")
    """
    clean = " ".join(text.strip().split())
    if not clean:
        return [], ""

    clauses = [c.strip() for c in re.split(r"\s+(?:and then|then|and)\s+", clean, flags=re.IGNORECASE) if c.strip()]
    actions: list[DirectAction] = []
    remaining: list[str] = []

    for idx, clause in enumerate(clauses):
        if remaining:
            remaining.append(clause)
            continue
        act = _parse_single_clause(clause)
        if act is not None:
            actions.append(act)
        else:
            remaining.extend(clauses[idx:])
            break

    follow_up = " and ".join(remaining).strip()
    return actions, follow_up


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

    # Check direct OS actions first (e.g. "Open Chrome", "Open YouTube and click first video")
    actions, follow_up = parse_direct_os_actions(clean)
    if actions:
        summary = ", ".join(f"{a.kind}({a.arg})" for a in actions)
        reply = f"Opening {actions[-1].arg}" if actions[-1].kind in {"open_app", "open_url"} else "Done."
        return VoiceCommand(
            intent="set_goal",
            goal=follow_up,
            transcript=clean,
            reply=reply[:60],
            model="local",
            direct_actions=tuple(actions),
        )

    if current_goal and any(low.startswith(pfx) for pfx in _STEER_PREFIXES):
        return VoiceCommand(
            intent="steer",
            goal=clean,
            transcript=clean,
            reply="Adjusting.",
            model="local",
        )
    return VoiceCommand(
        intent="set_goal",
        goal=clean,
        transcript=clean,
        reply="Got it.",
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
        '  "reply": ultra-short <=5 word confirmation\n'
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
        cmd = parse_local_transcript(content, current_goal=current_goal)
        return VoiceCommand(
            intent=cmd.intent,
            goal=cmd.goal,
            transcript=cmd.transcript,
            reply=cmd.reply,
            voice_ms=voice_ms,
            model=model,
            direct_actions=cmd.direct_actions,
        )

    intent = str(parsed.get("intent") or "noop").strip().lower()
    if intent not in {"set_goal", "steer", "pause", "resume", "stop", "noop"}:
        intent = "set_goal" if parsed.get("goal") else "noop"
    transcript = str(parsed.get("transcript") or "").strip()
    goal = str(parsed.get("goal") or "").strip() or transcript
    reply = str(parsed.get("reply") or "").strip()

    direct_actions: tuple[DirectAction, ...] = ()
    final_goal = goal if intent in {"set_goal", "steer", "resume"} else ""
    if intent == "set_goal" and final_goal:
        acts, follow_up = parse_direct_os_actions(final_goal)
        if acts:
            direct_actions = tuple(acts)
            final_goal = follow_up

    return VoiceCommand(
        intent=intent,
        goal=final_goal,
        transcript=transcript,
        reply=reply,
        voice_ms=voice_ms,
        model=model,
        direct_actions=direct_actions,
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
    """Speaks brief agent replies via macOS `say` with echo-window tracking."""

    def __init__(self, *, enabled: bool = False, echo_cooldown_s: float = 0.85) -> None:
        self.enabled = enabled and sys.platform == "darwin"
        self.echo_cooldown_s = echo_cooldown_s
        self._proc: subprocess.Popen[bytes] | None = None
        self._lock = threading.Lock()
        self._speaking_until_mono: float = 0.0
        self._last_spoken_norm: str = ""
        self._last_spoken_mono: float = 0.0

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
            self._speaking_until_mono = max(
                self._speaking_until_mono,
                time.monotonic() + self.echo_cooldown_s,
            )

    def speak(self, text: str) -> None:
        clean = text.strip()
        if not self.enabled or not clean:
            return
        with self._lock:
            self._stop_locked()
            self._last_spoken_norm = re.sub(r"[^a-z0-9 ]+", "", clean.lower()).strip()
            self._last_spoken_mono = time.monotonic()
            # Estimate speaking duration + cooldown; waiter thread refines exact end time
            self._speaking_until_mono = self._last_spoken_mono + max(1.2, len(clean) * 0.07) + self.echo_cooldown_s
            try:
                proc = subprocess.Popen(
                    ["/usr/bin/say", "-r", "210", clean],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                self._proc = proc
                threading.Thread(target=self._watch_proc, args=(proc,), daemon=True).start()
            except Exception:
                self._proc = None

    def _watch_proc(self, proc: subprocess.Popen[bytes]) -> None:
        try:
            proc.wait()
        except Exception:
            pass
        with self._lock:
            if self._proc is proc:
                self._proc = None
                self._speaking_until_mono = time.monotonic() + self.echo_cooldown_s

    def is_likely_echo(self, heard_text: str) -> bool:
        """True if mic likely picked up our own `say` output."""
        if not self.enabled:
            return False
        now = time.monotonic()
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return True
            if now < self._speaking_until_mono:
                return True
            if self._last_spoken_norm and (now - self._last_spoken_mono) < 3.5:
                norm = re.sub(r"[^a-z0-9 ]+", "", heard_text.lower()).strip()
                if norm and (norm in self._last_spoken_norm or self._last_spoken_norm in norm):
                    return True
            return False

    def stop(self) -> None:
        with self._lock:
            self._stop_locked()


def apply_voice_command(state: LiveControlState, cmd: VoiceCommand) -> None:
    """Apply a structured VoiceCommand onto LiveControlState (bumping fence version)."""
    if cmd.direct_actions:
        state.enqueue_actions(
            list(cmd.direct_actions),
            follow_up_goal=cmd.goal,
            transcript=cmd.transcript,
        )
    elif cmd.intent == "set_goal" and cmd.goal:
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
    """Background voice/text steering thread with echo & duplicate suppression."""

    def __init__(
        self,
        *,
        backend: str,  # "openrouter" | "local" | "text"
        control_state: LiveControlState,
        voice_client: OpenRouterVoiceClient | None = None,
        speaker: NonBlockingSpeaker | None = None,
        allow_os_shortcuts: bool = False,
        dedup_window_s: float = 3.0,
        on_command: Callable[[VoiceCommand], None] | None = None,
        on_error: Callable[[str], None] | None = None,
    ) -> None:
        self.backend = backend
        self.control_state = control_state
        self.voice_client = voice_client
        self.speaker = speaker
        self.allow_os_shortcuts = allow_os_shortcuts
        self.dedup_window_s = dedup_window_s
        self.on_command = on_command
        self.on_error = on_error
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._ready = threading.Event()
        self.last_error: str | None = None
        self._last_cmd_key: tuple[str, str, tuple[DirectAction, ...]] | None = None
        self._last_cmd_mono: float = 0.0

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
                if not text:
                    continue
                if self.speaker and self.speaker.is_likely_echo(text):
                    continue
                cmd = parse_local_transcript(
                    text,
                    current_goal=self.control_state.snapshot().goal,
                )
                self._handle_command(cmd)
            elif etype == "partial" and self.backend == "local":
                text = str(evt.get("text", "")).strip()
                low = text.lower()
                if low in _STOP_WORDS:
                    self._handle_command(
                        VoiceCommand(intent="stop", goal="", transcript=low, reply="Stopping.", model="local-partial")
                    )
                elif low in _PAUSE_WORDS and not (self.speaker and self.speaker.is_likely_echo(text)):
                    self._handle_command(
                        VoiceCommand(intent="pause", goal="", transcript=low, reply="Paused.", model="local-partial")
                    )
            elif etype == "utterance" and self.backend == "openrouter":
                if self.speaker and self.speaker.is_likely_echo(""):
                    continue
                wav_b64 = str(evt.get("wav_base64", ""))
                if wav_b64 and self.voice_client is not None:
                    try:
                        wav_bytes = base64.b64decode(wav_b64)
                        cmd = self.voice_client.interpret_wav(
                            wav_bytes,
                            current_goal=self.control_state.snapshot().goal,
                        )
                        if self.speaker and self.speaker.is_likely_echo(cmd.transcript):
                            continue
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
        if cmd.intent == "noop":
            return
        # In pure-visual Skydive mode, keep everything as a visual goal (no open -a shortcuts)
        if not self.allow_os_shortcuts and cmd.direct_actions:
            visual_goal = (
                cmd.transcript
                or cmd.goal
                or " and ".join(f"{a.kind.replace('_', ' ')} {a.arg}" for a in cmd.direct_actions)
            )
            cmd = VoiceCommand(
                intent="set_goal" if cmd.intent == "set_goal" else cmd.intent,
                goal=visual_goal,
                transcript=cmd.transcript,
                reply=cmd.reply or "On it.",
                voice_ms=cmd.voice_ms,
                model=cmd.model,
                direct_actions=(),
            )
        # Deduplicate repeated identical transcripts inside dedup_window_s
        now = time.monotonic()
        key = (cmd.intent, cmd.goal.lower().strip(), cmd.direct_actions)
        if (
            self.backend != "text"
            and cmd.intent not in {"stop", "pause"}
            and key == self._last_cmd_key
            and (now - self._last_cmd_mono) < self.dedup_window_s
        ):
            return
        self._last_cmd_key = key
        self._last_cmd_mono = now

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
