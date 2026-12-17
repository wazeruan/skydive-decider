# skydive-decider

Skydive-style real-time macOS computer-use prototype combining **voice control** + **30 FPS `ScreenCaptureKit` video frames** + a **size-1 overwrite mailbox** + **Perplexity Decider Flash V1.3** (`perplexity/pplx-decider-flash-v1.3:free`) via OpenRouter’s **Decisions API**.

## Architecture

1. **Live Capture (`native/sc_stream.swift` + `capture.py`)**: Native macOS `ScreenCaptureKit` (`SCStream`) captures the display at 30 FPS and streams binary-framed JPEGs (`SKDV` packets) to Python (with `screencapture` CLI and synthetic 30 FPS fallbacks).
2. **Overwrite Mailbox (`mailbox.py`)**: Size-1 drop-oldest slot so 30 FPS capture never builds up a FIFO queue while the cloud decision model runs at ~2–5 Hz.
3. **Full-Duplex Voice & Goal Fencing (`native/voice_stream.swift`, `voice.py`, `state.py`)**:
   - `--voice openrouter`: macOS `AVAudioEngine` RMS VAD records spoken utterances as 16 kHz PCM WAVs and sends them to OpenRouter’s free **`nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`** audio model (`input_audio`) for structured intent + goal steering.
   - `--voice local`: macOS on-device `SFSpeechRecognizer` (<100 ms streaming transcripts, \$0, instant barge-in `stop`/`pause`).
   - `--voice text`: interactive terminal steering while live frames run.
   - `LiveControlState` increments `goal_version` on every spoken command or interruption so stale in-flight Decider actions are fenced and discarded.
4. **Dual Target Mapping (`ax_tree.py` + `overlay.py`)**: Extracts clickable macOS Accessibility (`AXUIElement`) targets with incremental diffs, or falls back to a numbered spatial grid (`6×8 = 48` cells ≤ Decider’s 255-choice cap) drawn directly onto the frame.
5. **Single-Forward-Pass Decision Model (`decider.py`)**: Sends the live annotated frame (`image_url` in `state`) + choices to OpenRouter’s `/api/v1/decisions` endpoint (`completion_tokens = 0`) for calibrated action probabilities + `task_complete` (`noul`) probability.
6. **Safe Executor (`executor.py`)**: Dry-run by default; pass `--execute` for live `CGEvent` clicks/scrolls with Escape-key, spoken `"stop"`, and physical-mouse preemption.

## Quick Start

```bash
uv sync
cp .env.example .env
# Add your OPENROUTER_API_KEY to .env
```

### 1. End-to-end live Voice → 30 FPS Frame → Decider test (no mic/TCC needed)
```bash
uv run skydive-decider test-voice-loop
```
Synthesizes real spoken WAVs, sends them to `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, runs live 30 FPS frames through `perplexity/pplx-decider-flash-v1.3:free`, and injects a mid-flight spoken correction to test goal fencing.

### 2. Live desktop + live microphone voice control (dry-run)
```bash
# Using OpenRouter free Nemotron audio model:
uv run skydive-decider run --source sckit --mode auto --voice openrouter --continuous --speak --max-ticks 30

# Or using local on-device macOS Speech.framework (<100 ms):
uv run skydive-decider run --source sckit --mode auto --voice local --continuous --speak --max-ticks 30
```

Add `--execute` only when you want live clicks (press `Esc`, say `"stop"`, or move your physical mouse to preempt immediately).
