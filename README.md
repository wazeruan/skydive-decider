# skydive-decider

Skydive-style real-time macOS computer-use prototype pairing **30 FPS `ScreenCaptureKit` video frames** + a **size-1 latest-frame overwrite mailbox** with **Perplexity Decider models** (`perplexity/pplx-decider-flash-v1.3:free`) via OpenRouter’s **Decisions API** (`POST /api/v1/decisions`).

## Architecture

1. **Capture (`native/sc_stream.swift` + `capture.py`)**: Native macOS `ScreenCaptureKit` (`SCStream`) captures the display at 30 FPS and streams binary-framed JPEGs (`SKDV` packets) to Python (with `screencapture` CLI and synthetic 30 FPS fallbacks).
2. **Overwrite Mailbox (`mailbox.py`)**: Size-1 drop-oldest slot so 30 FPS capture never builds up a FIFO queue while the model runs at ~2–5 Hz.
3. **Dual Target Mapping (`ax_tree.py` + `overlay.py`)**: Extracts clickable macOS Accessibility (`AXUIElement`) targets with incremental diffs, or falls back to a numbered spatial grid (`6×8 = 48` cells ≤ Decider’s 255-choice cap) drawn directly onto the frame.
4. **Single-Forward-Pass Decision Model (`decider.py`)**: Sends the live annotated frame (`image_url` in `state`) + choices to OpenRouter’s `/api/v1/decisions` endpoint (`completion_tokens = 0`) for calibrated action probabilities + `task_complete` (`noul`) probability.
5. **Safe Executor (`executor.py`)**: Dry-run by default; pass `--execute` for live `CGEvent` clicks/scrolls with Escape-key and physical-mouse preemption.

## Quick Start

```bash
uv sync
cp .env.example .env
# Add your OPENROUTER_API_KEY to .env
```

### 1. Probe local 30 FPS capture + overwrite mailbox (no API key needed)
```bash
uv run skydive-decider probe-capture --source auto --fps 30 --seconds 3
```

### 2. Test full pipeline offline (synthetic 30 FPS + mock decider)
```bash
uv run skydive-decider run --goal "Click Settings" --source synthetic --mode grid --mock --max-ticks 6
```

### 3. Test live with Perplexity Decider Flash V1.3 on OpenRouter (dry-run)
```bash
uv run skydive-decider run \
  --goal "Click the search bar" \
  --source auto \
  --mode auto \
  --model perplexity/pplx-decider-flash-v1.3:free \
  --max-ticks 8 \
  --save-frames outputs/frames \
  --log-jsonl outputs/run.jsonl
```

Add `--execute` only when you want live clicks (press `Esc` or move your physical mouse to immediately preempt).
