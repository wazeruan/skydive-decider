"""Command-line interface for skydive-decider."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.table import Table

from skydive_decider.ax_tree import extract_frontmost_elements
from skydive_decider.capture import (
    ScreenCaptureKitProducer,
    ScreencaptureFallbackProducer,
    SyntheticFrameProducer,
)
from skydive_decider.decider import DEFAULT_MODEL, MockDeciderClient, OpenRouterDeciderClient
from skydive_decider.executor import ActionExecutor
from skydive_decider.mailbox import LatestFrameMailbox
from skydive_decider.pipeline import PipelineSummary, RealTimeDecisionPipeline, TickMetrics

console = Console()


def _make_producer(
    source: str,
    mailbox: LatestFrameMailbox,
    *,
    fps: int,
    max_width: int,
):
    if source == "synthetic":
        return SyntheticFrameProducer(mailbox, fps=fps, width=min(max_width, 960), height=540)
    if source == "screencapture":
        return ScreencaptureFallbackProducer(mailbox, fps=min(fps, 10), max_width=max_width)
    if source == "sckit":
        return ScreenCaptureKitProducer(mailbox, fps=fps, max_width=max_width)
    # auto: prefer ScreenCaptureKit, fallback to screencapture CLI
    try:
        prod = ScreenCaptureKitProducer(mailbox, fps=fps, max_width=max_width)
        prod.start()
        return _AlreadyStartedProducer(prod)
    except Exception as exc:
        console.print(f"[yellow]ScreenCaptureKit unavailable ({exc}); falling back to screencapture CLI.[/yellow]")
        return ScreencaptureFallbackProducer(mailbox, fps=min(fps, 5), max_width=max_width)


class _AlreadyStartedProducer:
    def __init__(self, inner) -> None:
        self._inner = inner

    def start(self) -> None:
        pass

    def stop(self) -> None:
        self._inner.stop()


def _cmd_probe_capture(args: argparse.Namespace) -> int:
    mailbox = LatestFrameMailbox()
    producer = _make_producer(args.source, mailbox, fps=args.fps, max_width=args.width)
    console.print(f"[bold]Probing capture[/bold] (source={args.source}, target={args.fps} FPS, {args.seconds}s)...")
    t0 = time.perf_counter()
    samples = 0
    ages: list[float] = []
    sizes_kb: list[float] = []
    disp_w, disp_h = 0, 0
    try:
        producer.start()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < args.seconds:
            frame = mailbox.take(timeout=1.5)
            if frame is None:
                continue
            samples += 1
            ages.append(frame.age_ms)
            sizes_kb.append(len(frame.jpeg_bytes) / 1024.0)
            disp_w = frame.display_width or frame.width
            disp_h = frame.display_height or frame.height
            # Simulate a 4 Hz model consumer so we see overwrite drops cleanly
            time.sleep(0.25)
    finally:
        producer.stop()
        mailbox.close()

    st = mailbox.stats()
    app_name, ax_elems = extract_frontmost_elements(disp_w or 1440, disp_h or 900)
    table = Table(title="Local Capture & Overwrite-Mailbox Probe")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="white")
    table.add_row("Frames received (wire)", str(st.received))
    table.add_row("Frames consumed (4 Hz sim)", str(st.consumed))
    table.add_row("Frames overwritten/dropped", str(st.dropped))
    table.add_row("Measured capture FPS", f"{st.capture_fps:.1f} FPS")
    table.add_row("Avg frame staleness", f"{(sum(ages)/len(ages)):.1f} ms" if ages else "n/a")
    table.add_row("Avg JPEG size", f"{(sum(sizes_kb)/len(sizes_kb)):.1f} KB" if sizes_kb else "n/a")
    table.add_row("Display resolution", f"{disp_w}x{disp_h}")
    table.add_row("AX frontmost app", app_name or "(no Accessibility permission)")
    table.add_row("AX interactive elements", str(len(ax_elems)))
    console.print(table)
    return 0 if st.received > 0 else 1


def _print_tick(tm: TickMetrics) -> None:
    top_str = ", ".join(f"{k}:{v:.2f}" for k, v in tm.top3)
    console.print(
        f"[cyan]tick {tm.tick:02d}[/cyan] "
        f"seq={tm.frame_seq:04d} age={tm.frame_age_ms:4.0f}ms drop={tm.dropped_total:3d} "
        f"size={tm.frame_kb:5.1f}KB | "
        f"ov={tm.overlay_ms:4.1f}ms api={tm.api_ms:6.1f}ms tot={tm.total_ms:6.1f}ms | "
        f"[green]{tm.action}[/green] ({tm.confidence:.2f}) p_done={tm.done_prob:.2f} "
        f"tok=({tm.prompt_tokens}/{tm.completion_tokens}) | {top_str}"
    )


def _print_summary(s: PipelineSummary) -> None:
    table = Table(title="Skydive-Decider Benchmark Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Stop reason", s.stop_reason)
    table.add_row("Ticks completed", str(s.ticks_completed))
    table.add_row("Effective decision rate", f"{s.effective_fps:.2f} ticks/s")
    table.add_row("Capture wire rate", f"{s.capture_fps:.1f} FPS ({s.frames_received} recv, {s.frames_dropped} dropped)")
    table.add_row("Avg frame age (staleness)", f"{s.avg_frame_age_ms:.1f} ms")
    table.add_row("Avg overlay encode", f"{s.avg_overlay_ms:.1f} ms")
    table.add_row("API latency (avg / p50 / p95)", f"{s.avg_api_ms:.1f} / {s.p50_api_ms:.1f} / {s.p95_api_ms:.1f} ms")
    table.add_row("Total per-tick latency (avg)", f"{s.avg_total_ms:.1f} ms")
    console.print(table)


def _cmd_run(args: argparse.Namespace) -> int:
    load_dotenv()
    model = args.model or os.getenv("SKYDIVE_MODEL") or DEFAULT_MODEL

    if args.mock:
        decider = MockDeciderClient(simulated_api_ms=args.mock_api_ms)
        console.print(f"[yellow]Running in offline MOCK mode (simulated api={args.mock_api_ms}ms)[/yellow]")
    else:
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            console.print(
                "[red]Missing OPENROUTER_API_KEY.[/red] Export it or add it to `.env`, "
                "or pass `--mock` to benchmark the local pipeline offline."
            )
            return 2
        decider = OpenRouterDeciderClient(api_key=api_key, model=model)
        console.print(f"[bold]Model:[/bold] {model} via OpenRouter Decisions API")

    mailbox = LatestFrameMailbox()
    producer = _make_producer(args.source, mailbox, fps=args.fps, max_width=args.width)
    executor = ActionExecutor(execute=args.execute)

    if args.execute:
        console.print("[bold red]LIVE EXECUTION ENABLED[/bold red] — press Esc or move mouse to preempt.")
    else:
        console.print("[green]Safe DRY-RUN mode[/green] (pass `--execute` to inject real clicks).")

    pipeline = RealTimeDecisionPipeline(
        goal=args.goal,
        producer=producer,
        mailbox=mailbox,
        decider=decider,
        executor=executor,
        mode=args.mode,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        save_frames_dir=Path(args.save_frames) if args.save_frames else None,
        log_jsonl_path=Path(args.log_jsonl) if args.log_jsonl else None,
        on_tick=_print_tick,
    )
    try:
        summary = pipeline.run(max_ticks=args.max_ticks)
        _print_summary(summary)
        return 0 if summary.ticks_completed > 0 else 1
    finally:
        decider.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skydive-decider",
        description="Skydive-style live macOS video frame + OpenRouter Perplexity Decider pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe-capture", help="Benchmark local 30 FPS capture + overwrite mailbox")
    p_probe.add_argument("--source", choices=["auto", "sckit", "screencapture", "synthetic"], default="auto")
    p_probe.add_argument("--fps", type=int, default=30)
    p_probe.add_argument("--width", type=int, default=1024)
    p_probe.add_argument("--seconds", type=float, default=3.0)
    p_probe.set_defaults(func=_cmd_probe_capture)

    p_run = sub.add_parser("run", help="Run the real-time frame -> Decider -> action loop")
    p_run.add_argument("--goal", required=True, help="Task goal for the decision model")
    p_run.add_argument("--source", choices=["auto", "sckit", "screencapture", "synthetic"], default="auto")
    p_run.add_argument("--mode", choices=["auto", "ax", "grid"], default="auto")
    p_run.add_argument("--fps", type=int, default=30, help="Capture wire FPS")
    p_run.add_argument("--width", type=int, default=1024, help="Max encoded frame width")
    p_run.add_argument("--grid-rows", type=int, default=6)
    p_run.add_argument("--grid-cols", type=int, default=8)
    p_run.add_argument("--max-ticks", type=int, default=8)
    p_run.add_argument("--model", default=None, help=f"OpenRouter decision model (default: {DEFAULT_MODEL})")
    p_run.add_argument("--execute", action="store_true", help="Inject real macOS mouse/scroll events")
    p_run.add_argument("--mock", action="store_true", help="Use offline MockDeciderClient instead of OpenRouter")
    p_run.add_argument("--mock-api-ms", type=float, default=40.0)
    p_run.add_argument("--save-frames", default=None, help="Directory to save annotated frames")
    p_run.add_argument("--log-jsonl", default=None, help="Path to write per-tick JSONL telemetry")
    p_run.set_defaults(func=_cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
