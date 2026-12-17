"""Command-line interface for skydive-decider (live video + voice + Perplexity Decider)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.markup import escape as rich_escape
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
from skydive_decider.state import LiveControlState
from skydive_decider.voice import (
    DEFAULT_VOICE_MODEL,
    NonBlockingSpeaker,
    OpenRouterVoiceClient,
    VoiceCommand,
    VoiceController,
    apply_voice_command,
    parse_direct_os_actions,
    synthesize_test_wav,
)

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
        console.print(
            f"[yellow]ScreenCaptureKit unavailable ({exc}); falling back to screencapture CLI.[/yellow]"
        )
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


def _print_voice_cmd(cmd: VoiceCommand) -> None:
    ms_str = f" ({cmd.voice_ms:.0f}ms)" if cmd.voice_ms > 0 else ""
    acts_str = (
        " actions=" + rich_escape("[" + ", ".join(f"{a.kind}({a.arg})" for a in cmd.direct_actions) + "]")
        if cmd.direct_actions
        else ""
    )
    console.print(
        f"[magenta][VOICE {cmd.intent}]{ms_str}[/magenta] "
        f"heard='{rich_escape(cmd.transcript)}'{acts_str} -> goal='{rich_escape(cmd.goal)}'"
    )


def _print_tick(tm: TickMetrics) -> None:
    detail = rich_escape(tm.exec_detail)
    if tm.mode_used == "os_action":
        console.print(
            f"[cyan]tick {tm.tick:02d}[/cyan] (v{tm.goal_version}) "
            f"[bold blue][OS][/bold blue] {detail} ({tm.exec_ms:.1f}ms)"
        )
        return
    top_str = ", ".join(f"{k}:{v:.2f}" for k, v in tm.top3)
    fence_tag = " [yellow][FENCED][/yellow]" if tm.fenced else ""
    console.print(
        f"[cyan]tick {tm.tick:02d}[/cyan] (v{tm.goal_version}) "
        f"seq={tm.frame_seq:04d} age={tm.frame_age_ms:4.0f}ms drop={tm.dropped_total:3d} "
        f"size={tm.frame_kb:5.1f}KB | "
        f"ov={tm.overlay_ms:4.1f}ms api={tm.api_ms:6.1f}ms tot={tm.total_ms:6.1f}ms | "
        f"[green]{tm.action}[/green] ({tm.confidence:.2f}) p_done={tm.done_prob:.2f} | "
        f"{detail} | {top_str}{fence_tag}"
    )


def _print_summary(s: PipelineSummary) -> None:
    table = Table(title="Skydive-Decider Benchmark Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="bold white")
    table.add_row("Stop reason", s.stop_reason)
    table.add_row("Ticks completed", f"{s.ticks_completed} (fenced: {s.fenced_ticks})")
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
    voice_model = args.voice_model or os.getenv("SKYDIVE_VOICE_MODEL") or DEFAULT_VOICE_MODEL

    if not args.goal and args.voice == "off":
        console.print("[red]Provide `--goal` or enable `--voice openrouter|local|text`.[/red]")
        return 2

    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if args.mock:
        decider = MockDeciderClient(simulated_api_ms=args.mock_api_ms)
        console.print(f"[yellow]Running in offline MOCK mode (simulated api={args.mock_api_ms}ms)[/yellow]")
    else:
        if not api_key:
            console.print(
                "[red]Missing OPENROUTER_API_KEY.[/red] Export it or add it to `.env`, "
                "or pass `--mock` to benchmark the local pipeline offline."
            )
            return 2
        decider = OpenRouterDeciderClient(api_key=api_key, model=model)
        console.print(f"[bold]Decision model:[/bold] {model} via OpenRouter Decisions API")

    control_state = LiveControlState()
    if args.goal:
        if args.allow_os_shortcuts:
            init_acts, follow_up = parse_direct_os_actions(args.goal)
            if init_acts:
                control_state.enqueue_actions(init_acts, follow_up_goal=follow_up, transcript=args.goal)
            else:
                control_state.set_goal(args.goal, transcript=args.goal)
        else:
            control_state.set_goal(args.goal, transcript=args.goal)
    speaker = NonBlockingSpeaker(enabled=args.speak)

    voice_client: OpenRouterVoiceClient | None = None
    voice_ctrl: VoiceController | None = None
    if args.voice != "off":
        if args.voice == "openrouter":
            if not api_key:
                console.print("[red]Missing OPENROUTER_API_KEY for `--voice openrouter`.[/red]")
                decider.close()
                return 2
            voice_client = OpenRouterVoiceClient(api_key=api_key, model=voice_model)
            console.print(f"[bold]Voice model:[/bold] {voice_model} (VAD WAV -> OpenRouter)")
        elif args.voice == "local":
            console.print("[bold]Voice backend:[/bold] Local macOS SFSpeechRecognizer (on-device)")
        else:
            console.print("[bold]Voice backend:[/bold] Interactive stdin steering (type commands live)")

        voice_ctrl = VoiceController(
            backend=args.voice,
            control_state=control_state,
            voice_client=voice_client,
            speaker=speaker,
            allow_os_shortcuts=args.allow_os_shortcuts,
            on_command=_print_voice_cmd,
            on_error=lambda err: console.print(f"[red]{err}[/red]"),
        )

    mailbox = LatestFrameMailbox()
    producer = _make_producer(args.source, mailbox, fps=args.fps, max_width=args.width)
    executor = ActionExecutor(execute=args.execute)

    if args.execute:
        console.print("[bold red]LIVE EXECUTION ENABLED[/bold red] — press Esc, say 'stop', or move mouse to preempt.")
    else:
        console.print("[green]Safe DRY-RUN mode[/green] (pass `--execute` to inject real clicks).")

    pipeline = RealTimeDecisionPipeline(
        control_state=control_state,
        producer=producer,
        mailbox=mailbox,
        decider=decider,
        executor=executor,
        mode=args.mode,
        grid_rows=args.grid_rows,
        grid_cols=args.grid_cols,
        two_stage_zoom=not args.no_zoom,
        min_confidence=args.min_confidence,
        stop_on_done=not args.continuous,
        save_frames_dir=Path(args.save_frames) if args.save_frames else None,
        log_jsonl_path=Path(args.log_jsonl) if args.log_jsonl else None,
        on_tick=_print_tick,
    )
    try:
        if voice_ctrl is not None:
            voice_ctrl.start()
        summary = pipeline.run(max_ticks=args.max_ticks)
        _print_summary(summary)
        return 0 if summary.ticks_completed > 0 else 1
    except KeyboardInterrupt:
        control_state.stop(transcript="Ctrl+C")
        console.print("\n[yellow]Interrupted by user.[/yellow]")
        return 0
    finally:
        if voice_ctrl is not None:
            voice_ctrl.stop()
        if voice_client is not None:
            voice_client.close()
        speaker.stop()
        decider.close()


def _cmd_test_voice_loop(args: argparse.Namespace) -> int:
    """End-to-end live Voice (Nemotron) -> LiveControlState -> 30 FPS Frame -> Decider test."""
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        console.print("[red]Missing OPENROUTER_API_KEY in environment or `.env`.[/red]")
        return 2

    model = args.model or os.getenv("SKYDIVE_MODEL") or DEFAULT_MODEL
    voice_model = args.voice_model or os.getenv("SKYDIVE_VOICE_MODEL") or DEFAULT_VOICE_MODEL

    voice_client = OpenRouterVoiceClient(api_key=api_key, model=voice_model)
    decider = OpenRouterDeciderClient(api_key=api_key, model=model)
    control_state = LiveControlState()
    mailbox = LatestFrameMailbox()
    producer = _make_producer(args.source, mailbox, fps=args.fps, max_width=args.width)
    executor = ActionExecutor(execute=False)

    steer_thread: threading.Thread | None = None
    try:
        console.print(f"[bold]1. Synthesizing spoken WAV:[/bold] '{args.phrase}'")
        wav1 = synthesize_test_wav(args.phrase)
        console.print(f"   Sending {len(wav1)/1024:.1f} KB WAV to [cyan]{voice_model}[/cyan]...")
        cmd1 = voice_client.interpret_wav(wav1)
        _print_voice_cmd(cmd1)
        apply_voice_command(control_state, cmd1)

        # Optional mid-flight voice steering injection after tick 2
        if args.steer_phrase:
            wav2 = synthesize_test_wav(args.steer_phrase)

            def inject_steer() -> None:
                time.sleep(0.85)
                console.print(f"[magenta]Injecting mid-flight spoken steer:[/magenta] '{args.steer_phrase}'")
                try:
                    cmd2 = voice_client.interpret_wav(wav2, current_goal=control_state.snapshot().goal)
                    _print_voice_cmd(cmd2)
                    apply_voice_command(control_state, cmd2)
                except Exception as exc:
                    console.print(f"[red]Steer voice error: {exc}[/red]")

            steer_thread = threading.Thread(target=inject_steer, daemon=True)
            steer_thread.start()

        pipeline = RealTimeDecisionPipeline(
            control_state=control_state,
            producer=producer,
            mailbox=mailbox,
            decider=decider,
            executor=executor,
            mode=args.mode,
            grid_rows=6,
            grid_cols=8,
            stop_on_done=False if args.steer_phrase else True,
            on_tick=_print_tick,
        )
        summary = pipeline.run(max_ticks=args.max_ticks)
        if steer_thread is not None:
            steer_thread.join(timeout=5.0)
        _print_summary(summary)
        return 0 if summary.ticks_completed > 0 else 1
    finally:
        voice_client.close()
        decider.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="skydive-decider",
        description="Skydive-style live macOS video frame + Voice + OpenRouter Perplexity Decider pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe-capture", help="Benchmark local 30 FPS capture + overwrite mailbox")
    p_probe.add_argument("--source", choices=["auto", "sckit", "screencapture", "synthetic"], default="auto")
    p_probe.add_argument("--fps", type=int, default=30)
    p_probe.add_argument("--width", type=int, default=1024)
    p_probe.add_argument("--seconds", type=float, default=3.0)
    p_probe.set_defaults(func=_cmd_probe_capture)

    p_run = sub.add_parser("run", help="Run the real-time voice + frame -> Decider -> action loop")
    p_run.add_argument("--goal", default="", help="Initial task goal (optional if --voice is active)")
    p_run.add_argument("--voice", choices=["off", "openrouter", "local", "text"], default="off")
    p_run.add_argument("--voice-model", default=None, help=f"OpenRouter audio model (default: {DEFAULT_VOICE_MODEL})")
    p_run.add_argument("--speak", action="store_true", help="Speak short confirmations via macOS `say`")
    p_run.add_argument("--continuous", action="store_true", help="Keep listening for next spoken task after done")
    p_run.add_argument("--source", choices=["auto", "sckit", "screencapture", "synthetic"], default="auto")
    p_run.add_argument("--mode", choices=["auto", "ax", "grid"], default="auto")
    p_run.add_argument("--fps", type=int, default=30, help="Capture wire FPS")
    p_run.add_argument("--width", type=int, default=1024, help="Max encoded frame width")
    p_run.add_argument("--grid-rows", type=int, default=6)
    p_run.add_argument("--grid-cols", type=int, default=8)
    p_run.add_argument("--no-zoom", action="store_true", help="Disable 2-stage coarse-to-fine zoom in grid mode")
    p_run.add_argument("--min-confidence", type=float, default=0.15, help="Minimum decision confidence to act")
    p_run.add_argument(
        "--allow-os-shortcuts",
        action="store_true",
        help="Allow direct `open -a` / `open url` shortcuts instead of pure visual cursor/keyboard control",
    )
    p_run.add_argument("--max-ticks", type=int, default=8)
    p_run.add_argument("--model", default=None, help=f"OpenRouter decision model (default: {DEFAULT_MODEL})")
    p_run.add_argument("--execute", action="store_true", help="Inject real macOS mouse/scroll events")
    p_run.add_argument("--mock", action="store_true", help="Use offline MockDeciderClient instead of OpenRouter")
    p_run.add_argument("--mock-api-ms", type=float, default=40.0)
    p_run.add_argument("--save-frames", default=None, help="Directory to save annotated frames")
    p_run.add_argument("--log-jsonl", default=None, help="Path to write per-tick JSONL telemetry")
    p_run.set_defaults(func=_cmd_run)

    p_vtest = sub.add_parser(
        "test-voice-loop",
        help="End-to-end live test: spoken WAV -> Nemotron audio -> 30 FPS frames -> Perplexity Decider",
    )
    p_vtest.add_argument(
        "--phrase",
        default="Click the blue Settings button in the top right",
        help="Initial spoken phrase synthesized to WAV",
    )
    p_vtest.add_argument(
        "--steer-phrase",
        default="No, click the green Submit button in the bottom left instead",
        help="Mid-flight spoken correction phrase (pass empty string to skip)",
    )
    p_vtest.add_argument("--source", choices=["auto", "sckit", "screencapture", "synthetic"], default="synthetic")
    p_vtest.add_argument("--mode", choices=["auto", "ax", "grid"], default="grid")
    p_vtest.add_argument("--fps", type=int, default=30)
    p_vtest.add_argument("--width", type=int, default=960)
    p_vtest.add_argument("--max-ticks", type=int, default=6)
    p_vtest.add_argument("--model", default=None)
    p_vtest.add_argument("--voice-model", default=None)
    p_vtest.set_defaults(func=_cmd_test_voice_loop)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
