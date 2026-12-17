"""Real-time Skydive-style decision pipeline: 30 FPS capture -> mailbox -> Decider -> action."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

from skydive_decider.ax_tree import AXDiffTracker, extract_frontmost_elements
from skydive_decider.decider import DeciderProtocol, DecisionResult
from skydive_decider.executor import ActionExecutor, ExecutionResult
from skydive_decider.mailbox import LatestFrameMailbox
from skydive_decider.overlay import UIElement, annotate_frame_jpeg, build_grid_elements


class ProducerProtocol(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...


@dataclass(frozen=True, slots=True)
class TickMetrics:
    tick: int
    frame_seq: int
    frame_age_ms: float
    frame_kb: float
    dropped_total: int
    ax_ms: float
    overlay_ms: float
    api_ms: float
    exec_ms: float
    total_ms: float
    action: str
    confidence: float
    done_prob: float
    prompt_tokens: int
    completion_tokens: int
    exec_detail: str
    mode_used: str
    element_count: int
    top3: list[tuple[str, float]]


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    ticks_completed: int
    elapsed_s: float
    effective_fps: float
    capture_fps: float
    frames_received: int
    frames_dropped: int
    avg_frame_age_ms: float
    avg_overlay_ms: float
    avg_api_ms: float
    p50_api_ms: float
    p95_api_ms: float
    avg_total_ms: float
    stop_reason: str
    ticks: list[TickMetrics]


class RealTimeDecisionPipeline:
    """Connects a live capture producer, size-1 overwrite mailbox, and decision model."""

    def __init__(
        self,
        *,
        goal: str,
        producer: ProducerProtocol,
        mailbox: LatestFrameMailbox,
        decider: DeciderProtocol,
        executor: ActionExecutor,
        mode: str = "auto",  # "auto" | "ax" | "grid"
        grid_rows: int = 6,
        grid_cols: int = 8,
        min_confidence: float = 0.25,
        done_threshold: float = 0.85,
        save_frames_dir: Path | None = None,
        log_jsonl_path: Path | None = None,
        on_tick: Callable[[TickMetrics], None] | None = None,
    ) -> None:
        self.goal = goal
        self.producer = producer
        self.mailbox = mailbox
        self.decider = decider
        self.executor = executor
        self.mode = mode
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.min_confidence = min_confidence
        self.done_threshold = done_threshold
        self.save_frames_dir = save_frames_dir
        self.log_jsonl_path = log_jsonl_path
        self.on_tick = on_tick

    def run(self, *, max_ticks: int = 10, frame_timeout_s: float = 5.0) -> PipelineSummary:
        if self.save_frames_dir is not None:
            self.save_frames_dir.mkdir(parents=True, exist_ok=True)
        if self.log_jsonl_path is not None:
            self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        ax_tracker = AXDiffTracker()
        recent_actions: list[str] = []
        metrics: list[TickMetrics] = []
        stop_reason = "max_ticks_reached"

        t_run_start = time.perf_counter()
        try:
            self.producer.start()
            t_run_start = time.perf_counter()
            for tick in range(1, max_ticks + 1):
                preempt = self.executor.check_preempted()
                if preempt:
                    stop_reason = f"preempted: {preempt}"
                    break

                t_tick_start = time.perf_counter()
                frame = self.mailbox.take(timeout=frame_timeout_s)
                if frame is None:
                    stop_reason = "frame_timeout"
                    break

                frame_age_ms = frame.age_ms
                disp_w = frame.display_width or frame.width
                disp_h = frame.display_height or frame.height

                # 1. Extract AX elements or build spatial grid
                t_ax0 = time.perf_counter()
                app_name = "Desktop"
                elements: list[UIElement] = []
                is_grid = False
                mode_used = self.mode

                if self.mode in ("auto", "ax"):
                    app_name, elements = extract_frontmost_elements(disp_w, disp_h)
                    if elements:
                        mode_used = "ax"
                    elif self.mode == "auto":
                        elements = build_grid_elements(
                            disp_w, disp_h, rows=self.grid_rows, cols=self.grid_cols
                        )
                        is_grid = True
                        mode_used = "grid"
                else:
                    elements = build_grid_elements(
                        disp_w, disp_h, rows=self.grid_rows, cols=self.grid_cols
                    )
                    is_grid = True
                    mode_used = "grid"

                ax_diff = ax_tracker.update(elements) if mode_used == "ax" else f"grid {self.grid_rows}x{self.grid_cols}"
                ax_ms = (time.perf_counter() - t_ax0) * 1000.0

                # 2. Annotate frame with Set-of-Mark badges or grid cells
                t_ov0 = time.perf_counter()
                annotated_jpeg = annotate_frame_jpeg(
                    frame.jpeg_bytes,
                    elements,
                    disp_w,
                    disp_h,
                    is_grid=is_grid,
                )
                overlay_ms = (time.perf_counter() - t_ov0) * 1000.0

                if self.save_frames_dir is not None:
                    (self.save_frames_dir / f"tick_{tick:03d}_seq_{frame.seq:05d}.jpg").write_bytes(
                        annotated_jpeg
                    )

                # 3. Single-forward-pass decision query
                decision: DecisionResult = self.decider.decide(
                    goal=self.goal,
                    jpeg_bytes=annotated_jpeg,
                    elements=elements,
                    app_name=app_name,
                    ax_diff=ax_diff,
                    recent_actions=recent_actions,
                )

                # 4. Execute (dry-run by default)
                t_ex0 = time.perf_counter()
                exec_res = self._dispatch(decision, elements)
                exec_ms = (time.perf_counter() - t_ex0) * 1000.0

                total_ms = (time.perf_counter() - t_tick_start) * 1000.0
                mb_stats = self.mailbox.stats()

                tm = TickMetrics(
                    tick=tick,
                    frame_seq=frame.seq,
                    frame_age_ms=frame_age_ms,
                    frame_kb=len(annotated_jpeg) / 1024.0,
                    dropped_total=mb_stats.dropped,
                    ax_ms=ax_ms,
                    overlay_ms=overlay_ms,
                    api_ms=decision.api_ms,
                    exec_ms=exec_ms,
                    total_ms=total_ms,
                    action=decision.action,
                    confidence=decision.confidence,
                    done_prob=decision.done_prob,
                    prompt_tokens=decision.prompt_tokens,
                    completion_tokens=decision.completion_tokens,
                    exec_detail=exec_res.detail,
                    mode_used=mode_used,
                    element_count=len(elements),
                    top3=decision.top_k(3),
                )
                metrics.append(tm)
                recent_actions.append(f"{decision.action}({decision.confidence:.2f})")

                if self.log_jsonl_path is not None:
                    with self.log_jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(asdict(tm)) + "\n")

                if self.on_tick is not None:
                    self.on_tick(tm)

                if exec_res.preempted:
                    stop_reason = exec_res.detail
                    break
                if decision.action == "done" or decision.done_prob >= self.done_threshold:
                    stop_reason = f"goal_complete (action={decision.action}, p_done={decision.done_prob:.2f})"
                    break
        finally:
            self.producer.stop()
            self.mailbox.close()

        elapsed_s = max(1e-6, time.perf_counter() - t_run_start)
        mb_final = self.mailbox.stats()

        api_vals = [m.api_ms for m in metrics]
        p50_api = statistics.median(api_vals) if api_vals else 0.0
        p95_api = (
            sorted(api_vals)[min(len(api_vals) - 1, int(len(api_vals) * 0.95))]
            if api_vals
            else 0.0
        )

        return PipelineSummary(
            ticks_completed=len(metrics),
            elapsed_s=elapsed_s,
            effective_fps=len(metrics) / elapsed_s,
            capture_fps=mb_final.capture_fps,
            frames_received=mb_final.received,
            frames_dropped=mb_final.dropped,
            avg_frame_age_ms=statistics.mean(m.frame_age_ms for m in metrics) if metrics else 0.0,
            avg_overlay_ms=statistics.mean(m.overlay_ms for m in metrics) if metrics else 0.0,
            avg_api_ms=statistics.mean(api_vals) if api_vals else 0.0,
            p50_api_ms=p50_api,
            p95_api_ms=p95_api,
            avg_total_ms=statistics.mean(m.total_ms for m in metrics) if metrics else 0.0,
            stop_reason=stop_reason,
            ticks=metrics,
        )

    def _dispatch(
        self,
        decision: DecisionResult,
        elements: list[UIElement],
    ) -> ExecutionResult:
        if decision.action == "done":
            return ExecutionResult(False, "done", "Goal reported complete")
        if decision.action == "wait":
            return ExecutionResult(False, "wait", "Waiting")
        if decision.confidence < self.min_confidence:
            return ExecutionResult(
                False,
                "wait",
                f"Skipped low-confidence {decision.action} ({decision.confidence:.2f} < {self.min_confidence:.2f})",
            )
        if decision.action == "scroll_down":
            return self.executor.scroll(-5)
        if decision.action == "scroll_up":
            return self.executor.scroll(5)

        elem_map = {e.id: e for e in elements}
        target = elem_map.get(decision.action)
        if target is None:
            return ExecutionResult(False, "noop", f"Unknown action id: {decision.action}")
        return self.executor.click(target.center_x, target.center_y, label=target.label or target.id)
