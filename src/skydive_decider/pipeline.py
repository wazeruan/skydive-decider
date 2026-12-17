"""Real-time Skydive-style decision pipeline: Voice + 30 FPS capture -> mailbox -> Decider -> action."""

from __future__ import annotations

import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

from skydive_decider.ax_tree import AXDiffTracker, extract_frontmost_elements
from skydive_decider.decider import DeciderProtocol, DecisionResult, extract_typeable_candidates
from skydive_decider.executor import ActionExecutor, ExecutionResult
from skydive_decider.mailbox import LatestFrameMailbox
from skydive_decider.overlay import (
    UIElement,
    annotate_frame_jpeg,
    build_grid_elements,
    build_zoom_crop_and_grid,
)
from skydive_decider.state import DirectAction, LiveControlState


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
    goal_version: int = 1
    fenced: bool = False


@dataclass(frozen=True, slots=True)
class PipelineSummary:
    ticks_completed: int
    elapsed_s: float
    effective_fps: float
    capture_fps: float
    frames_received: int
    frames_dropped: int
    fenced_ticks: int
    avg_frame_age_ms: float
    avg_overlay_ms: float
    avg_api_ms: float
    p50_api_ms: float
    p95_api_ms: float
    avg_total_ms: float
    stop_reason: str
    ticks: list[TickMetrics]


class RealTimeDecisionPipeline:
    """Connects live capture, size-1 overwrite mailbox, LiveControlState, and decision model."""

    def __init__(
        self,
        *,
        goal: str = "",
        control_state: LiveControlState | None = None,
        producer: ProducerProtocol,
        mailbox: LatestFrameMailbox,
        decider: DeciderProtocol,
        executor: ActionExecutor,
        mode: str = "auto",  # "auto" | "ax" | "grid"
        grid_rows: int = 6,
        grid_cols: int = 8,
        two_stage_zoom: bool = True,
        min_confidence: float = 0.15,
        done_threshold: float = 0.85,
        stop_on_done: bool = True,
        save_frames_dir: Path | None = None,
        log_jsonl_path: Path | None = None,
        on_tick: Callable[[TickMetrics], None] | None = None,
    ) -> None:
        self.control_state = control_state or LiveControlState(initial_goal=goal)
        if goal and not self.control_state.snapshot().goal:
            self.control_state.set_goal(goal)
        self.producer = producer
        self.mailbox = mailbox
        self.decider = decider
        self.executor = executor
        self.mode = mode
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.two_stage_zoom = two_stage_zoom
        self.min_confidence = min_confidence
        self.done_threshold = done_threshold
        self.stop_on_done = stop_on_done
        self.save_frames_dir = save_frames_dir
        self.log_jsonl_path = log_jsonl_path
        self.on_tick = on_tick

    def run(
        self,
        *,
        max_ticks: int = 10,
        frame_timeout_s: float = 5.0,
        idle_timeout_s: float = 60.0,
    ) -> PipelineSummary:
        if self.save_frames_dir is not None:
            self.save_frames_dir.mkdir(parents=True, exist_ok=True)
        if self.log_jsonl_path is not None:
            self.log_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

        ax_tracker = AXDiffTracker()
        recent_actions: list[str] = []
        last_seen_version = -1
        metrics: list[TickMetrics] = []
        stop_reason = "max_ticks_reached"

        t_run_start = time.perf_counter()
        try:
            self.producer.start()
            t_run_start = time.perf_counter()
            tick = 0
            while tick < max_ticks:
                snap = self.control_state.snapshot()
                if snap.stopped:
                    stop_reason = "voice_stopped"
                    break

                if snap.paused or (not snap.goal and not snap.has_pending_actions):
                    snap = self.control_state.wait_until_active(timeout=idle_timeout_s)
                    if snap.stopped:
                        stop_reason = "voice_stopped"
                        break
                    if snap.paused or (not snap.goal and not snap.has_pending_actions):
                        stop_reason = "idle_timeout"
                        break

                preempt = self.executor.check_preempted()
                if preempt:
                    stop_reason = f"preempted: {preempt}"
                    break

                # Execute queued instant OS actions first (open_app, open_url, type_text, hotkey)
                pending_act, act_ver = self.control_state.pop_pending_action()
                if pending_act is not None:
                    if act_ver != last_seen_version:
                        recent_actions.clear()
                        last_seen_version = act_ver
                    tick += 1
                    t_tick_start = time.perf_counter()
                    exec_res = self._execute_direct_action(pending_act)
                    exec_ms = (time.perf_counter() - t_tick_start) * 1000.0
                    mb_stats = self.mailbox.stats()
                    tm = TickMetrics(
                        tick=tick,
                        frame_seq=0,
                        frame_age_ms=0.0,
                        frame_kb=0.0,
                        dropped_total=mb_stats.dropped,
                        ax_ms=0.0,
                        overlay_ms=0.0,
                        api_ms=0.0,
                        exec_ms=exec_ms,
                        total_ms=exec_ms,
                        action=pending_act.kind,
                        confidence=1.0,
                        done_prob=0.0,
                        prompt_tokens=0,
                        completion_tokens=0,
                        exec_detail=exec_res.detail,
                        mode_used="os_action",
                        element_count=0,
                        top3=[(pending_act.kind, 1.0)],
                        goal_version=act_ver,
                        fenced=False,
                    )
                    metrics.append(tm)
                    recent_actions.append(f"{pending_act.kind}({pending_act.arg[:30]})")
                    if self.log_jsonl_path is not None:
                        with self.log_jsonl_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(asdict(tm)) + "\n")
                    if self.on_tick is not None:
                        self.on_tick(tm)
                    if exec_res.preempted:
                        stop_reason = exec_res.detail
                        break
                    after_snap = self.control_state.snapshot()
                    if (
                        self.executor.execute
                        and pending_act.kind in {"open_app", "open_url"}
                        and (after_snap.goal or after_snap.has_pending_actions)
                    ):
                        # Brief settle wait so the launched window/page renders before visual tick
                        time.sleep(0.8)
                    if not after_snap.goal and not after_snap.has_pending_actions:
                        if self.stop_on_done:
                            stop_reason = f"direct_action_complete ({pending_act.kind})"
                            break
                    continue

                # Reset action history when the user speaks a brand-new goal
                if snap.goal_version != last_seen_version:
                    recent_actions.clear()
                    last_seen_version = snap.goal_version

                active_goal = snap.goal
                goal_version = snap.goal_version

                t_tick_start = time.perf_counter()
                frame = self.mailbox.take(timeout=frame_timeout_s)
                if frame is None:
                    stop_reason = "frame_timeout"
                    break

                tick += 1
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

                ax_diff = (
                    ax_tracker.update(elements)
                    if mode_used == "ax"
                    else f"grid {self.grid_rows}x{self.grid_cols}"
                )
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

                # 3. Single-forward-pass decision query (with visually-gated type candidates)
                type_candidates = extract_typeable_candidates(active_goal)
                decision: DecisionResult = self.decider.decide(
                    goal=active_goal,
                    jpeg_bytes=annotated_jpeg,
                    elements=elements,
                    app_name=app_name,
                    ax_diff=ax_diff,
                    recent_actions=recent_actions,
                    type_candidates=type_candidates,
                    is_zoom=False,
                )

                # 4. Goal-generation fence + optional Stage 2 fine zoom for grid picks
                t_ex0 = time.perf_counter()
                fenced = self.control_state.is_stale(goal_version)
                total_api_ms = decision.api_ms
                final_action = decision.action
                final_conf = decision.confidence
                final_top3 = decision.top_k(3)

                if fenced:
                    exec_res = ExecutionResult(
                        False,
                        "fenced",
                        f"Fenced stale action {decision.action} (goal v{goal_version} superseded)",
                    )
                else:
                    elem_map = {e.id: e for e in elements}
                    coarse_target = elem_map.get(decision.action)
                    if (
                        mode_used == "grid"
                        and self.two_stage_zoom
                        and coarse_target is not None
                        and decision.confidence >= self.min_confidence
                    ):
                        # Stage 2: grab freshest live frame, zoom into coarse cell with 4x4 fine grid
                        fresh = self.mailbox.peek()
                        zoom_src = fresh.jpeg_bytes if fresh is not None else frame.jpeg_bytes
                        zoom_jpeg, fine_elems = build_zoom_crop_and_grid(
                            zoom_src, coarse_target, disp_w, disp_h, rows=4, cols=4
                        )
                        if self.save_frames_dir is not None:
                            (
                                self.save_frames_dir / f"tick_{tick:03d}_zoom_{coarse_target.id}.jpg"
                            ).write_bytes(zoom_jpeg)

                        zoom_dec = self.decider.decide(
                            goal=active_goal,
                            jpeg_bytes=zoom_jpeg,
                            elements=fine_elems,
                            app_name=app_name,
                            ax_diff=f"zoomed into {coarse_target.id}",
                            recent_actions=recent_actions,
                            is_zoom=True,
                        )
                        total_api_ms += zoom_dec.api_ms
                        fenced = self.control_state.is_stale(goal_version)
                        if fenced:
                            exec_res = ExecutionResult(
                                False,
                                "fenced",
                                f"Fenced stale zoom {coarse_target.id}->{zoom_dec.action}",
                            )
                        elif zoom_dec.action == "cancel_zoom" or zoom_dec.confidence < self.min_confidence:
                            final_action = zoom_dec.action
                            final_conf = zoom_dec.confidence
                            final_top3 = zoom_dec.top_k(3)
                            exec_res = ExecutionResult(
                                False,
                                "cancel_zoom",
                                f"Skipped/cancelled zoom on {coarse_target.id} ({zoom_dec.action}:{zoom_dec.confidence:.2f})",
                            )
                        else:
                            fine_map = {e.id: e for e in fine_elems}
                            fine_target = fine_map.get(zoom_dec.action)
                            if fine_target is None:
                                final_action = zoom_dec.action
                                final_conf = zoom_dec.confidence
                                final_top3 = zoom_dec.top_k(3)
                                exec_res = ExecutionResult(False, "noop", f"Unknown zoom target: {zoom_dec.action}")
                            else:
                                final_action = f"{coarse_target.id}->{zoom_dec.action}"
                                final_conf = zoom_dec.confidence
                                final_top3 = zoom_dec.top_k(3)
                                exec_res = self.executor.click(
                                    fine_target.center_x,
                                    fine_target.center_y,
                                    label=f"zoom {final_action}",
                                )
                    else:
                        exec_res = self._dispatch(decision, elements, type_candidates)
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
                    api_ms=total_api_ms,
                    exec_ms=exec_ms,
                    total_ms=total_ms,
                    action=final_action,
                    confidence=final_conf,
                    done_prob=decision.done_prob,
                    prompt_tokens=decision.prompt_tokens,
                    completion_tokens=decision.completion_tokens,
                    exec_detail=exec_res.detail,
                    mode_used=mode_used,
                    element_count=len(elements),
                    top3=final_top3,
                    goal_version=goal_version,
                    fenced=fenced,
                )
                metrics.append(tm)
                if not fenced:
                    recent_actions.append(f"{final_action}({final_conf:.2f})")

                if self.log_jsonl_path is not None:
                    with self.log_jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(asdict(tm)) + "\n")

                if self.on_tick is not None:
                    self.on_tick(tm)

                if exec_res.preempted:
                    stop_reason = exec_res.detail
                    break
                if fenced:
                    if self.control_state.snapshot().stopped:
                        stop_reason = "voice_stopped"
                        break
                    continue
                if decision.action == "done" or decision.done_prob >= self.done_threshold:
                    if self.stop_on_done:
                        stop_reason = (
                            f"goal_complete (action={decision.action}, p_done={decision.done_prob:.2f})"
                        )
                        break
                    self.control_state.pause_if_version(goal_version, transcript="goal_complete")
        finally:
            self.producer.stop()
            self.mailbox.close()

        elapsed_s = max(1e-6, time.perf_counter() - t_run_start)
        mb_final = self.mailbox.stats()

        api_vals = [m.api_ms for m in metrics if m.mode_used != "os_action"]
        p50_api = statistics.median(api_vals) if api_vals else 0.0
        p95_api = (
            sorted(api_vals)[min(len(api_vals) - 1, int(len(api_vals) * 0.95))]
            if api_vals
            else 0.0
        )

        visual_metrics = [m for m in metrics if m.mode_used != "os_action"]
        return PipelineSummary(
            ticks_completed=len(metrics),
            elapsed_s=elapsed_s,
            effective_fps=len(metrics) / elapsed_s,
            capture_fps=mb_final.capture_fps,
            frames_received=mb_final.received,
            frames_dropped=mb_final.dropped,
            fenced_ticks=sum(1 for m in metrics if m.fenced),
            avg_frame_age_ms=statistics.mean(m.frame_age_ms for m in visual_metrics) if visual_metrics else 0.0,
            avg_overlay_ms=statistics.mean(m.overlay_ms for m in visual_metrics) if visual_metrics else 0.0,
            avg_api_ms=statistics.mean(api_vals) if api_vals else 0.0,
            p50_api_ms=p50_api,
            p95_api_ms=p95_api,
            avg_total_ms=statistics.mean(m.total_ms for m in metrics) if metrics else 0.0,
            stop_reason=stop_reason,
            ticks=metrics,
        )

    def _execute_direct_action(self, act: DirectAction) -> ExecutionResult:
        if act.kind == "open_app":
            return self.executor.open_app(act.arg)
        if act.kind == "open_url":
            return self.executor.open_url(act.arg)
        if act.kind == "type_text":
            return self.executor.type_text(act.arg, press_enter=(act.extra == "enter"))
        if act.kind == "hotkey":
            return self.executor.hotkey([k.strip() for k in act.arg.split("+") if k.strip()])
        if act.kind == "scroll":
            return self.executor.scroll(-5 if act.arg == "down" else 5)
        return ExecutionResult(False, act.kind, f"Unknown direct action: {act.kind}")

    def _dispatch(
        self,
        decision: DecisionResult,
        elements: list[UIElement],
        type_candidates: list[str] | None = None,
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
        if decision.action == "hotkey_cmd_space":
            return self.executor.hotkey(["cmd", "space"])
        if decision.action == "hotkey_cmd_l":
            return self.executor.hotkey(["cmd", "l"])
        if decision.action == "scroll_down":
            return self.executor.scroll(-5)
        if decision.action == "scroll_up":
            return self.executor.scroll(5)
        if decision.action == "press_enter":
            return self.executor.hotkey(["enter"])
        if decision.action == "new_tab":
            return self.executor.hotkey(["cmd", "t"])
        if decision.action.startswith("type_"):
            try:
                idx = int(decision.action.split("_", 1)[1])
            except ValueError:
                idx = -1
            cands = type_candidates or []
            if 0 <= idx < len(cands):
                return self.executor.type_text(cands[idx], press_enter=True)
            return ExecutionResult(False, "noop", f"Invalid type candidate: {decision.action}")

        elem_map = {e.id: e for e in elements}
        target = elem_map.get(decision.action)
        if target is None:
            return ExecutionResult(False, "noop", f"Unknown action id: {decision.action}")
        return self.executor.click(target.center_x, target.center_y, label=target.label or target.id)
