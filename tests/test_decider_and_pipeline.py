"""Tests for OpenRouter Decisions API client and end-to-end real-time pipeline."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import httpx
import pytest

from skydive_decider.capture import SyntheticFrameProducer
from skydive_decider.decider import (
    DEFAULT_MODEL,
    MockDeciderClient,
    OpenRouterDeciderClient,
    build_decision_payload,
)
from skydive_decider.executor import ActionExecutor
from skydive_decider.mailbox import LatestFrameMailbox
from skydive_decider.overlay import UIElement
from skydive_decider.pipeline import RealTimeDecisionPipeline


def test_build_decision_payload_schema() -> None:
    jpeg = b"\xff\xd8\xff\xe0test-jpeg\xff\xd9"
    elems = [UIElement(id="e00", label="Settings", role="Button", x=740, y=80, w=170, h=60)]
    payload = build_decision_payload(
        model=DEFAULT_MODEL,
        goal="Open Settings",
        jpeg_bytes=jpeg,
        elements=elems,
        app_name="DemoApp",
        ax_diff="+1 appeared",
        recent_actions=["wait(0.60)"],
    )

    assert payload["model"] == DEFAULT_MODEL
    assert isinstance(payload["state"], list)
    assert payload["state"][0]["type"] == "text"
    assert "Open Settings" in payload["state"][0]["text"]
    img_part = payload["state"][1]
    assert img_part["type"] == "image_url"
    url = img_part["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == jpeg

    q_act = payload["questions"]["next_action"]
    assert q_act["type"] == "choice"
    assert {"wait", "scroll_down", "scroll_up", "done", "e00"}.issubset(q_act["criteria"].keys())
    assert payload["questions"]["task_complete"]["type"] == "noul"


def test_openrouter_client_mock_transport() -> None:
    captured_requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/decisions"
        assert request.headers["authorization"] == "Bearer test-key-123"
        body = json.loads(request.content.decode("utf-8"))
        captured_requests.append(body)
        return httpx.Response(
            200,
            json={
                "id": "gen-dec-001",
                "model": DEFAULT_MODEL,
                "answers": {
                    "next_action": {
                        "type": "choice",
                        "choice": "e00",
                        "probabilities": {"e00": 0.91, "wait": 0.06, "done": 0.03},
                    },
                    "task_complete": {"type": "noul", "noul": 0.05},
                },
                "usage": {"prompt_tokens": 412, "completion_tokens": 0, "cost": 0.0},
            },
        )

    client = OpenRouterDeciderClient(
        api_key="test-key-123",
        transport=httpx.MockTransport(handler),
    )
    try:
        res = client.decide(
            goal="Click Settings",
            jpeg_bytes=b"\xff\xd8\xff\xd9",
            elements=[UIElement("e00", "Settings", "Button", 740, 80, 170, 60)],
            app_name="Demo",
            ax_diff="no_ax_change",
            recent_actions=[],
        )
    finally:
        client.close()

    assert len(captured_requests) == 1
    assert res.action == "e00"
    assert res.confidence == pytest.approx(0.91)
    assert res.done_prob == pytest.approx(0.05)
    assert res.prompt_tokens == 412
    assert res.completion_tokens == 0
    assert res.api_ms >= 0.0


def test_openrouter_client_raises_on_http_error() -> None:
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Invalid API key")

    client = OpenRouterDeciderClient(api_key="bad", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(RuntimeError, match="401"):
            client.decide(
                goal="Test",
                jpeg_bytes=b"\xff\xd8\xff\xd9",
                elements=[],
                app_name="Demo",
                ax_diff="no_ax_change",
                recent_actions=[],
            )
    finally:
        client.close()


def test_end_to_end_pipeline_with_synthetic_30fps_and_mock_decider(tmp_path: Path) -> None:
    mailbox = LatestFrameMailbox()
    producer = SyntheticFrameProducer(mailbox, fps=30, width=640, height=360)
    decider = MockDeciderClient(simulated_api_ms=35.0)
    executor = ActionExecutor(execute=False)

    frames_dir = tmp_path / "frames"
    log_path = tmp_path / "run.jsonl"

    pipeline = RealTimeDecisionPipeline(
        goal="Click Settings",
        producer=producer,
        mailbox=mailbox,
        decider=decider,
        executor=executor,
        mode="grid",
        grid_rows=4,
        grid_cols=6,
        save_frames_dir=frames_dir,
        log_jsonl_path=log_path,
    )
    summary = pipeline.run(max_ticks=5)
    decider.close()

    assert summary.ticks_completed == 5
    assert summary.frames_received >= 5
    assert summary.effective_fps > 3.0
    assert len(list(frames_dir.glob("tick_*_seq_*.jpg"))) == 5
    assert len(list(frames_dir.glob("tick_*_zoom_*.jpg"))) == 5
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 5
    first = json.loads(lines[0])
    assert first["mode_used"] == "grid"
    assert first["element_count"] == 24
    assert first["completion_tokens"] == 0
    assert "->" in first["action"]
