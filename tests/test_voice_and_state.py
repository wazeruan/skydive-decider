"""Tests for LiveControlState, voice command parsing, OpenRouter audio client, and goal fencing."""

from __future__ import annotations

import base64
import json
import threading
import time

import httpx
import pytest

from skydive_decider.capture import SyntheticFrameProducer
from skydive_decider.decider import DecisionResult, MockDeciderClient
from skydive_decider.executor import ActionExecutor, resolve_app_name, validate_http_url
from skydive_decider.mailbox import LatestFrameMailbox
from skydive_decider.overlay import UIElement
from skydive_decider.pipeline import RealTimeDecisionPipeline
from skydive_decider.state import DirectAction, LiveControlState
from skydive_decider.voice import (
    DEFAULT_VOICE_MODEL,
    NonBlockingSpeaker,
    OpenRouterVoiceClient,
    VoiceCommand,
    VoiceController,
    apply_voice_command,
    build_voice_payload,
    parse_direct_os_actions,
    parse_local_transcript,
    parse_voice_response,
)


def test_live_control_state_versions_and_staleness() -> None:
    st = LiveControlState()
    assert st.snapshot().goal == ""
    assert st.snapshot().goal_version == 0

    v1 = st.set_goal("Click Settings", transcript="Click Settings")
    assert v1 == 1
    assert not st.is_stale(v1)

    v2 = st.steer("click Submit instead")
    assert v2 == 2
    assert st.is_stale(v1)
    assert not st.is_stale(v2)
    assert "Submit" in st.snapshot().goal

    v3 = st.pause()
    assert st.is_stale(v2)
    assert st.snapshot().paused is True

    st.resume()
    assert not st.is_stale(v3)

    st.stop()
    assert st.is_stale(v3)
    assert st.snapshot().stopped is True


def test_parse_local_transcript_intents() -> None:
    assert parse_local_transcript("stop").intent == "stop"
    assert parse_local_transcript("Pause").intent == "pause"
    assert parse_local_transcript("resume", current_goal="Click A").intent == "resume"
    steer = parse_local_transcript("No, click the green button instead", current_goal="Click blue")
    assert steer.intent == "steer"
    new_goal = parse_local_transcript("Open System Settings")
    assert new_goal.intent == "set_goal"
    assert new_goal.direct_actions == (DirectAction("open_app", "System Settings"),)

    visual_goal = parse_local_transcript("Click the blue Submit button")
    assert visual_goal.intent == "set_goal"
    assert visual_goal.goal == "Click the blue Submit button"


def test_build_and_parse_openrouter_voice_client() -> None:
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt test-wav"
    payload = build_voice_payload(
        model=DEFAULT_VOICE_MODEL,
        wav_bytes=wav_bytes,
        current_goal="Click Settings",
    )
    assert payload["model"] == DEFAULT_VOICE_MODEL
    assert payload["reasoning"] == {"effort": "none"}
    user_parts = payload["messages"][1]["content"]
    audio_part = user_parts[1]
    assert audio_part["type"] == "input_audio"
    assert audio_part["input_audio"]["format"] == "wav"
    assert base64.b64decode(audio_part["input_audio"]["data"]) == wav_bytes

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": (
                                '<think>internal</think>\n```json\n'
                                '{"intent":"steer","transcript":"no click submit",'
                                '"goal":"Click Submit button","reply":"Switching to Submit"}\n```'
                            )
                        }
                    }
                ]
            },
        )

    client = OpenRouterVoiceClient(api_key="test-key", transport=httpx.MockTransport(handler))
    try:
        cmd = client.interpret_wav(wav_bytes, current_goal="Click Settings")
    finally:
        client.close()

    assert cmd.intent == "steer"
    assert cmd.goal == "Click Submit button"
    assert cmd.transcript == "no click submit"
    assert cmd.reply == "Switching to Submit"


def test_parse_voice_response_plain_text_fallback() -> None:
    cmd = parse_voice_response(
        {"choices": [{"message": {"content": "Click the search bar"}}]},
        voice_ms=120.0,
        current_goal="",
        model="test",
    )
    assert cmd.intent == "set_goal"
    assert cmd.goal == "Click the search bar"


def test_parse_voice_response_null_fields_not_coerced_to_none() -> None:
    cmd = parse_voice_response(
        {
            "choices": [
                {
                    "message": {
                        "content": '{"intent":"pause","goal":null,"transcript":null,"reply":null}'
                    }
                }
            ]
        },
        voice_ms=10.0,
        current_goal="Click Settings",
        model="test",
    )
    assert cmd.intent == "pause"
    assert cmd.goal == ""
    assert cmd.transcript == ""
    assert cmd.reply == ""


def test_pause_if_version_prevents_stale_pause() -> None:
    st = LiveControlState(initial_goal="Goal A")
    v1 = st.snapshot().goal_version
    v2 = st.set_goal("Goal B")
    assert st.pause_if_version(v1) is False
    assert st.snapshot().paused is False
    assert st.pause_if_version(v2) is True
    assert st.snapshot().paused is True


def test_pipeline_fences_stale_action_when_voice_interrupts_mid_flight() -> None:
    state = LiveControlState(initial_goal="Click Settings")
    mailbox = LatestFrameMailbox()
    producer = SyntheticFrameProducer(mailbox, fps=30, width=640, height=360)
    executed_clicks: list[str] = []

    class RecordingExecutor(ActionExecutor):
        def click(self, x: float, y: float, label: str = ""):
            executed_clicks.append(label)
            return super().click(x, y, label=label)

    class InterruptingDecider:
        def __init__(self) -> None:
            self.calls = 0

        def decide(
            self,
            *,
            goal: str,
            jpeg_bytes: bytes,
            elements: list[UIElement],
            app_name: str,
            ax_diff: str,
            recent_actions: list[str],
            type_candidates: list[str] | None = None,
            is_zoom: bool = False,
        ) -> DecisionResult:
            self.calls += 1
            if self.calls == 1:
                # Simulate user speaking a new command WHILE API call #1 is in flight!
                apply_voice_command(
                    state,
                    VoiceCommand(
                        intent="set_goal",
                        goal="Click Submit",
                        transcript="Click Submit",
                    ),
                )
            chosen = elements[0].id if elements else "wait"
            return DecisionResult(
                action=chosen,
                confidence=0.90,
                done_prob=0.05,
                api_ms=10.0,
                probabilities={chosen: 0.90, "wait": 0.10},
            )

        def close(self) -> None:
            pass

    decider = InterruptingDecider()
    executor = RecordingExecutor(execute=False)
    pipeline = RealTimeDecisionPipeline(
        control_state=state,
        producer=producer,
        mailbox=mailbox,
        decider=decider,
        executor=executor,
        mode="grid",
        grid_rows=4,
        grid_cols=4,
    )
    summary = pipeline.run(max_ticks=2)

    assert summary.ticks_completed == 2
    assert summary.fenced_ticks == 1
    assert summary.ticks[0].fenced is True
    assert summary.ticks[1].fenced is False
    assert summary.ticks[1].goal_version == 2
    # Tick 1 was fenced so only tick 2 dispatched a click!
    assert len(executed_clicks) == 1


def test_parse_direct_os_actions_and_handoff() -> None:
    acts, follow = parse_direct_os_actions("Open Chrome")
    assert acts == [DirectAction("open_app", "Google Chrome")]
    assert follow == ""

    acts2, follow2 = parse_direct_os_actions("Open Chrome and go to YouTube")
    assert acts2 == [
        DirectAction("open_app", "Google Chrome"),
        DirectAction("open_url", "https://www.youtube.com"),
    ]
    assert follow2 == ""

    acts3, follow3 = parse_direct_os_actions("Open YouTube and click the first video")
    assert acts3 == [DirectAction("open_url", "https://www.youtube.com")]
    assert follow3 == "click the first video"

    acts4, follow4 = parse_direct_os_actions("Search reinforcement learning on YouTube")
    assert len(acts4) == 1 and acts4[0].kind == "open_url"
    assert "youtube.com/results?search_query=reinforcement+learning" in acts4[0].arg
    assert follow4 == ""

    acts5, follow5 = parse_direct_os_actions("Type hello world and press enter")
    assert acts5 == [
        DirectAction("type_text", "hello world"),
        DirectAction("hotkey", "enter"),
    ]
    assert follow5 == ""

    acts6, follow6 = parse_direct_os_actions("Click the blue Settings button")
    assert acts6 == []
    assert follow6 == "Click the blue Settings button"


def test_url_validation_and_app_aliases() -> None:
    assert resolve_app_name("chrome") == "Google Chrome"
    assert resolve_app_name("Chrome browser") == "Google Chrome"
    assert resolve_app_name("Spotify application") == "Spotify"
    acts_cb, _ = parse_direct_os_actions("Open Chrome browser")
    assert acts_cb == [DirectAction("open_app", "Google Chrome")]
    acts_sp, _ = parse_direct_os_actions("Open Spotify application")
    assert acts_sp == [DirectAction("open_app", "Spotify")]
    acts_yt, _ = parse_direct_os_actions("Open YouTube website")
    assert acts_yt == [DirectAction("open_url", "https://www.youtube.com")]
    assert validate_http_url("youtube.com") == "https://youtube.com"
    with pytest.raises(ValueError):
        validate_http_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        validate_http_url("javascript:alert(1)")


def test_voice_dedup_and_echo_suppression() -> None:
    st = LiveControlState()
    received: list[VoiceCommand] = []
    ctrl = VoiceController(
        backend="local",
        control_state=st,
        dedup_window_s=3.0,
        on_command=received.append,
    )
    cmd = parse_local_transcript("Open YouTube")
    ctrl._handle_command(cmd)
    ctrl._handle_command(cmd)  # Duplicate within 3s should be dropped
    assert len(received) == 1

    spk = NonBlockingSpeaker(enabled=True)
    spk._last_spoken_norm = "opening httpswwwyoutubecom"
    spk._last_spoken_mono = time.monotonic()
    spk._speaking_until_mono = time.monotonic() + 2.0
    assert spk.is_likely_echo("Open YouTube") is True


def test_compound_os_action_then_visual_decider_handoff() -> None:
    st = LiveControlState()
    acts, follow = parse_direct_os_actions("Open YouTube and click the blue Settings button")
    st.enqueue_actions(acts, follow_up_goal=follow, transcript="Open YouTube and click Settings")

    mailbox = LatestFrameMailbox()
    producer = SyntheticFrameProducer(mailbox, fps=30, width=640, height=360)
    decider = MockDeciderClient(simulated_api_ms=10.0)
    executor = ActionExecutor(execute=False)

    pipeline = RealTimeDecisionPipeline(
        control_state=st,
        producer=producer,
        mailbox=mailbox,
        decider=decider,
        executor=executor,
        mode="grid",
        grid_rows=4,
        grid_cols=4,
    )
    summary = pipeline.run(max_ticks=2)
    assert summary.ticks_completed == 2
    assert summary.ticks[0].mode_used == "os_action"
    assert "open_url('https://www.youtube.com')" in summary.ticks[0].exec_detail
    assert summary.ticks[1].mode_used == "grid"
    assert "[dry-run] click(" in summary.ticks[1].exec_detail

