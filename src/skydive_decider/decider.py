"""OpenRouter Decisions API client for Perplexity Decider models.

Calls POST https://openrouter.ai/api/v1/decisions using a persistent keep-alive
HTTP client so single-forward-pass probabilistic decisions (`choice` + `noul`)
run with minimal per-tick transport overhead.
"""

from __future__ import annotations

import base64
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from skydive_decider.overlay import UIElement

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
DEFAULT_MODEL = "perplexity/pplx-decider-flash-v1.3:free"


@dataclass(frozen=True, slots=True)
class DecisionResult:
    """Parsed output of one OpenRouter Decisions API forward pass."""

    action: str
    confidence: float
    done_prob: float
    api_ms: float
    probabilities: dict[str, float] = field(default_factory=dict)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost: float = 0.0
    model: str = ""
    raw_id: str = ""

    def top_k(self, k: int = 3) -> list[tuple[str, float]]:
        return sorted(self.probabilities.items(), key=lambda kv: kv[1], reverse=True)[:k]


class DeciderProtocol(Protocol):
    def decide(
        self,
        *,
        goal: str,
        jpeg_bytes: bytes,
        elements: list[UIElement],
        app_name: str,
        ax_diff: str,
        recent_actions: list[str],
    ) -> DecisionResult: ...

    def close(self) -> None: ...


def build_decision_payload(
    *,
    model: str,
    goal: str,
    jpeg_bytes: bytes,
    elements: list[UIElement],
    app_name: str,
    ax_diff: str,
    recent_actions: list[str],
) -> dict[str, Any]:
    """Construct an OpenRouter /api/v1/decisions payload with multimodal state + choices."""
    b64_img = base64.b64encode(jpeg_bytes).decode("ascii")

    # OpenRouter Decisions `choice` allows up to 255 options.
    criteria: dict[str, str] = {
        "wait": "Do nothing this tick because the UI is loading or transitioning.",
        "scroll_down": "Scroll downward on the active window to reveal lower content.",
        "scroll_up": "Scroll upward on the active window to reveal higher content.",
        "press_enter": "Press the Enter/Return key to submit a focused input or search box.",
        "new_tab": "Open a new browser tab with Cmd+T.",
        "done": "Stop because the user's goal is already fully accomplished on screen.",
    }
    for elem in elements[:248]:
        criteria[elem.id] = f"Click {elem.description()} marked [{elem.id}] in the screenshot"

    history_str = ", ".join(recent_actions[-6:]) if recent_actions else "none"
    state_text = (
        f"User goal: {goal}\n"
        f"Frontmost app: {app_name or 'Desktop'}\n"
        f"Recent actions: {history_str}\n"
        f"UI diff since last frame: {ax_diff}"
    )

    return {
        "model": model,
        "state": [
            {"type": "text", "text": state_text},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
            },
        ],
        "questions": {
            "next_action": {
                "type": "choice",
                "instructions": (
                    "Select the single best immediate action to achieve the user's goal "
                    "based on the live desktop screenshot and its numbered labels."
                ),
                "criteria": criteria,
            },
            "task_complete": {
                "type": "noul",
                "instructions": (
                    "Looking at the desktop screenshot, is the user's goal already completely finished?"
                ),
            },
        },
    }


def parse_decision_response(data: dict[str, Any], api_ms: float) -> DecisionResult:
    """Parse an OpenRouter /api/v1/decisions JSON response."""
    answers = data.get("answers") or {}
    next_act = answers.get("next_action") or {}
    task_done = answers.get("task_complete") or {}

    probs_raw = next_act.get("probabilities") or {}
    probs: dict[str, float] = {str(k): float(v) for k, v in probs_raw.items()}

    chosen = str(next_act.get("choice") or "")
    if not chosen and probs:
        chosen = max(probs, key=lambda k: probs[k])
    if not chosen:
        chosen = "wait"

    confidence = float(probs.get(chosen, 0.0))
    done_prob = float(task_done.get("noul", task_done.get("probability", 0.0)) or 0.0)

    usage = data.get("usage") or {}
    return DecisionResult(
        action=chosen,
        confidence=confidence,
        done_prob=done_prob,
        api_ms=api_ms,
        probabilities=probs,
        prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
        completion_tokens=int(usage.get("completion_tokens", 0) or 0),
        cost=float(usage.get("cost", 0.0) or 0.0),
        model=str(data.get("model", "")),
        raw_id=str(data.get("id", "")),
    )


class OpenRouterDeciderClient:
    """Persistent HTTP client for OpenRouter's /api/v1/decisions endpoint."""

    def __init__(
        self,
        api_key: str,
        *,
        model: str = DEFAULT_MODEL,
        endpoint: str = OPENROUTER_DECISIONS_URL,
        timeout: float = 20.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("OPENROUTER_API_KEY is required for OpenRouterDeciderClient")
        self.model = model
        self.endpoint = endpoint
        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout, connect=10.0),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/skydive-decider",
                "X-Title": "skydive-decider",
            },
            limits=httpx.Limits(max_keepalive_connections=4, max_connections=8),
            transport=transport,
        )

    def decide(
        self,
        *,
        goal: str,
        jpeg_bytes: bytes,
        elements: list[UIElement],
        app_name: str,
        ax_diff: str,
        recent_actions: list[str],
    ) -> DecisionResult:
        payload = build_decision_payload(
            model=self.model,
            goal=goal,
            jpeg_bytes=jpeg_bytes,
            elements=elements,
            app_name=app_name,
            ax_diff=ax_diff,
            recent_actions=recent_actions,
        )
        t0 = time.perf_counter()
        resp = self._client.post(self.endpoint, json=payload)
        api_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 400:
            raise RuntimeError(
                f"OpenRouter Decisions API error {resp.status_code}: {resp.text[:500]}"
            )
        return parse_decision_response(resp.json(), api_ms=api_ms)

    def close(self) -> None:
        self._client.close()


class MockDeciderClient:
    """Offline mock decision client for local pipeline latency/unit testing."""

    def __init__(self, *, simulated_api_ms: float = 40.0) -> None:
        self.simulated_api_ms = simulated_api_ms
        self._calls = 0

    def decide(
        self,
        *,
        goal: str,
        jpeg_bytes: bytes,
        elements: list[UIElement],
        app_name: str,
        ax_diff: str,
        recent_actions: list[str],
    ) -> DecisionResult:
        t0 = time.perf_counter()
        if self.simulated_api_ms > 0:
            time.sleep(self.simulated_api_ms / 1000.0)
        self._calls += 1
        api_ms = (time.perf_counter() - t0) * 1000.0

        chosen = elements[0].id if elements else "wait"
        probs = {chosen: 0.82, "wait": 0.14, "done": 0.04}
        return DecisionResult(
            action=chosen,
            confidence=0.82,
            done_prob=0.04,
            api_ms=api_ms,
            probabilities=probs,
            prompt_tokens=320,
            completion_tokens=0,
            cost=0.0,
            model="mock/pplx-decider-flash",
            raw_id=f"mock-{self._calls}",
        )

    def close(self) -> None:
        pass
