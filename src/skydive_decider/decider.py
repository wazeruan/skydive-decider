"""OpenRouter Decisions API client for Perplexity Decider models.

Calls POST https://openrouter.ai/api/v1/decisions using a persistent keep-alive
HTTP client so single-forward-pass probabilistic decisions (`choice` + `noul`)
run with minimal per-tick transport overhead.
"""

from __future__ import annotations

import base64
import re
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from skydive_decider.executor import APP_ALIASES
from skydive_decider.overlay import UIElement

OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"
DEFAULT_MODEL = "perplexity/pplx-decider-flash-v1.3:free"

_SITE_DOMAINS: dict[str, str] = {
    "youtube": "youtube.com",
    "gmail": "mail.google.com",
    "github": "github.com",
    "chatgpt": "chatgpt.com",
    "openrouter": "openrouter.ai",
    "arxiv": "arxiv.org",
    "reddit": "reddit.com",
    "wikipedia": "wikipedia.org",
    "notion": "notion.so",
    "bilibili": "bilibili.com",
    "google scholar": "scholar.google.com",
}


def extract_typeable_candidates(goal: str) -> list[str]:
    """Derive short type-and-Enter candidate strings from a spoken goal.

    These are exposed as visually-gated choices (`type_0`, `type_1`, ...) so the
    decision model can type into Spotlight, a browser address bar, or a search box
    ONLY after visually focusing it on screen.
    """
    low = goal.lower()
    out: list[str] = []

    def add(s: str) -> None:
        clean = " ".join(s.strip().split())
        if clean and clean.lower() not in {x.lower() for x in out}:
            out.append(clean)

    # Explicit search/type phrases
    for pat in (
        r"(?:search(?:\s+for)?|look\s+up)\s+([a-z0-9 _.-]{2,50}?)(?:\s+(?:on|in)\s+\w+|\s+and\b|[.,!?]|$)",
        r"\btype\s+([a-z0-9 _.:/-]{1,60}?)(?:\s+and\b|[.,!?]|$)",
    ):
        for m in re.finditer(pat, goal, flags=re.IGNORECASE):
            add(m.group(1))

    # Explicit domains
    for m in re.finditer(r"\b([a-z0-9-]+(?:\.[a-z0-9-]+)+)\b", goal, flags=re.IGNORECASE):
        add(m.group(1).lower())

    # Known sites
    for site, domain in _SITE_DOMAINS.items():
        if re.search(rf"\b{re.escape(site)}\b", low):
            add(domain)

    # Known apps mentioned in goal
    for alias, full_name in APP_ALIASES.items():
        if re.search(rf"\b{re.escape(alias)}\b", low):
            add(full_name)

    return out[:4]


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
        type_candidates: list[str] | None = None,
        is_zoom: bool = False,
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
    type_candidates: list[str] | None = None,
    is_zoom: bool = False,
) -> dict[str, Any]:
    """Construct an OpenRouter /api/v1/decisions payload with multimodal state + choices."""
    b64_img = base64.b64encode(jpeg_bytes).decode("ascii")

    criteria: dict[str, str] = {}
    if is_zoom:
        criteria["cancel_zoom"] = "The exact click target is NOT inside this zoomed region; zoom back out."
        for elem in elements[:240]:
            criteria[elem.id] = (
                f"Move mouse and click exact sub-region [{elem.id}] at ({int(elem.center_x)}, {int(elem.center_y)})"
            )
    else:
        criteria = {
            "wait": "Do nothing this tick because a page/app is actively loading.",
            "hotkey_cmd_space": (
                "Press Cmd+Space to open macOS Spotlight search bar (use this when the target app "
                "like Chrome or Spotify is NOT visible on screen yet)."
            ),
            "hotkey_cmd_l": (
                "Press Cmd+L to focus the browser URL address bar (use this when a browser like "
                "Chrome or Safari is already open and you need to navigate to a website)."
            ),
            "scroll_down": "Scroll downward on the active window to reveal lower content.",
            "scroll_up": "Scroll upward on the active window to reveal earlier content.",
            "press_enter": "Press Enter/Return to submit the currently focused search/address box.",
            "new_tab": "Open a new browser tab with Cmd+T.",
            "done": "Stop because the user's goal is already fully accomplished on screen.",
        }
        for idx, cand in enumerate((type_candidates or [])[:4]):
            criteria[f"type_{idx}"] = (
                f"Type '{cand}' and press Enter (ONLY pick this if Spotlight, a browser address bar, "
                f"or a text input box is ALREADY visible and focused on screen)."
            )
        max_elems = max(0, 254 - len(criteria))
        for elem in elements[:max_elems]:
            criteria[elem.id] = f"Move cursor and click {elem.description()} marked [{elem.id}] in the screenshot"

    history_str = ", ".join(recent_actions[-6:]) if recent_actions else "none"
    stage_note = (
        "ZOOMED VIEW: Pick the exact fine cell [zR_C] centered on the target button/icon."
        if is_zoom
        else "FULL DESKTOP VIEW: Pick the best next cursor click, Spotlight/browser shortcut, or typing action."
    )
    state_text = (
        f"User goal: {goal}\n"
        f"View: {stage_note}\n"
        f"Frontmost app: {app_name or 'Desktop'}\n"
        f"Recent actions: {history_str}\n"
        f"UI diff since last frame: {ax_diff}"
    )

    instructions = (
        "This is a zoomed-in crop of the desktop with yellow fine grid labels [z0_0..z3_3]. "
        "Select the exact cell [zR_C] sitting directly on the desired click target, or cancel_zoom."
        if is_zoom
        else (
            "Select the single best immediate desktop action to achieve the user's goal based on "
            "the live screenshot. Prefer clicking visible icons/buttons or using Cmd+Space (Spotlight) "
            "and typing when an app is not yet on screen."
        )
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
                "instructions": instructions,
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
                "HTTP-Referer": "https://github.com/wazeruan/skydive-decider",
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
        type_candidates: list[str] | None = None,
        is_zoom: bool = False,
    ) -> DecisionResult:
        payload = build_decision_payload(
            model=self.model,
            goal=goal,
            jpeg_bytes=jpeg_bytes,
            elements=elements,
            app_name=app_name,
            ax_diff=ax_diff,
            recent_actions=recent_actions,
            type_candidates=type_candidates,
            is_zoom=is_zoom,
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
        type_candidates: list[str] | None = None,
        is_zoom: bool = False,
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
