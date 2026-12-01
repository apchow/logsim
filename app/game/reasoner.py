"""Optional AI reasoner: suggests new failure nodes and workarounds from a breaking-loop report.

Calls an LLM ONLY when explicitly invoked (CLI `game suggest --ai` or `game run --ai`).
Three providers, resolved in order from env:
  1. ANTHROPIC_API_KEY  -> Claude API (messages endpoint)
  2. ANTHROPIC_OAUTH_TOKEN -> Claude subscription login (OAuth token from `claude login`)
  3. GEMINI_API_KEY     -> Gemini API (google-genai)
If none set, returns a deterministic suggestion derived from the loop graph.
Keys stay in gitignored `.env`; never logged.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_TIMEOUT_SEC = 12.0


def _load_env() -> None:
    """Load gitignored .env at repo root (no override of already-set vars)."""
    for candidate in (Path(".env"), Path(__file__).resolve().parents[2] / ".env"):
        if candidate.exists():
            load_dotenv(dotenv_path=candidate, override=False)
            return


def _resolve_provider() -> tuple[str, str] | None:
    """Return (provider_id, api_key) or None."""
    _load_env()
    anthropic = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if anthropic:
        return "anthropic", anthropic
    oauth = os.environ.get("ANTHROPIC_OAUTH_TOKEN", "").strip()
    if oauth:
        return "anthropic-oauth", oauth
    gemini = os.environ.get("GEMINI_API_KEY", "").strip()
    if gemini:
        return "gemini", gemini
    return None


def _build_prompt(report: dict[str, Any]) -> str:
    loop = report.get("loop_reason") or "none"
    tried = report.get("workarounds_attempted", [])
    ladder = sorted({w.get("kind") for w in tried}) if tried else []
    node = report.get("failed_node_id") or "unknown"
    order = report.get("failed_order_id") or "unknown"

    return (
        "You are a senior reverse-logistics architect. Given the following breaking-loop report "
        "from a gamified failure tester, propose:\n"
        "  (a) 2-3 NEW failure kinds not already covered, each with an exact reason string and the "
        "      node where it lives (hub/vehicle/lane/order),\n"
        "  (b) 1-2 NEW workarounds that could resolve the breaking loop,\n"
        "  (c) one paragraph on why the current workaround ladder failed.\n"
        "Be concrete. Cite only entities from the report. No invented metrics.\n\n"
        f"Scenario: {report.get('scenario_id')}\n"
        f"Breaking-loop reason: {loop}\n"
        f"Failed node: {node}\n"
        f"Failed order: {order}\n"
        f"Workaround ladder attempted: {', '.join(ladder) if ladder else 'none'}\n"
        f"Failures injected so far: {json.dumps([f.get('kind') for f in report.get('failures_injected', [])])}"
    )


def _resolve_anthropic_base_url(provider: str) -> str:
    if provider == "anthropic-oauth":
        return os.environ.get("ANTHROPIC_BASE_URL", "http://localhost:5173/api/claude-code")
    return "https://api.anthropic.com/v1/messages"


def _call_anthropic(api_key: str, prompt: str, timeout: float, base_url: str | None) -> str:
    import httpx

    headers = {
        "content-type": "application/json",
        "anthropic-version": "2023-06-01",
    }
    if "oauth" in (base_url or ""):
        headers["Authorization"] = f"Bearer {api_key}"
    else:
        headers["x-api-key"] = api_key

    body = {
        "model": "claude-sonnet-4-5",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": prompt}],
    }
    resp = httpx.post(base_url or "https://api.anthropic.com/v1/messages", headers=headers, json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    blocks = data.get("content", [])
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
    return text.strip()


def _call_gemini(api_key: str, prompt: str, timeout: float) -> str:
    from google import genai

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model="gemini-2.5-pro",
        contents=prompt,
        config={"system_instruction": "You are a senior reverse-logistics architect. Be concrete."},
    )
    return (getattr(resp, "text", "") or "").strip()


def _deterministic_suggestion(report: dict[str, Any]) -> str:
    loop = report.get("loop_reason") or "none"
    return (
        f"**Deterministic fallback** (no AI key configured).\n\n"
        f"Breaking loop: `{loop}`. Current ladder has no resolution for this node.\n\n"
        "Candidate new failures to explore:\n"
        "- `driver_cert_expiry` at vehicle node — certification lapses during shift\n"
        "- `dock_malfunction` at hub node — dock door jam blocks unloading\n"
        "- `returns_quarantine_overflow` at hub node — quarantine storage full before triage\n\n"
        "Candidate workarounds:\n"
        "- `cross_hub_linehaul` — move order to nearest alternative hub with free dock\n"
        "- `3pl_white_glove` — dedicated courier for hazmat/oversize, costlier but bypasses fleet\n"
    )


def loop_payload(report: Any) -> dict[str, Any]:
    """Reduce a GameReport (or its dict form) to the fields the reasoner prompt needs."""
    get = report.get if isinstance(report, dict) else lambda k, d=None: getattr(report, k, d)
    return {
        "scenario_id": get("scenario_id"),
        "loop_reason": get("loop_reason"),
        "failed_node_id": get("failed_node_id"),
        "failed_order_id": get("failed_order_id"),
        "workarounds_attempted": get("workarounds_attempted"),
        "failures_injected": get("failures_injected"),
    }


def suggest_from_loop(report: dict[str, Any], timeout: float = DEFAULT_TIMEOUT_SEC) -> dict[str, str]:
    """Suggest new failures/workarounds from a game report. Returns {source, markdown}."""
    from concurrent.futures import ThreadPoolExecutor
    from concurrent.futures import TimeoutError as FuturesTimeoutError

    resolved = _resolve_provider()
    if resolved is None:
        return {"source": "deterministic_fallback", "markdown": _deterministic_suggestion(report)}
    provider, api_key = resolved
    prompt = _build_prompt(report)

    def _call() -> tuple[str, str]:
        if provider in {"anthropic", "anthropic-oauth"}:
            text = _call_anthropic(api_key, prompt, timeout, _resolve_anthropic_base_url(provider))
            return f"{provider}:claude-sonnet-4-5", text
        if provider == "gemini":
            return "gemini:gemini-2.5-pro", _call_gemini(api_key, prompt, timeout)
        raise RuntimeError(f"Unknown provider: {provider}")

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_call)
    try:
        source, text = future.result(timeout=timeout)
        return {"source": source, "markdown": text}
    except FuturesTimeoutError:
        future.cancel()
        return {
            "source": "deterministic_fallback",
            "markdown": _deterministic_suggestion(report)
            + f"\n\n_API timeout ({timeout:.0f}s); fell back._",
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "source": "deterministic_fallback",
            "markdown": _deterministic_suggestion(report)
            + f"\n\n_API call failed ({type(exc).__name__}); fell back._",
        }
