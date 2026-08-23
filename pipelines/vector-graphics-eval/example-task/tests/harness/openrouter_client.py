from __future__ import annotations

import base64
import json
import mimetypes
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"


class OpenRouterError(RuntimeError):
    pass


def api_key() -> str:
    for name in ("OPENROUTER_API_KEY", "JUDGE_TOKEN", "LLM_JUDGE_API_KEY"):
        value = os.environ.get(name)
        if value:
            return value
    raise OpenRouterError("OpenRouter API key not found in the verifier environment")


def data_url(path: Path) -> str:
    mime, _ = mimetypes.guess_type(path.name)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime or 'application/octet-stream'};base64,{encoded}"


def response_text(message: dict[str, Any]) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(item.get("text") or item.get("content") or "")
            if isinstance(item, dict)
            else str(item)
            for item in content
        )
    return ""


def parse_json_response(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if match:
        return json.loads(match.group(1))
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        return json.loads(match.group(0))
    raise ValueError("judge response did not contain a JSON object")


def chat_completion(
    *,
    messages: list[dict[str, Any]],
    model: str,
    max_tokens: int,
    timeout: int,
    attempts: int = 5,
) -> dict[str, Any]:
    url = (
        os.environ.get("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL
    ).rstrip("/") + "/chat/completions"
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "stream": False,
            "response_format": {"type": "json_object"},
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key()}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://parsewave.local/vishvkrit",
                "X-Title": "vishvkrit vector reconstruction verifier",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = json.loads(response.read().decode("utf-8", errors="replace"))
            choice = (raw.get("choices") or [{}])[0]
            text = response_text(choice.get("message") or {})
            if not text.strip():
                raise OpenRouterError("judge returned an empty response")
            return {
                "model": model,
                "raw_response": raw,
                "text": text,
                "json": parse_json_response(text),
            }
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            ValueError,
            OpenRouterError,
        ) as exc:
            if isinstance(exc, urllib.error.HTTPError):
                detail = exc.read().decode("utf-8", errors="replace")
                last_error = OpenRouterError(f"HTTP {exc.code}: {detail[:1200]}")
            else:
                last_error = exc
            if attempt < attempts:
                time.sleep(min(10.0, 1.5 * attempt))
    raise OpenRouterError(
        f"OpenRouter request failed after {attempts} attempts: {last_error}"
    )
