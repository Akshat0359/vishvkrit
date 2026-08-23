from __future__ import annotations

import base64
import json
import mimetypes
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


API_URL = "https://openrouter.ai/api/v1/chat/completions"


def read_response_body(
    response_handle: Any,
    *,
    timeout_seconds: int,
) -> bytes:
    """Read chunked responses with a real wall-clock body deadline.

    OpenRouter may send whitespace chunks while an upstream multimodal request
    is pending. Those chunks keep a socket timeout alive indefinitely, so the
    deadline must be checked between chunks rather than delegated to urllib.
    """
    deadline = time.monotonic() + timeout_seconds
    chunks: list[bytes] = []
    read_chunk = getattr(response_handle, "read1", response_handle.read)
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError("OpenRouter response body exceeded wall-clock timeout")
        chunk = read_chunk(64 * 1024)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def clean_json_text(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        lines = content.splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].lstrip().startswith("```"):
            lines = lines[:-1]
        content = "\n".join(lines).strip()
    if content.startswith("{") and content.endswith("}"):
        return content
    start = content.find("{")
    end = content.rfind("}")
    if start >= 0 and end > start:
        return content[start : end + 1]
    return content


class OpenRouterClient:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        retries: int,
        timeout_seconds: int,
    ) -> None:
        if not api_key.strip():
            raise ValueError("OpenRouter API key is empty")
        self._api_key = api_key.strip()
        self.model = model
        self.retries = retries
        self.timeout_seconds = timeout_seconds
        self._data_urls: dict[str, str] = {}
        self._cache_lock = threading.Lock()
        self._usage_lock = threading.Lock()
        self._usage = {
            "successful_calls": 0,
            "failed_attempts": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "video_tokens": 0,
            "reported_cost": 0.0,
            "by_action": {},
        }

    def _data_url(self, path: Path) -> str:
        key = str(path.resolve())
        with self._cache_lock:
            existing = self._data_urls.get(key)
            if existing is not None:
                return existing
            mime = mimetypes.guess_type(path.name)[0] or "video/mp4"
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            value = f"data:{mime};base64,{encoded}"
            self._data_urls[key] = value
        return value

    @staticmethod
    def _usage_value(usage: dict[str, Any], key: str) -> int:
        value = usage.get(key, 0)
        return int(value) if isinstance(value, (int, float)) else 0

    def _record_usage(self, response: dict[str, Any], action: str) -> None:
        usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
        prompt_details = (
            usage.get("prompt_tokens_details")
            if isinstance(usage.get("prompt_tokens_details"), dict)
            else {}
        )
        cost = usage.get("cost", 0)
        cost_value = float(cost) if isinstance(cost, (int, float)) else 0.0
        record = {
            "calls": 1,
            "prompt_tokens": self._usage_value(usage, "prompt_tokens"),
            "completion_tokens": self._usage_value(usage, "completion_tokens"),
            "total_tokens": self._usage_value(usage, "total_tokens"),
            "video_tokens": self._usage_value(prompt_details, "video_tokens"),
            "reported_cost": cost_value,
        }
        with self._usage_lock:
            self._usage["successful_calls"] += 1
            for key in (
                "prompt_tokens",
                "completion_tokens",
                "total_tokens",
                "video_tokens",
            ):
                self._usage[key] += record[key]
            self._usage["reported_cost"] += cost_value
            by_action = self._usage["by_action"].setdefault(
                action,
                {
                    "calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "video_tokens": 0,
                    "reported_cost": 0.0,
                },
            )
            for key, value in record.items():
                by_action[key] += value

    def usage_snapshot(self) -> dict[str, Any]:
        with self._usage_lock:
            return json.loads(json.dumps(self._usage))

    def chat_json(
        self,
        *,
        action: str,
        prompt: str,
        video_paths: list[Path],
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for video_path in video_paths:
            content.append(
                {
                    "type": "video_url",
                    "video_url": {"url": self._data_url(video_path)},
                }
            )
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": content}],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "response_format": response_format or {"type": "json_object"},
        }

        last_error = "unknown error"
        for attempt in range(1, self.retries + 1):
            request = urllib.request.Request(
                API_URL,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://localhost",
                    "X-Title": "videoediting rubrics generator",
                },
            )
            try:
                with urllib.request.urlopen(
                    request,
                    timeout=self.timeout_seconds,
                ) as response_handle:
                    raw_body = read_response_body(
                        response_handle,
                        timeout_seconds=self.timeout_seconds,
                    )
                decoded_body = raw_body.decode("utf-8", errors="replace")
                try:
                    response = json.loads(decoded_body)
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        "OpenRouter returned invalid JSON: "
                        f"{decoded_body.strip()[:1000]!r}"
                    ) from exc
                if not isinstance(response, dict):
                    raise ValueError("OpenRouter response must be a JSON object")
                if response.get("error"):
                    raise ValueError(
                        "OpenRouter response error: "
                        f"{json.dumps(response['error'], sort_keys=True)[:1000]}"
                    )
                choices = response.get("choices")
                if not isinstance(choices, list) or not choices:
                    raise ValueError(
                        "OpenRouter response has no choices: "
                        f"{json.dumps(response, sort_keys=True)[:1000]}"
                    )
                raw_content = choices[0]["message"].get("content", "")
                if not str(raw_content).strip():
                    raise ValueError("OpenRouter response content is empty")
                parsed = json.loads(clean_json_text(str(raw_content)))
                if not isinstance(parsed, dict):
                    raise ValueError("Model response must be a JSON object")
                self._record_usage(response, action)
                metadata = {
                    key: response.get(key)
                    for key in ("id", "model", "created", "usage")
                    if key in response
                }
                metadata["attempt"] = attempt
                return parsed, metadata
            except (
                urllib.error.HTTPError,
                urllib.error.URLError,
                TimeoutError,
                json.JSONDecodeError,
                KeyError,
                ValueError,
            ) as exc:
                body = ""
                retryable = True
                if isinstance(exc, urllib.error.HTTPError):
                    retryable = exc.code in {408, 409, 425, 429} or exc.code >= 500
                    try:
                        body = exc.read().decode("utf-8", errors="replace")[:1000]
                    except Exception:
                        body = ""
                last_error = f"{type(exc).__name__}: {exc} {body}".strip()
                with self._usage_lock:
                    self._usage["failed_attempts"] += 1
                if not retryable or attempt == self.retries:
                    break
                delay = min(30.0, (2 ** (attempt - 1)) + random.random())
                time.sleep(delay)
        raise RuntimeError(f"OpenRouter {action} failed: {last_error}")
