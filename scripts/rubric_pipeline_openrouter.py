#!/usr/bin/env python3
"""End-to-end OpenRouter rubric mining pipeline for playtest videos.

The script reads an explicit video list from a JSON config, chooses two solver
videos for training, asks a video-capable OpenRouter model to design negative
and positive predicates, filters them against solver/oracle videos, assigns
negative weights from holdout failures and positive weights from solver
failures, then scores the oracle and holdout solver against the final rubric.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import datetime as dt
import json
import math
import mimetypes
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import threading
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "google/gemini-3.5-flash"
DEFAULT_OUTPUT_DIR_PARENT = "rubric_pipeline_runs"
DEFAULT_BATCH_SIZE = 3
DEFAULT_REPETITIONS = 3
DEFAULT_NEGATIVE_PREDICATE_COUNT = 20
DEFAULT_POSITIVE_PREDICATE_COUNT = 45
NEGATIVE_MIN_ABS_WEIGHT = 1
NEGATIVE_MAX_ABS_WEIGHT = 20
MIN_NORMALIZED_SCORE = -4.0
MAX_NORMALIZED_SCORE = 1.0
DESIGN_TEMPERATURE = 0.7
JUDGE_TEMPERATURE = 0.4
DESIGN_MAX_TOKENS = 12000
JUDGE_MAX_TOKENS = 3000
REQUEST_TIMEOUT_SECONDS = 240
RETRY_SLEEP_SECONDS = 2.0
JUDGE_MAX_WORKERS = 12
UNIQUENESS_MAX_ROUNDS = 8
ALLOWED_CONFIG_KEYS = {
    "retries",
    "model",
    "output_dir",
    "negative_predicate_count",
    "positive_predicate_count",
    "predicate_count",
    "videos",
}
DATA_URL_CACHE: dict[str, str] = {}
DATA_URL_CACHE_LOCK = threading.Lock()
REPORT_FILENAME = "rubric_pipeline_report.json"
RUBRICS_FILENAME = "rubrics.json"
LOG_FILENAME = "pipeline.log"
LOG_PATH: Path | None = None
LOG_LOCK = threading.Lock()
STALE_OUTPUT_PATHS = [
    REPORT_FILENAME,
    RUBRICS_FILENAME,
    LOG_FILENAME,
    "manifest.json",
    "summary.json",
    "summary.csv",
    "predicate_report.json",
    "designed_predicates.json",
    "negative_designed_predicates.json",
    "positive_created_predicates.json",
    "positive_unique_predicates.json",
    "positive_uniqueness_reviews.json",
    "predicates_after_training.json",
    "negative_predicates_after_training.json",
    "positive_predicates_after_oracle.json",
    "final_predicates.json",
    "negative_final_predicates.json",
    "positive_final_predicates.json",
    "holdout_score.csv",
    "design",
    "negative_design",
    "positive_design",
    "positive_uniqueness",
    "training",
    "oracle",
    "oracle_score",
    "holdout",
    "negative_training",
    "negative_oracle",
    "positive_oracle",
    "positive_training",
]


def log(message: str, **details: Any) -> None:
    record = {"at": utc_now(), "message": message}
    if details:
        record["details"] = details
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
    with LOG_LOCK:
        if LOG_PATH:
            with LOG_PATH.open("a") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def configure_log(path: Path) -> None:
    global LOG_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")
    LOG_PATH = path


def read_json(path: Path) -> Any:
    with path.open() as handle:
        return json.load(handle)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def resolve_path(value: str | os.PathLike[str], base: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (base / path).resolve()


def timestamped_output_dir(config_base: Path, run_started: dt.datetime) -> Path:
    timestamp = run_started.astimezone(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parent = config_base / DEFAULT_OUTPUT_DIR_PARENT
    output_dir = parent / timestamp
    suffix = 2
    while output_dir.exists():
        output_dir = parent / f"{timestamp}-{suffix:02d}"
        suffix += 1
    return output_dir.resolve()


def output_dir_from_config(
    config: dict[str, Any],
    config_base: Path,
    run_started: dt.datetime,
) -> Path:
    configured_output_dir = config.get("output_dir")
    if configured_output_dir is None:
        return timestamped_output_dir(config_base, run_started)
    return resolve_path(configured_output_dir, config_base)


def prepare_output_dir(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for relative_path in STALE_OUTPUT_PATHS:
        path = output_dir / relative_path
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()


def print_output_location(output_dir: Path) -> None:
    print(f"Output directory: {output_dir}", flush=True)
    print(f"Report: {output_dir / REPORT_FILENAME}", flush=True)
    print(f"Rubrics: {output_dir / RUBRICS_FILENAME}", flush=True)


def chunks(items: list[dict[str, str]], size: int) -> list[list[dict[str, str]]]:
    return [items[idx : idx + size] for idx in range(0, len(items), size)]


def get_openrouter_key(args: argparse.Namespace) -> str:
    if args.openrouter_key:
        return args.openrouter_key.strip()
    if args.openrouter_key_file:
        return Path(args.openrouter_key_file).expanduser().read_text().strip()
    raise SystemExit(
        "Pass an OpenRouter key with --openrouter-key or --openrouter-key-file."
    )


def validate_config(config: dict[str, Any]) -> None:
    unknown = sorted(set(config) - ALLOWED_CONFIG_KEYS)
    if unknown:
        raise SystemExit(f"Unsupported config key(s): {', '.join(unknown)}")
    required_keys = {"retries", "model", "videos"}
    missing = sorted(required_keys - set(config))
    if missing:
        raise SystemExit(f"Missing required config key(s): {', '.join(missing)}")
    if not isinstance(config["retries"], int) or config["retries"] < 1:
        raise SystemExit("Config key 'retries' must be an integer >= 1.")
    if not isinstance(config["model"], str) or not config["model"].strip():
        raise SystemExit("Config key 'model' must be a non-empty string.")
    if "output_dir" in config and (
        not isinstance(config["output_dir"], str) or not config["output_dir"].strip()
    ):
        raise SystemExit("Config key 'output_dir' must be a non-empty string.")
    for key in ("negative_predicate_count", "positive_predicate_count", "predicate_count"):
        if key in config and (not isinstance(config[key], int) or config[key] < 1):
            raise SystemExit(f"Config key '{key}' must be an integer >= 1.")
    if not isinstance(config["videos"], list):
        raise SystemExit("Config key 'videos' must be a list.")


def negative_predicate_count(config: dict[str, Any]) -> int:
    return int(
        config.get(
            "negative_predicate_count",
            config.get("predicate_count", DEFAULT_NEGATIVE_PREDICATE_COUNT),
        )
    )


def positive_predicate_count(config: dict[str, Any]) -> int:
    return int(
        config.get(
            "positive_predicate_count",
            config.get("predicate_count", DEFAULT_POSITIVE_PREDICATE_COUNT),
        )
    )


def load_videos(config: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    videos_by_type: dict[str, list[str]] = {"oracle": [], "solver": []}
    by_video_id: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()

    for index, item in enumerate(config["videos"], start=1):
        if not isinstance(item, dict):
            raise SystemExit(f"Video entry {index} must be an object.")
        video_type = item.get("type")
        if video_type not in {"oracle", "solver"}:
            raise SystemExit(
                f"Video entry {index} must have type 'oracle' or 'solver', got {video_type!r}."
            )
        if "path" not in item:
            raise SystemExit(f"Video entry {index} is missing path.")

        video_path = Path(str(item["path"])).expanduser()
        if not video_path.is_absolute():
            raise SystemExit(f"Video entry {index} path must be absolute: {video_path}")
        video_path = video_path.resolve()
        if not video_path.exists():
            raise SystemExit(f"Video file missing for entry {index}: {video_path}")

        base_id = f"{video_type}_{video_path.stem}"
        video_id = base_id
        suffix = 2
        while video_id in seen_ids:
            video_id = f"{base_id}_{suffix}"
            suffix += 1
        seen_ids.add(video_id)

        record = {
            "video_id": video_id,
            "type": video_type,
            "source_index": index,
            "path": str(video_path),
        }
        record["path"] = str(video_path)
        records.append(record)
        videos_by_type[video_type].append(video_id)
        by_video_id[video_id] = record

    if len(videos_by_type["solver"]) < 3:
        raise SystemExit("At least 3 solver videos are required: 2 training and 1 holdout.")
    if not videos_by_type["oracle"]:
        raise SystemExit("At least 1 oracle video is required.")
    return records, videos_by_type, by_video_id


def choose_videos(videos_by_type: dict[str, list[str]]) -> dict[str, list[str]]:
    solver_video_ids = videos_by_type["solver"]
    return {
        "training_solver_videos": solver_video_ids[:2],
        "oracle_videos": videos_by_type["oracle"],
        "holdout_solver_videos": solver_video_ids[2:3],
        "unused_solver_videos": solver_video_ids[3:],
    }


def video_data_url(video_path: Path) -> str:
    cache_key = str(video_path.resolve())
    with DATA_URL_CACHE_LOCK:
        cached = DATA_URL_CACHE.get(cache_key)
    if cached:
        return cached

    mime = mimetypes.guess_type(video_path.name)[0] or "video/webm"
    encoded = base64.b64encode(video_path.read_bytes()).decode("ascii")
    data_url = f"data:{mime};base64,{encoded}"
    with DATA_URL_CACHE_LOCK:
        DATA_URL_CACHE[cache_key] = data_url
    return data_url


def clean_json_text(content: str) -> str:
    content = content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)
    if content.startswith("{") and content.endswith("}"):
        return content
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    if match:
        return match.group(0)
    return content


def parse_predicates(
    content: str,
    desired_count: int,
    id_prefix: str,
    start_index: int,
    polarity: str,
    created_at: str,
    source_stage: str,
) -> list[dict[str, str]]:
    parsed = json.loads(clean_json_text(content))
    raw_predicates = parsed.get("predicates") if isinstance(parsed, dict) else parsed
    if not isinstance(raw_predicates, list):
        raise ValueError("Design response must contain a predicates list.")

    predicates: list[dict[str, str]] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_predicates, start=1):
        if isinstance(item, str):
            text = item.strip()
        elif isinstance(item, dict):
            text = str(item.get("predicate", item.get("question", ""))).strip()
        else:
            raise ValueError(f"Unsupported predicate item: {item!r}")
        if not text:
            raise ValueError(f"Predicate {idx} is empty.")
        normalized = re.sub(r"\W+", " ", text.lower()).strip()
        if normalized in seen:
            raise ValueError(f"Duplicate predicate text: {text}")
        seen.add(normalized)
        predicates.append(
            {
                "id": f"{id_prefix}{start_index + idx - 1:02d}",
                "polarity": polarity,
                "predicate": text,
                "created_at": created_at,
                "source_stage": source_stage,
            }
        )

    if len(predicates) != desired_count:
        raise ValueError(f"Expected {desired_count} predicates, got {len(predicates)}.")
    return predicates


def parse_bool_map(content: str, expected_ids: list[str]) -> dict[str, bool]:
    parsed = json.loads(clean_json_text(content))
    if isinstance(parsed, dict) and isinstance(parsed.get("results"), dict):
        parsed = parsed["results"]

    if isinstance(parsed, list):
        parsed = {
            str(item.get("id")): item.get("value", item.get("answer", item.get("holds")))
            for item in parsed
            if isinstance(item, dict)
        }

    if not isinstance(parsed, dict):
        raise ValueError("Judgment response must be a JSON object or list of result objects.")

    results: dict[str, bool] = {}
    lowered_keys = {str(key).lower(): key for key in parsed}
    for predicate_id in expected_ids:
        key = predicate_id
        if key not in parsed and predicate_id.lower() in lowered_keys:
            key = lowered_keys[predicate_id.lower()]
        if key not in parsed:
            raise ValueError(f"Missing predicate id {predicate_id} in judgment response.")

        value = parsed[key]
        if isinstance(value, dict):
            value = value.get("answer", value.get("value", value.get("holds")))
        if isinstance(value, bool):
            results[predicate_id] = value
        elif isinstance(value, str) and value.lower() in {"true", "false"}:
            results[predicate_id] = value.lower() == "true"
        else:
            raise ValueError(f"Cannot parse boolean for {predicate_id}: {value!r}")
    return results


def openrouter_chat(
    key: str,
    model: str,
    prompt: str,
    video_paths: list[Path],
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> dict[str, Any]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for video_path in video_paths:
        content.append(
            {
                "type": "file",
                "file": {
                    "filename": video_path.name,
                    "file_data": video_data_url(video_path),
                },
            }
        )

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
    }

    request = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://localhost",
            "X-Title": "vishvkrit rubric pipeline",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def response_metadata(response: dict[str, Any]) -> dict[str, Any]:
    return {
        key: response[key]
        for key in ("id", "model", "created", "usage")
        if key in response
    }


def negative_design_prompt(count: int, video_ids: list[str]) -> str:
    return "\n".join(
        [
            "You are creating a visual/gameplay quality rubric from two game playtest videos.",
            f"The two attached videos are the training set: {', '.join(video_ids)}.",
            f"Design exactly {count} negative yes/no predicates.",
            "Each predicate must be true of both training videos and must describe a flaw that makes the game worse.",
            "Each predicate must be independently judgeable from a single playtest video with no metadata or external context.",
            "Make the predicates hyper-specific and non-overlapping; no two predicates may target the same defect.",
            "Avoid vague quality words unless the visible evidence is named in the same predicate.",
            "Avoid predicates about filenames, model identity, run duration, benchmark metadata, or this prompt.",
            "Return only valid JSON with this schema:",
            '{"predicates":[{"id":"P01","predicate":"Does ...?"}]}',
        ]
    )


def positive_design_prompt(count: int, oracle_video_ids: list[str]) -> str:
    return "\n".join(
        [
            "You are creating a visual/gameplay quality rubric from oracle game playtest video(s).",
            f"The attached oracle video ids are: {', '.join(oracle_video_ids)}.",
            f"Design exactly {count} positive yes/no predicates.",
            "Each predicate must be true of the oracle video(s) and must describe a feature that makes the game better.",
            "Each predicate must be independently judgeable from a single playtest video with no metadata or external context.",
            "Make the predicates hyper-specific and non-overlapping; no two predicates may target the same positive feature.",
            "Prefer concrete visible or audible evidence such as art direction, level readability, animation, effects, feedback, pacing, controls, UI clarity, objective communication, polish, or game feel.",
            "Avoid vague quality words unless the visible evidence is named in the same predicate.",
            "Avoid predicates about filenames, model identity, run duration, benchmark metadata, or this prompt.",
            "Return only valid JSON with this schema:",
            '{"predicates":[{"id":"P01","predicate":"Does ...?"}]}',
        ]
    )


def positive_replacement_prompt(
    count: int,
    oracle_video_ids: list[str],
    active_predicates: list[dict[str, str]],
) -> str:
    existing = "\n".join(
        f"{item['id']}: {item['predicate']}" for item in active_predicates
    )
    return "\n".join(
        [
            "You are creating additional positive yes/no rubric predicates from oracle game playtest video(s).",
            f"The attached oracle video ids are: {', '.join(oracle_video_ids)}.",
            f"Design exactly {count} new positive predicates.",
            "Each new predicate must be true of the oracle video(s), must describe a feature that makes the game better, and must be judgeable from a single playtest video.",
            "The new predicates must not overlap with each other or with the existing active predicates below.",
            "",
            "Existing active predicates to avoid:",
            existing or "(none)",
            "",
            "Return only valid JSON with this schema:",
            '{"predicates":[{"id":"P01","predicate":"Does ...?"}]}',
        ]
    )


def uniqueness_review_prompt(predicates: list[dict[str, str]]) -> str:
    predicate_lines = "\n".join(
        f"{item['id']}: {item['predicate']}" for item in predicates
    )
    return "\n".join(
        [
            "You are reviewing a list of positive game-quality rubric predicates.",
            "You have no video, no metadata, and no external context. Judge uniqueness only from the text below.",
            "A predicate is not unique if it substantially overlaps another predicate, measures the same visible feature, or differs only by wording.",
            "For each overlapping group, keep the clearest or most specific predicate and mark the other predicate ids for removal.",
            "Return only valid JSON with this schema:",
            '{"is_unique":true,"non_unique_ids":[],"groups":[{"keep_id":"P01","remove_ids":["P02"],"reason":"..."}]}',
            "",
            "Predicates:",
            predicate_lines,
        ]
    )


def judge_prompt(batch: list[dict[str, str]]) -> str:
    lines = [
        "You are given one game playtest video and no other context.",
        "Judge only what is visible or audible in the video.",
        "For each predicate below, decide whether it holds for a meaningful part of the playtest.",
        "Return only valid JSON where each key is the predicate id and each value is a boolean.",
        "Do not include explanations or extra keys.",
        "",
        "Predicates:",
    ]
    for item in batch:
        lines.append(f"{item['id']}: {item['predicate']}")
    return "\n".join(lines)


def call_with_retries(
    action_name: str,
    callback: Any,
    retries: int,
    retry_sleep: float,
) -> Any:
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            return callback(attempt)
        except (
            urllib.error.HTTPError,
            urllib.error.URLError,
            TimeoutError,
            json.JSONDecodeError,
            KeyError,
            ValueError,
        ) as exc:
            body = ""
            if isinstance(exc, urllib.error.HTTPError):
                body = exc.read().decode("utf-8", errors="replace")
            last_error = f"{type(exc).__name__}: {exc} {body}".strip()
            log(f"retrying {action_name} attempt={attempt}/{retries}: {last_error[:300]}")
            time.sleep(retry_sleep * attempt)
    raise RuntimeError(f"Failed {action_name}: {last_error}")


def design_negative_predicates(
    key: str,
    config: dict[str, Any],
    selected: dict[str, list[str]],
    by_video_id: dict[str, dict[str, Any]],
) -> list[dict[str, str]]:
    count = negative_predicate_count(config)
    model = str(config.get("model", DEFAULT_MODEL))
    training_paths = [
        Path(by_video_id[video_id]["path"]) for video_id in selected["training_solver_videos"]
    ]
    prompt = negative_design_prompt(count, selected["training_solver_videos"])

    def attempt_callback(attempt: int) -> list[dict[str, str]]:
        attempt_started_at = utc_now()
        response = openrouter_chat(
            key=key,
            model=model,
            prompt=prompt,
            video_paths=training_paths,
            temperature=DESIGN_TEMPERATURE,
            max_tokens=DESIGN_MAX_TOKENS,
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
        attempt_completed_at = utc_now()
        content = response["choices"][0]["message"].get("content", "")
        predicates = parse_predicates(
            content=content,
            desired_count=count,
            id_prefix="N",
            start_index=1,
            polarity="negative",
            created_at=attempt_completed_at,
            source_stage="negative_design",
        )
        log(
            "negative design attempt completed",
            stage="negative_design",
            attempt=attempt,
            started_at=attempt_started_at,
            completed_at=attempt_completed_at,
            predicate_ids=[predicate["id"] for predicate in predicates],
            response=response_metadata(response),
            content=content,
        )
        return predicates

    log(f"designing {count} negative predicates from {', '.join(selected['training_solver_videos'])}")
    return call_with_retries(
        "negative predicate design",
        attempt_callback,
        int(config.get("retries", 3)),
        RETRY_SLEEP_SECONDS,
    )


def parse_uniqueness_review(content: str, valid_ids: set[str]) -> tuple[set[str], list[dict[str, Any]]]:
    parsed = json.loads(clean_json_text(content))
    if not isinstance(parsed, dict):
        raise ValueError("Uniqueness review response must be a JSON object.")

    non_unique_ids: set[str] = set()
    groups: list[dict[str, Any]] = []

    for predicate_id in parsed.get("non_unique_ids", []):
        if str(predicate_id) in valid_ids:
            non_unique_ids.add(str(predicate_id))

    for group in parsed.get("groups", []):
        if not isinstance(group, dict):
            continue
        keep_id = str(group.get("keep_id", ""))
        remove_ids = [str(item) for item in group.get("remove_ids", [])]
        if not remove_ids and isinstance(group.get("ids"), list):
            group_ids = [str(item) for item in group["ids"] if str(item) in valid_ids]
            if group_ids:
                keep_id = keep_id if keep_id in group_ids else group_ids[0]
                remove_ids = [item for item in group_ids if item != keep_id]
        valid_remove_ids = [item for item in remove_ids if item in valid_ids]
        non_unique_ids.update(valid_remove_ids)
        if valid_remove_ids:
            groups.append(
                {
                    "keep_id": keep_id if keep_id in valid_ids else None,
                    "remove_ids": valid_remove_ids,
                    "reason": str(group.get("reason", "Predicate overlaps another predicate.")),
                }
            )

    return non_unique_ids, groups


def design_positive_predicates(
    key: str,
    config: dict[str, Any],
    selected: dict[str, list[str]],
    by_video_id: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    target_count = positive_predicate_count(config)
    model = str(config.get("model", DEFAULT_MODEL))
    retries = int(config.get("retries", 3))
    oracle_paths = [Path(by_video_id[video_id]["path"]) for video_id in selected["oracle_videos"]]
    all_created: list[dict[str, str]] = []
    active: list[dict[str, str]] = []
    reviews: list[dict[str, Any]] = []
    next_index = 1

    def generate_batch(count: int, prompt: str, source_stage: str) -> list[dict[str, str]]:
        nonlocal next_index

        def attempt_callback(attempt: int) -> list[dict[str, str]]:
            started_at = utc_now()
            response = openrouter_chat(
                key=key,
                model=model,
                prompt=prompt,
                video_paths=oracle_paths,
                temperature=DESIGN_TEMPERATURE,
                max_tokens=DESIGN_MAX_TOKENS,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            completed_at = utc_now()
            content = response["choices"][0]["message"].get("content", "")
            predicates = parse_predicates(
                content=content,
                desired_count=count,
                id_prefix="P",
                start_index=next_index,
                polarity="positive",
                created_at=completed_at,
                source_stage=source_stage,
            )
            log(
                "positive design attempt completed",
                stage=source_stage,
                attempt=attempt,
                started_at=started_at,
                completed_at=completed_at,
                predicate_ids=[predicate["id"] for predicate in predicates],
                response=response_metadata(response),
                content=content,
            )
            return predicates

        predicates = call_with_retries(
            source_stage,
            attempt_callback,
            retries,
            RETRY_SLEEP_SECONDS,
        )
        next_index += len(predicates)
        all_created.extend(predicates)
        return predicates

    log(f"designing {target_count} positive predicates from {', '.join(selected['oracle_videos'])}")
    active.extend(
        generate_batch(
            target_count,
            positive_design_prompt(target_count, selected["oracle_videos"]),
            "positive_design_initial",
        )
    )

    for round_index in range(1, UNIQUENESS_MAX_ROUNDS + 1):
        valid_ids = {item["id"] for item in active}
        review_prompt = uniqueness_review_prompt(active)

        def review_attempt(attempt: int) -> dict[str, Any]:
            started_at = utc_now()
            response = openrouter_chat(
                key=key,
                model=model,
                prompt=review_prompt,
                video_paths=[],
                temperature=JUDGE_TEMPERATURE,
                max_tokens=JUDGE_MAX_TOKENS,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            completed_at = utc_now()
            content = response["choices"][0]["message"].get("content", "")
            remove_ids, groups = parse_uniqueness_review(content, valid_ids)
            return {
                "round": round_index,
                "attempt": attempt,
                "started_at": started_at,
                "completed_at": completed_at,
                "content": content,
                "response": response,
                "non_unique_ids": sorted(remove_ids),
                "groups": groups,
            }

        review = call_with_retries(
            f"positive uniqueness review round {round_index}",
            review_attempt,
            retries,
            RETRY_SLEEP_SECONDS,
        )
        reviews.append(review)
        log(
            "positive uniqueness review completed",
            round=round_index,
            attempt=review["attempt"],
            started_at=review["started_at"],
            completed_at=review["completed_at"],
            non_unique_ids=review["non_unique_ids"],
            groups=review["groups"],
            response=response_metadata(review["response"]),
            content=review["content"],
        )

        remove_ids = set(review["non_unique_ids"])
        if not remove_ids and len(active) == target_count:
            log(f"positive uniqueness review passed with {len(active)} predicates")
            return active, all_created, reviews

        reason_by_id: dict[str, str] = {}
        for group in review["groups"]:
            for remove_id in group["remove_ids"]:
                reason_by_id[remove_id] = group["reason"]
        for item in active:
            if item["id"] in remove_ids:
                item["filtered_stage"] = "positive_uniqueness_review"
                item["filtered_at"] = review["completed_at"]
                item["filtered_reason"] = reason_by_id.get(
                    item["id"],
                    "Removed by zero-context uniqueness reviewer.",
                )
        active = [item for item in active if item["id"] not in remove_ids]
        needed = target_count - len(active)
        if needed > 0:
            log(f"positive uniqueness round {round_index}: replacing {needed} predicates")
            active.extend(
                generate_batch(
                    needed,
                    positive_replacement_prompt(
                        needed,
                        selected["oracle_videos"],
                        active,
                    ),
                    f"positive_design_replacement_round_{round_index}",
                )
            )

    raise RuntimeError(
        f"Positive uniqueness reviewer did not approve {target_count} predicates "
        f"after {UNIQUENESS_MAX_ROUNDS} rounds."
    )


def tally_results(
    predicates: list[dict[str, str]],
    video_ids: list[str],
    records: list[dict[str, Any]],
) -> dict[str, dict[str, dict[str, Any]]]:
    tally: dict[str, dict[str, dict[str, Any]]] = {
        video_id: {
            item["id"]: {
                "predicate": item["predicate"],
                "true_count": 0,
                "false_count": 0,
                "votes": [],
            }
            for item in predicates
        }
        for video_id in video_ids
    }
    for record in records:
        video_id = record["video_id"]
        repetition = record["repetition"]
        for predicate_id, value in record["parsed"].items():
            slot = tally[video_id][predicate_id]
            slot["votes"].append({"repetition": repetition, "value": value})
            if value:
                slot["true_count"] += 1
            else:
                slot["false_count"] += 1
    return tally


def judge_predicates(
    key: str,
    config: dict[str, Any],
    stage_name: str,
    predicates: list[dict[str, str]],
    video_ids: list[str],
    by_video_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    stage_started_at = utc_now()

    if not predicates:
        stage_completed_at = utc_now()
        result = {
            "stage": stage_name,
            "started_at": stage_started_at,
            "completed_at": stage_completed_at,
            "records": [],
            "tally": {},
            "predicates": [],
            "video_ids": video_ids,
        }
        log(
            f"{stage_name}: skipped judgment stage with no predicates",
            stage=stage_name,
            video_ids=video_ids,
            started_at=stage_started_at,
            completed_at=stage_completed_at,
        )
        return result

    model = str(config.get("model", DEFAULT_MODEL))
    retries = int(config.get("retries", 3))

    batches = chunks(predicates, DEFAULT_BATCH_SIZE)
    records: list[dict[str, Any]] = []
    jobs: list[tuple[str, int, int, list[dict[str, str]]]] = []

    for video_id in video_ids:
        video_path = Path(by_video_id[video_id]["path"])
        log(f"{stage_name}: caching video {video_id}")
        video_data_url(video_path)
        log(f"{stage_name}: queued {video_id} with {len(predicates)} predicates")
        for repetition in range(1, DEFAULT_REPETITIONS + 1):
            for batch_index, batch in enumerate(batches, start=1):
                jobs.append((video_id, repetition, batch_index, batch))

    def judge_job(
        video_id: str,
        repetition: int,
        batch_index: int,
        batch: list[dict[str, str]],
    ) -> dict[str, Any]:
        video_path = Path(by_video_id[video_id]["path"])
        expected_ids = [item["id"] for item in batch]
        batch_label = (
            f"{stage_name} video_id={video_id} rep={repetition} "
            f"batch={batch_index} ids={','.join(expected_ids)}"
        )

        def attempt_callback(attempt: int) -> dict[str, Any]:
            call_started_at = utc_now()
            response = openrouter_chat(
                key=key,
                model=model,
                prompt=judge_prompt(batch),
                video_paths=[video_path],
                temperature=JUDGE_TEMPERATURE,
                max_tokens=JUDGE_MAX_TOKENS,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            call_completed_at = utc_now()
            content = response["choices"][0]["message"].get("content", "")
            parsed = parse_bool_map(content, expected_ids)
            result = {
                "stage": stage_name,
                "started_at": call_started_at,
                "completed_at": call_completed_at,
                "video_id": video_id,
                "repetition": repetition,
                "batch_index": batch_index,
                "attempt": attempt,
                "predicate_ids": expected_ids,
                "parsed": parsed,
                "content": content,
                "response": response,
            }
            log(
                "judgment call completed",
                stage=stage_name,
                video_id=video_id,
                repetition=repetition,
                batch_index=batch_index,
                attempt=attempt,
                predicate_ids=expected_ids,
                parsed=parsed,
                response=response_metadata(response),
                content=content,
                started_at=call_started_at,
                completed_at=call_completed_at,
            )
            return result

        return call_with_retries(batch_label, attempt_callback, retries, RETRY_SLEEP_SECONDS)

    log(f"{stage_name}: running {len(jobs)} judgment calls with {JUDGE_MAX_WORKERS} workers")
    with concurrent.futures.ThreadPoolExecutor(max_workers=JUDGE_MAX_WORKERS) as executor:
        future_to_job = {
            executor.submit(judge_job, video_id, repetition, batch_index, batch): (
                video_id,
                repetition,
                batch_index,
            )
            for video_id, repetition, batch_index, batch in jobs
        }
        for future in concurrent.futures.as_completed(future_to_job):
            video_id, repetition, batch_index = future_to_job[future]
            records.append(future.result())
            log(
                f"{stage_name}: completed video_id={video_id} rep={repetition} batch={batch_index}",
                stage=stage_name,
                video_id=video_id,
                repetition=repetition,
                batch_index=batch_index,
            )

    order = {video_id: index for index, video_id in enumerate(video_ids)}
    records.sort(key=lambda item: (order[item["video_id"]], item["repetition"], item["batch_index"]))

    tally = tally_results(predicates, video_ids, records)
    stage_completed_at = utc_now()
    result = {
        "stage": stage_name,
        "started_at": stage_started_at,
        "completed_at": stage_completed_at,
        "model": model,
        "video_ids": video_ids,
        "repetitions": DEFAULT_REPETITIONS,
        "batch_size": DEFAULT_BATCH_SIZE,
        "max_workers": JUDGE_MAX_WORKERS,
        "predicates": predicates,
        "records": records,
        "tally": tally,
    }
    return result


def ids_for_training_survivors(
    predicates: list[dict[str, str]],
    training_result: dict[str, Any],
    training_video_ids: list[str],
    repetitions: int,
) -> set[str]:
    survivor_ids: set[str] = set()
    tally = training_result["tally"]
    for predicate in predicates:
        predicate_id = predicate["id"]
        if all(
            tally[video_id][predicate_id]["true_count"] == repetitions
            for video_id in training_video_ids
        ):
            survivor_ids.add(predicate_id)
    return survivor_ids


def ids_for_oracle_survivors(
    predicates: list[dict[str, str]],
    oracle_result: dict[str, Any],
    oracle_video_ids: list[str],
) -> set[str]:
    survivor_ids: set[str] = set()
    tally = oracle_result["tally"]
    for predicate in predicates:
        predicate_id = predicate["id"]
        if all(tally[video_id][predicate_id]["true_count"] == 0 for video_id in oracle_video_ids):
            survivor_ids.add(predicate_id)
    return survivor_ids


def ids_for_positive_oracle_survivors(
    predicates: list[dict[str, str]],
    oracle_result: dict[str, Any],
    oracle_video_ids: list[str],
    repetitions: int,
) -> set[str]:
    survivor_ids: set[str] = set()
    tally = oracle_result["tally"]
    for predicate in predicates:
        predicate_id = predicate["id"]
        if all(
            tally[video_id][predicate_id]["true_count"] == repetitions
            for video_id in oracle_video_ids
        ):
            survivor_ids.add(predicate_id)
    return survivor_ids


def filter_predicates(predicates: list[dict[str, str]], keep_ids: set[str]) -> list[dict[str, str]]:
    return [predicate for predicate in predicates if predicate["id"] in keep_ids]


def tally_snapshot(
    stage_result: dict[str, Any],
    predicate_id: str,
    score_contributions: dict[str, dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    snapshot: dict[str, Any] = {}
    for video_id, video_tally in stage_result.get("tally", {}).items():
        item = video_tally.get(predicate_id)
        if not item:
            continue
        snapshot[video_id] = {
            "true_count": item["true_count"],
            "false_count": item["false_count"],
        }
        contribution = (score_contributions or {}).get(video_id, {}).get(predicate_id)
        if contribution:
            snapshot[video_id].update(contribution)
    return snapshot


def negative_weight_from_holdout_votes(true_votes: int, total_votes: int) -> int:
    if total_votes < 1:
        return -NEGATIVE_MIN_ABS_WEIGHT
    magnitude = max(
        NEGATIVE_MIN_ABS_WEIGHT,
        math.ceil(NEGATIVE_MAX_ABS_WEIGHT * true_votes / total_votes),
    )
    return -min(NEGATIVE_MAX_ABS_WEIGHT, magnitude)


def assign_negative_weights(
    predicates: list[dict[str, str]],
    holdout_result: dict[str, Any],
    holdout_video_ids: list[str],
    repetitions: int,
) -> list[dict[str, Any]]:
    weighted: list[dict[str, Any]] = []
    total_votes = len(holdout_video_ids) * repetitions
    for predicate in predicates:
        predicate_id = predicate["id"]
        holdout_votes_by_video = {
            video_id: {
                "true_count": holdout_result["tally"][video_id][predicate_id]["true_count"],
                "false_count": holdout_result["tally"][video_id][predicate_id]["false_count"],
            }
            for video_id in holdout_video_ids
        }
        true_votes = sum(item["true_count"] for item in holdout_votes_by_video.values())
        weight = negative_weight_from_holdout_votes(true_votes, total_votes)
        item = dict(predicate)
        item["weight"] = weight
        item["score_when_value"] = True
        item["weighting"] = {
            "assigned": True,
            "formula": "-max(1, ceil(20 * true_votes_on_holdout / total_holdout_votes))",
            "true_votes_on_holdout": true_votes,
            "total_holdout_votes": total_votes,
            "holdout_votes_by_video": holdout_votes_by_video,
        }
        weighted.append(item)
    return weighted


def assign_positive_weights(
    predicates: list[dict[str, str]],
    training_result: dict[str, Any],
    training_video_ids: list[str],
    repetitions: int,
) -> list[dict[str, Any]]:
    weighted: list[dict[str, Any]] = []
    total_votes = len(training_video_ids) * repetitions
    for predicate in predicates:
        predicate_id = predicate["id"]
        false_votes = sum(
            training_result["tally"][video_id][predicate_id]["false_count"]
            for video_id in training_video_ids
        )
        if false_votes == 0:
            weight = 1
        else:
            weight = min(5, 1 + math.ceil(4 * false_votes / total_votes))
        item = dict(predicate)
        item["weight"] = weight
        item["score_when_value"] = True
        item["weighting"] = {
            "assigned": True,
            "formula": "1 if false_votes == 0 else min(5, 1 + ceil(4 * false_votes / total_training_votes))",
            "false_votes_on_training_solvers": false_votes,
            "total_training_votes": total_votes,
        }
        weighted.append(item)
    return weighted


def scored_value(predicate: dict[str, Any]) -> bool:
    return bool(predicate.get("score_when_value", True))


def signed_rubric_weight(predicate: dict[str, Any]) -> int:
    weight = int(predicate.get("weight", 1))
    if predicate["polarity"] == "negative":
        return -abs(weight)
    return abs(weight)


def build_rubrics(predicates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "group": "generated_rubric",
            "items": [
                {
                    "name": predicate["id"].lower(),
                    "predicate": predicate["predicate"],
                    "weight": signed_rubric_weight(predicate),
                }
                for predicate in predicates
            ],
        }
    ]


def score_judged_videos(
    predicates: list[dict[str, Any]],
    judgment_result: dict[str, Any],
    video_ids: list[str],
    repetitions: int,
) -> dict[str, Any]:
    by_predicate = {predicate["id"]: predicate for predicate in predicates}
    max_score = sum(
        int(predicate.get("weight", 1))
        for predicate in predicates
        if int(predicate.get("weight", 1)) > 0
    )
    scores: dict[str, Any] = {
        "videos": {},
        "predicate_contributions": {},
    }

    for video_id in video_ids:
        raw_score = 0
        contributions: dict[str, dict[str, Any]] = {}
        for predicate_id, tally in judgment_result["tally"].get(video_id, {}).items():
            predicate = by_predicate[predicate_id]
            weight = int(predicate.get("weight", 1))
            score_when_value = scored_value(predicate)
            matching_votes = tally["true_count"] if score_when_value else tally["false_count"]
            passed = matching_votes > repetitions / 2
            contribution = weight if passed else 0
            raw_score += contribution
            contributions[predicate_id] = {
                "matching_votes": matching_votes,
                "passed": passed,
                "score_when_value": score_when_value,
                "score_contribution": contribution,
            }

        unclamped_normalized_score = None if max_score == 0 else raw_score / max_score
        normalized_score = (
            None
            if unclamped_normalized_score is None
            else min(MAX_NORMALIZED_SCORE, max(MIN_NORMALIZED_SCORE, unclamped_normalized_score))
        )
        scores["videos"][video_id] = {
            "raw_score": raw_score,
            "max_score": max_score,
            "normalized_score": normalized_score,
            "unclamped_normalized_score": unclamped_normalized_score,
        }
        scores["predicate_contributions"][video_id] = contributions
    return scores


def score_holdout(
    predicates: list[dict[str, Any]],
    holdout_result: dict[str, Any],
    holdout_video_ids: list[str],
    repetitions: int,
) -> dict[str, Any]:
    return score_judged_videos(
        predicates,
        holdout_result,
        holdout_video_ids,
        repetitions,
    )


def format_normalized_score(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f} ({value * 100:.1f}%)"


def video_role(video_id: str, selected: dict[str, list[str]]) -> str:
    if video_id in selected["training_solver_videos"]:
        return "training_solver"
    if video_id in selected["oracle_videos"]:
        return "oracle"
    if video_id in selected["holdout_solver_videos"]:
        return "holdout_solver"
    if video_id in selected["unused_solver_videos"]:
        return "unused_solver"
    return "unselected"


def videos_for_report(
    records: list[dict[str, Any]],
    selected: dict[str, list[str]],
) -> list[dict[str, Any]]:
    return [
        {
            "video_id": record["video_id"],
            "type": record["type"],
            "role": video_role(record["video_id"], selected),
            "source_index": record["source_index"],
            "path": record["path"],
        }
        for record in records
    ]


def stage_snapshots_for_predicate(
    stage_results: dict[str, dict[str, Any]],
    predicate_id: str,
    holdout_score: dict[str, Any],
    oracle_score: dict[str, Any],
) -> dict[str, Any]:
    snapshots: dict[str, Any] = {}
    for stage_name in (
        "negative_training",
        "negative_oracle",
        "positive_oracle",
        "positive_training",
        "holdout",
        "oracle_score",
    ):
        score_contributions = None
        if stage_name == "holdout":
            score_contributions = holdout_score.get("predicate_contributions")
        elif stage_name == "oracle_score":
            score_contributions = oracle_score.get("predicate_contributions")
        snapshot = tally_snapshot(
            stage_results.get(stage_name, {}),
            predicate_id,
            score_contributions,
        )
        if snapshot:
            snapshots[stage_name] = snapshot
    return snapshots


def build_predicate_report(
    run_started_at: str,
    config_path: Path,
    output_dir: Path,
    config: dict[str, Any],
    video_records: list[dict[str, Any]],
    selected: dict[str, list[str]],
    negative_created: list[dict[str, Any]],
    negative_after_training: list[dict[str, Any]],
    negative_final: list[dict[str, Any]],
    positive_created: list[dict[str, Any]],
    positive_unique: list[dict[str, Any]],
    positive_final: list[dict[str, Any]],
    final_predicates: list[dict[str, Any]],
    stage_results: dict[str, dict[str, Any]],
    holdout_score: dict[str, Any],
    oracle_score: dict[str, Any],
    repetitions: int,
) -> dict[str, Any]:
    negative_after_training_ids = {item["id"] for item in negative_after_training}
    negative_final_ids = {item["id"] for item in negative_final}
    positive_unique_ids = {item["id"] for item in positive_unique}
    positive_final_ids = {item["id"] for item in positive_final}
    final_by_id = {item["id"]: item for item in final_predicates}
    rows: list[dict[str, Any]] = []

    for predicate in [*negative_created, *positive_created]:
        predicate_id = predicate["id"]
        polarity = predicate["polarity"]
        filtered_stage = None
        filtered_reason = None

        if polarity == "negative":
            if predicate_id not in negative_after_training_ids:
                filtered_stage = "negative_training_filter"
                filtered_reason = (
                    f"Removed because the negative predicate did not pass {repetitions}/"
                    f"{repetitions} on every training solver video."
                )
            elif predicate_id not in negative_final_ids:
                filtered_stage = "negative_oracle_filter"
                filtered_reason = (
                    "Removed because the negative predicate passed on an oracle video "
                    f"at least 1/{repetitions} times."
                )
        else:
            if predicate_id not in positive_unique_ids:
                filtered_stage = "positive_uniqueness_review"
                filtered_reason = predicate.get(
                    "filtered_reason",
                    "Removed by the zero-context uniqueness reviewer.",
                )
            elif predicate_id not in positive_final_ids:
                filtered_stage = "positive_oracle_filter"
                filtered_reason = (
                    f"Removed because the positive predicate did not pass {repetitions}/"
                    f"{repetitions} on every oracle video."
                )

        final = final_by_id.get(predicate_id)
        selected_for_final = final is not None
        if final:
            weight = final["weight"]
            score_when_value = final["score_when_value"]
            weighting = final["weighting"]
        else:
            weight = None
            score_when_value = None
            weighting = {
                "assigned": False,
                "reason": "Predicate was filtered out before final weighting.",
            }

        rows.append(
            {
                "id": predicate_id,
                "polarity": polarity,
                "predicate": predicate["predicate"],
                "created_at": predicate.get("created_at", run_started_at),
                "source_stage": predicate.get("source_stage", "design"),
                "selected_for_final": selected_for_final,
                "weight": weight,
                "weighting": weighting,
                "score_when_value": score_when_value,
                "filtered_stage": filtered_stage,
                "filtered_reason": filtered_reason,
                "stage_results": stage_snapshots_for_predicate(
                    stage_results,
                    predicate_id,
                    holdout_score,
                    oracle_score,
                ),
            }
        )

    report_created_at = utc_now()
    return {
        "run": {
            "started_at": run_started_at,
            "report_created_at": report_created_at,
            "config_path": str(config_path),
            "output_dir": str(output_dir),
            "report_path": str(output_dir / REPORT_FILENAME),
            "rubrics_path": str(output_dir / RUBRICS_FILENAME),
            "log_path": str(output_dir / LOG_FILENAME),
            "model": str(config.get("model", DEFAULT_MODEL)),
            "retries": int(config.get("retries", 3)),
            "repetitions": repetitions,
            "batch_size": DEFAULT_BATCH_SIZE,
            "judge_max_workers": JUDGE_MAX_WORKERS,
            "negative_predicate_count": negative_predicate_count(config),
            "positive_predicate_count": positive_predicate_count(config),
        },
        "videos": videos_for_report(video_records, selected),
        "rules": {
            "negative_training_filter": (
                f"Keep negative predicates only if they pass {repetitions}/{repetitions} "
                "on each selected training solver video."
            ),
            "negative_oracle_filter": (
                f"Keep negative predicates only if they pass 0/{repetitions} on every oracle video."
            ),
            "positive_uniqueness_review": (
                "Review only predicate text with no video or run context; remove overlapping positive predicates and regenerate replacements until approved."
            ),
            "positive_oracle_filter": (
                f"Keep positive predicates only if they pass {repetitions}/{repetitions} on every oracle video."
            ),
            "positive_weighting": (
                "Weight positive predicates as 1 if false_votes == 0 else min(5, 1 + ceil(4 * false_votes / total_training_votes))."
            ),
            "negative_weighting": (
                "Weight final negative predicates from holdout judgments as -max(1, ceil(20 * true_votes_on_holdout / total_holdout_votes))."
            ),
            "holdout_score": (
                "Negative predicates contribute their negative weight when true on holdout; positive predicates contribute their positive weight when true on holdout. Each predicate contributes its full integer weight only when a majority of judgment repetitions match. Normalized scores are clamped to [-4, 1]."
            ),
            "oracle_score": (
                "After final filtering, score every oracle video with a fresh judgment pass over the final predicates. Negative predicates contribute their negative weight when true; positive predicates contribute their positive weight when true. Each predicate contributes its full integer weight only when a majority of judgment repetitions match. Normalized scores are clamped to [-4, 1]."
            ),
            "rubrics_json": (
                "Write only the final filtered predicates to rubrics.json with Vishvkrit-compatible signed integer weights."
            ),
        },
        "counts": {
            "negative_created": len(negative_created),
            "negative_after_training": len(negative_after_training),
            "negative_final": len(negative_final),
            "positive_created": len(positive_created),
            "positive_unique": len(positive_unique),
            "positive_final": len(positive_final),
            "final_total": len(final_predicates),
        },
        "oracle_score": oracle_score["videos"],
        "holdout_score": holdout_score["videos"],
        "predicates": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="JSON pipeline config file.")
    parser.add_argument("--openrouter-key", help="OpenRouter API key.")
    parser.add_argument("--openrouter-key-file", help="File containing only the OpenRouter API key.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load/select videos and write the consolidated report without calling OpenRouter.",
    )
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    config = read_json(config_path)
    validate_config(config)
    config_base = config_path.parent

    run_started = dt.datetime.now(dt.timezone.utc)
    run_started_at = run_started.isoformat()
    output_dir = output_dir_from_config(config, config_base, run_started)
    prepare_output_dir(output_dir)
    configure_log(output_dir / LOG_FILENAME)

    records, videos_by_type, by_video_id = load_videos(config)
    selected = choose_videos(videos_by_type)
    log(
        "loaded pipeline inputs",
        config_path=str(config_path),
        output_dir=str(output_dir),
        videos=videos_for_report(records, selected),
    )
    log(
        f"selected training solvers={selected['training_solver_videos']}",
        video_ids=selected["training_solver_videos"],
    )
    log(f"selected oracle={selected['oracle_videos']}", video_ids=selected["oracle_videos"])
    log(
        f"selected holdout solver={selected['holdout_solver_videos']}",
        video_ids=selected["holdout_solver_videos"],
    )
    if selected["unused_solver_videos"]:
        log(f"unused solvers={selected['unused_solver_videos']}", video_ids=selected["unused_solver_videos"])

    if args.dry_run:
        write_json(output_dir / RUBRICS_FILENAME, build_rubrics([]))
        report = build_predicate_report(
            run_started_at=run_started_at,
            config_path=config_path,
            output_dir=output_dir,
            config=config,
            video_records=records,
            selected=selected,
            negative_created=[],
            negative_after_training=[],
            negative_final=[],
            positive_created=[],
            positive_unique=[],
            positive_final=[],
            final_predicates=[],
            stage_results={},
            holdout_score={"videos": {}, "predicate_contributions": {}},
            oracle_score={"videos": {}, "predicate_contributions": {}},
            repetitions=DEFAULT_REPETITIONS,
        )
        write_json(output_dir / REPORT_FILENAME, report)
        log(
            "dry run complete",
            report_path=str(output_dir / REPORT_FILENAME),
            rubrics_path=str(output_dir / RUBRICS_FILENAME),
        )
        print_output_location(output_dir)
        return 0

    key = get_openrouter_key(args)
    repetitions = DEFAULT_REPETITIONS

    log("starting negative and positive predicate design concurrently")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        negative_future = executor.submit(
            design_negative_predicates,
            key,
            config,
            selected,
            by_video_id,
        )
        positive_future = executor.submit(
            design_positive_predicates,
            key,
            config,
            selected,
            by_video_id,
        )
        negative_created = negative_future.result()
        positive_unique, positive_created, _positive_uniqueness_reviews = positive_future.result()

    log("starting independent negative-training and positive-oracle validation concurrently")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        negative_training_future = executor.submit(
            judge_predicates,
            key,
            config,
            "negative_training",
            negative_created,
            selected["training_solver_videos"],
            by_video_id,
        )
        positive_oracle_future = executor.submit(
            judge_predicates,
            key,
            config,
            "positive_oracle",
            positive_unique,
            selected["oracle_videos"],
            by_video_id,
        )
        negative_training_result = negative_training_future.result()
        positive_oracle_result = positive_oracle_future.result()

    negative_training_survivor_ids = ids_for_training_survivors(
        negative_created,
        negative_training_result,
        selected["training_solver_videos"],
        repetitions,
    )
    negative_after_training = filter_predicates(negative_created, negative_training_survivor_ids)
    log(
        f"negative training filter kept {len(negative_after_training)}/{len(negative_created)} predicates",
        kept_ids=[predicate["id"] for predicate in negative_after_training],
        removed_ids=[
            predicate["id"]
            for predicate in negative_created
            if predicate["id"] not in negative_training_survivor_ids
        ],
    )

    positive_oracle_survivor_ids = ids_for_positive_oracle_survivors(
        positive_unique,
        positive_oracle_result,
        selected["oracle_videos"],
        repetitions,
    )
    positive_after_oracle = filter_predicates(positive_unique, positive_oracle_survivor_ids)
    log(
        f"positive oracle filter kept {len(positive_after_oracle)}/{len(positive_unique)} predicates",
        kept_ids=[predicate["id"] for predicate in positive_after_oracle],
        removed_ids=[
            predicate["id"]
            for predicate in positive_unique
            if predicate["id"] not in positive_oracle_survivor_ids
        ],
    )

    log("starting negative-oracle filtering and positive-training weighting judgments concurrently")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        negative_oracle_future = executor.submit(
            judge_predicates,
            key,
            config,
            "negative_oracle",
            negative_after_training,
            selected["oracle_videos"],
            by_video_id,
        )
        positive_training_future = executor.submit(
            judge_predicates,
            key,
            config,
            "positive_training",
            positive_after_oracle,
            selected["training_solver_videos"],
            by_video_id,
        )
        negative_oracle_result = negative_oracle_future.result()
        positive_training_result = positive_training_future.result()

    negative_oracle_survivor_ids = ids_for_oracle_survivors(
        negative_after_training,
        negative_oracle_result,
        selected["oracle_videos"],
    )
    negative_final = filter_predicates(negative_after_training, negative_oracle_survivor_ids)
    log(
        f"negative oracle filter kept {len(negative_final)}/{len(negative_after_training)} predicates",
        kept_ids=[predicate["id"] for predicate in negative_final],
        removed_ids=[
            predicate["id"]
            for predicate in negative_after_training
            if predicate["id"] not in negative_oracle_survivor_ids
        ],
    )

    positive_weighted = assign_positive_weights(
        positive_after_oracle,
        positive_training_result,
        selected["training_solver_videos"],
        repetitions,
    )
    log(
        f"positive weighting assigned weights to {len(positive_weighted)} predicates",
        weights={predicate["id"]: predicate["weight"] for predicate in positive_weighted},
    )

    final_predicates_for_judgment = [*negative_final, *positive_weighted]

    log("starting final oracle and holdout judgment passes concurrently")
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        oracle_score_future = executor.submit(
            judge_predicates,
            key,
            config,
            "oracle_score",
            final_predicates_for_judgment,
            selected["oracle_videos"],
            by_video_id,
        )
        holdout_future = executor.submit(
            judge_predicates,
            key,
            config,
            "holdout",
            final_predicates_for_judgment,
            selected["holdout_solver_videos"],
            by_video_id,
        )
        oracle_score_result = oracle_score_future.result()
        holdout_result = holdout_future.result()

    negative_weighted = assign_negative_weights(
        negative_final,
        holdout_result,
        selected["holdout_solver_videos"],
        repetitions,
    )
    log(
        f"negative holdout weighting assigned weights to {len(negative_weighted)} predicates",
        weights={predicate["id"]: predicate["weight"] for predicate in negative_weighted},
    )

    final_predicates = [*negative_weighted, *positive_weighted]
    rubrics = build_rubrics(final_predicates)
    write_json(output_dir / RUBRICS_FILENAME, rubrics)
    log(
        "wrote final rubrics",
        rubrics_path=str(output_dir / RUBRICS_FILENAME),
        item_count=sum(len(group["items"]) for group in rubrics),
    )

    oracle_score = score_judged_videos(
        final_predicates,
        oracle_score_result,
        selected["oracle_videos"],
        repetitions,
    )
    holdout_score = score_holdout(
        final_predicates,
        holdout_result,
        selected["holdout_solver_videos"],
        repetitions,
    )

    stage_results = {
        "negative_training": negative_training_result,
        "negative_oracle": negative_oracle_result,
        "positive_oracle": positive_oracle_result,
        "positive_training": positive_training_result,
        "oracle_score": oracle_score_result,
        "holdout": holdout_result,
    }
    predicate_report = build_predicate_report(
        run_started_at=run_started_at,
        config_path=config_path,
        output_dir=output_dir,
        config=config,
        video_records=records,
        selected=selected,
        negative_created=negative_created,
        negative_after_training=negative_after_training,
        negative_final=negative_weighted,
        positive_created=positive_created,
        positive_unique=positive_unique,
        positive_final=positive_weighted,
        final_predicates=final_predicates,
        stage_results=stage_results,
        holdout_score=holdout_score,
        oracle_score=oracle_score,
        repetitions=repetitions,
    )
    write_json(output_dir / REPORT_FILENAME, predicate_report)

    for predicate in predicate_report["predicates"]:
        log(
            "predicate decision",
            predicate_id=predicate["id"],
            selected_for_final=predicate["selected_for_final"],
            weight=predicate["weight"],
            weighting=predicate["weighting"],
            filtered_stage=predicate["filtered_stage"],
            filtered_reason=predicate["filtered_reason"],
            stage_results=predicate["stage_results"],
        )

    for video_id, video_score in oracle_score["videos"].items():
        log(
            f"FINAL ORACLE SCORE {video_id}: {format_normalized_score(video_score['normalized_score'])} "
            f"({video_score['raw_score']}/{video_score['max_score']})",
            video_id=video_id,
            score=video_score,
        )

    for video_id, video_score in holdout_score["videos"].items():
        log(
            f"holdout {video_id}: raw_score={video_score['raw_score']} "
            f"max_score={video_score['max_score']} "
            f"normalized_score={format_normalized_score(video_score['normalized_score'])}",
            video_id=video_id,
            score=video_score,
        )
    log(
        "complete",
        report_path=str(output_dir / REPORT_FILENAME),
        rubrics_path=str(output_dir / RUBRICS_FILENAME),
        log_path=str(output_dir / LOG_FILENAME),
    )
    print_output_location(output_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
