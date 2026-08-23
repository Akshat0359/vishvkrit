from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .io_utils import atomic_write_json
from .models import TaskManifest, VideoSpec


MIB = 1024 * 1024


def require_binary(name: str) -> str:
    resolved = shutil.which(name)
    if not resolved:
        raise RuntimeError(f"Required executable is unavailable: {name}")
    return resolved


def probe_video(path: Path) -> dict[str, Any]:
    ffprobe = require_binary("ffprobe")
    process = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if process.returncode:
        raise RuntimeError(
            f"ffprobe failed for {path}: {process.stderr.strip()[:1000]}"
        )
    payload = json.loads(process.stdout)
    streams = list(payload.get("streams") or [])
    video_stream = next(
        (stream for stream in streams if stream.get("codec_type") == "video"),
        None,
    )
    if not video_stream:
        raise RuntimeError(f"No video stream found in {path}")
    audio_streams = [
        stream for stream in streams if stream.get("codec_type") == "audio"
    ]
    duration_value = (
        (payload.get("format") or {}).get("duration")
        or video_stream.get("duration")
    )
    duration = float(duration_value or 0)
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Invalid duration for {path}: {duration_value!r}")
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "duration_seconds": duration,
        "width": int(video_stream.get("width") or 0),
        "height": int(video_stream.get("height") or 0),
        "video_codec": video_stream.get("codec_name"),
        "pixel_format": video_stream.get("pix_fmt"),
        "audio_stream_count": len(audio_streams),
        "audio_codecs": [stream.get("codec_name") for stream in audio_streams],
        "format_name": (payload.get("format") or {}).get("format_name"),
    }


def _transcode(
    source: Path,
    destination: Path,
    *,
    target_bytes: int,
    duration_seconds: float,
    has_audio: bool,
    max_width: int,
    max_height: int,
) -> None:
    ffmpeg = require_binary("ffmpeg")
    destination.parent.mkdir(parents=True, exist_ok=True)

    # Design proxies are capped at 5 MiB. The former 300 kbps video plus
    # 96 kbps audio floors made that cap mathematically impossible for clips
    # longer than about 106 seconds, even on the retry path. Keep the higher
    # floors for normal 20 MiB judge proxies, but allow a bounded low-bandwidth
    # profile for the small multi-video design payloads.
    low_bandwidth = target_bytes <= 6 * MIB
    audio_bps = (64_000 if low_bandwidth else 96_000) if has_audio else 0
    total_bps = max(
        160_000 if low_bandwidth else 400_000,
        int((target_bytes * 8 * 0.92) / max(duration_seconds, 0.1)),
    )
    video_bps = max(
        96_000 if low_bandwidth else 300_000,
        min(4_000_000, total_bps - audio_bps),
    )

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-vf",
        (
            "scale="
            f"w='min({max_width},iw)':"
            f"h='min({max_height},ih)':"
            "force_original_aspect_ratio=decrease,"
            "pad=ceil(iw/2)*2:ceil(ih/2)*2"
        ),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-b:v",
        str(video_bps),
        "-maxrate",
        str(int(video_bps * 1.25)),
        "-bufsize",
        str(video_bps * 2),
    ]
    if has_audio:
        command.extend(["-c:a", "aac", "-b:a", str(audio_bps)])
    else:
        command.append("-an")
    command.extend(["-movflags", "+faststart", str(destination)])

    process = subprocess.run(command, check=False, capture_output=True, text=True)
    if process.returncode:
        destination.unlink(missing_ok=True)
        raise RuntimeError(
            f"ffmpeg failed for {source}: {process.stderr.strip()[:1500]}"
        )


def prepare_proxy(
    source: Path,
    destination: Path,
    *,
    target_mb: float,
    max_mb: float,
    max_width: int = 1280,
    max_height: int = 720,
) -> tuple[Path, dict[str, Any]]:
    source_probe = probe_video(source)
    target_bytes = int(target_mb * MIB)
    max_bytes = int(max_mb * MIB)

    can_reuse = (
        source.suffix.lower() == ".mp4"
        and source.stat().st_size <= target_bytes
        and source_probe["video_codec"] == "h264"
        and all(codec == "aac" for codec in source_probe["audio_codecs"])
        and source_probe["width"] <= max_width
        and source_probe["height"] <= max_height
    )
    if can_reuse:
        return source, {
            "mode": "original",
            "source": source_probe,
            "proxy": source_probe,
        }

    if destination.is_file():
        try:
            cached_probe = probe_video(destination)
            duration_delta = abs(
                cached_probe["duration_seconds"] - source_probe["duration_seconds"]
            )
            cached_is_valid = (
                destination.stat().st_size <= max_bytes
                and cached_probe["video_codec"] == "h264"
                and all(codec == "aac" for codec in cached_probe["audio_codecs"])
                and cached_probe["width"] <= max_width
                and cached_probe["height"] <= max_height
                and duration_delta
                <= max(0.25, source_probe["duration_seconds"] * 0.01)
                and (
                    not source_probe["audio_stream_count"]
                    or cached_probe["audio_stream_count"] > 0
                )
            )
            if cached_is_valid:
                return destination, {
                    "mode": "cached_transcode",
                    "source": source_probe,
                    "proxy": cached_probe,
                }
        except (OSError, RuntimeError, ValueError):
            pass
        destination.unlink(missing_ok=True)

    _transcode(
        source,
        destination,
        target_bytes=target_bytes,
        duration_seconds=source_probe["duration_seconds"],
        has_audio=source_probe["audio_stream_count"] > 0,
        max_width=max_width,
        max_height=max_height,
    )
    proxy_probe = probe_video(destination)
    if destination.stat().st_size > max_bytes:
        retry_target = max(
            2 * MIB,
            int(target_bytes * max_bytes / destination.stat().st_size * 0.84),
        )
        _transcode(
            source,
            destination,
            target_bytes=retry_target,
            duration_seconds=source_probe["duration_seconds"],
            has_audio=source_probe["audio_stream_count"] > 0,
            max_width=max_width,
            max_height=max_height,
        )
        proxy_probe = probe_video(destination)

    if destination.stat().st_size > max_bytes:
        raise RuntimeError(
            f"Judge proxy remains over {max_mb:.1f} MiB: "
            f"{destination} ({destination.stat().st_size / MIB:.2f} MiB)"
        )
    duration_delta = abs(
        proxy_probe["duration_seconds"] - source_probe["duration_seconds"]
    )
    if duration_delta > max(0.25, source_probe["duration_seconds"] * 0.01):
        raise RuntimeError(
            f"Proxy duration changed unexpectedly for {source}: "
            f"{source_probe['duration_seconds']:.3f}s -> "
            f"{proxy_probe['duration_seconds']:.3f}s"
        )
    if source_probe["audio_stream_count"] and not proxy_probe["audio_stream_count"]:
        raise RuntimeError(f"Proxy lost the audio stream for {source}")

    return destination, {
        "mode": "transcoded",
        "source": source_probe,
        "proxy": proxy_probe,
    }


def prepare_manifest_media(
    manifest: TaskManifest,
    media_dir: Path,
    *,
    target_mb: float,
    max_mb: float,
    max_width: int = 1280,
    max_height: int = 720,
) -> tuple[TaskManifest, dict[str, Any]]:
    media_dir.mkdir(parents=True, exist_ok=True)
    prepared_videos: list[VideoSpec] = []
    report: dict[str, Any] = {}

    for video in manifest.videos:
        destination = media_dir / f"{video.video_id}.judge.mp4"
        proxy, details = prepare_proxy(
            video.path,
            destination,
            target_mb=target_mb,
            max_mb=max_mb,
            max_width=max_width,
            max_height=max_height,
        )
        prepared_videos.append(
            VideoSpec(
                video_id=video.video_id,
                role=video.role,
                path=proxy.resolve(),
                source_uri=video.source_uri,
            )
        )
        report[video.video_id] = details
        atomic_write_json(media_dir / "media_report.json", report)

    return (
        TaskManifest(
            task_id=manifest.task_id,
            instruction=manifest.instruction,
            videos=tuple(prepared_videos),
            source_path=manifest.source_path,
        ),
        report,
    )
