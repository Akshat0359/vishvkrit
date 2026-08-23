#!/usr/bin/env bash
set -euo pipefail

mkdir -p /app/output

python3 - <<'PY'
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import math
import subprocess

import numpy as np
import soundfile as sf

SAMPLE_RATE = 44_100
CHANNELS = 2
FINAL_RELEASE_SECONDS = 0.4
KALI_COMPAT_DELAY_SAMPLES = 1320
MASTER_INPUT_LEVEL = 1.2445
MASTER_LIMIT = 0.95
STRETCH_CACHE_VERSION = "v3-direct-placement-schedule"
TARGET_TEMPO = 112.0

SOURCE_TEMPOS = {
    "AK_UNDOG_LEAD_VOCALS_CHORUS": 90,
    "AK_UNDOG_VOCAL_BKUP_1": 90,
    "AK_UNDOG_VOCAL_BKUP_4": 90,
    "AK_UNDOG_VOCAL_BKUP_5": 90,
    "DKBEAR_FREE_TALK_DOING_THIS": 117,
    "DKBEAR_FREE_TALK_MUST_DO": 117,
    "DKBEAR_FREE_VOX_VERSE_1A": 117,
    "DKBEAR_FREE_VOX_VERSE_2A": 117,
    "JWOLF_COTG_PERC_SHUTDOWN": 120,
    "LEXUSBLACK_LBMAIN2": 112,
    "MILKNSIZZ_BASH_VOX": 97,
    "MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION": 117,
    "RD_RNB_OTHERPERCUSSIONBEAT_15": 99,
    "RD_RNB_OTHERPERCUSSIONBEAT_16": 99,
    "RD_WORLD_PERCUSSION_DRUMPART_16": 115,
    "Y10_KEYS": 81,
    "Y13_PERCUSSION_3": 70,
    "Y13_SHOUT_2": 70,
    "Y16_PERCUSSION_1": 70,
    "Y55_CLAP_1": 124,
    "YG_RNB_FUNK_PERC_1": 110,
    "YG_RNB_KICK_1": 96,
}

PLACEMENTS = [
    ("YG_RNB_FUNK_PERC_1", 1, 1.0, 1.25),
    ("YG_RNB_FUNK_PERC_1", 1, 4.5, 5.0),
    ("RD_RNB_OTHERPERCUSSIONBEAT_16", 2, 1.25, 4.5),
    ("RD_RNB_OTHERPERCUSSIONBEAT_15", 1, 5.0, 13.0),
    ("YG_RNB_KICK_1", 2, 5.0, 13.0),
    ("Y10_KEYS", 3, 5.0, 13.0),
    ("JWOLF_COTG_PERC_SHUTDOWN", 4, 12.0, 13.0),
    ("RD_RNB_OTHERPERCUSSIONBEAT_16", 1, 13.0, 19.75),
    ("YG_RNB_KICK_1", 2, 13.0, 19.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 17.0, 19.75),
    ("Y13_PERCUSSION_3", 4, 17.0, 19.75),
    ("JWOLF_COTG_PERC_SHUTDOWN", 5, 19.0, 20.0),
    ("DKBEAR_FREE_VOX_VERSE_1A", 9, 12.0, 19.7),
    ("YG_RNB_KICK_1", 1, 20.0, 24.0),
    ("AK_UNDOG_LEAD_VOCALS_CHORUS", 12, 19.75, 23.75),
    ("AK_UNDOG_VOCAL_BKUP_5", 14, 20.0, 24.0),
    ("MILKNSIZZ_BASH_VOX", 17, 20.0, 24.0),
    ("RD_WORLD_PERCUSSION_DRUMPART_16", 8, 23.75, 25.0),
    ("RD_WORLD_PERCUSSION_DRUMPART_16", 8, 31.75, 32.25),
    ("RD_WORLD_PERCUSSION_DRUMPART_16", 8, 35.75, 36.25),
    ("RD_RNB_OTHERPERCUSSIONBEAT_16", 1, 24.0, 27.75),
    ("RD_RNB_OTHERPERCUSSIONBEAT_15", 1, 28.0, 31.75),
    ("RD_RNB_OTHERPERCUSSIONBEAT_15", 1, 32.0, 35.75),
    ("YG_RNB_KICK_1", 2, 24.0, 27.75),
    ("YG_RNB_KICK_1", 2, 28.0, 31.75),
    ("YG_RNB_KICK_1", 2, 32.0, 35.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 24.0, 27.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 28.0, 31.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 32.0, 35.75),
    ("Y13_PERCUSSION_3", 4, 24.0, 27.75),
    ("Y13_PERCUSSION_3", 4, 28.0, 31.75),
    ("Y13_PERCUSSION_3", 4, 32.0, 35.75),
    ("Y16_PERCUSSION_1", 5, 24.0, 36.0),
    ("Y55_CLAP_1", 6, 23.5, 36.0),
    ("Y13_SHOUT_2", 7, 23.75, 24.0),
    ("Y13_SHOUT_2", 7, 25.75, 26.0),
    ("Y13_SHOUT_2", 7, 27.75, 28.0),
    ("Y13_SHOUT_2", 7, 29.75, 30.0),
    ("Y13_SHOUT_2", 7, 31.75, 32.0),
    ("Y13_SHOUT_2", 7, 33.75, 34.0),
    ("AK_UNDOG_VOCAL_BKUP_1", 12, 24.0, 31.75),
    ("AK_UNDOG_VOCAL_BKUP_4", 13, 23.75, 30.0),
    ("AK_UNDOG_VOCAL_BKUP_5", 14, 24.0, 36.0),
    ("AK_UNDOG_VOCAL_BKUP_5", 13, 31.0, 31.75),
    ("AK_UNDOG_VOCAL_BKUP_5", 13, 32.0, 36.0),
    ("MILKNSIZZ_BASH_VOX", 17, 24.0, 36.0),
    ("RD_RNB_OTHERPERCUSSIONBEAT_16", 1, 36.0, 43.75),
    ("YG_RNB_KICK_1", 2, 36.0, 43.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 40.0, 43.75),
    ("Y13_PERCUSSION_3", 4, 40.0, 43.75),
    ("JWOLF_COTG_PERC_SHUTDOWN", 5, 43.0, 43.75),
    ("DKBEAR_FREE_VOX_VERSE_2A", 9, 36.0, 44.0),
    ("AK_UNDOG_LEAD_VOCALS_CHORUS", 17, 40.0, 43.75),
    ("RD_WORLD_PERCUSSION_DRUMPART_16", 8, 43.75, 45.0),
    ("RD_WORLD_PERCUSSION_DRUMPART_16", 8, 51.75, 52.25),
    ("RD_WORLD_PERCUSSION_DRUMPART_16", 8, 55.75, 56.25),
    ("RD_RNB_OTHERPERCUSSIONBEAT_16", 1, 44.0, 47.75),
    ("RD_RNB_OTHERPERCUSSIONBEAT_15", 1, 48.0, 51.75),
    ("RD_RNB_OTHERPERCUSSIONBEAT_15", 1, 52.0, 55.75),
    ("YG_RNB_KICK_1", 2, 44.0, 47.75),
    ("YG_RNB_KICK_1", 2, 48.0, 51.75),
    ("YG_RNB_KICK_1", 2, 52.0, 55.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 44.0, 47.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 48.0, 51.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 52.0, 55.75),
    ("Y13_PERCUSSION_3", 4, 44.0, 47.75),
    ("Y13_PERCUSSION_3", 4, 48.0, 51.75),
    ("Y13_PERCUSSION_3", 4, 52.0, 55.75),
    ("Y16_PERCUSSION_1", 5, 44.0, 56.0),
    ("Y55_CLAP_1", 6, 43.5, 56.0),
    ("Y13_SHOUT_2", 7, 43.75, 44.0),
    ("Y13_SHOUT_2", 7, 45.75, 46.0),
    ("Y13_SHOUT_2", 7, 47.75, 48.0),
    ("Y13_SHOUT_2", 7, 49.75, 50.0),
    ("Y13_SHOUT_2", 7, 51.75, 52.0),
    ("Y13_SHOUT_2", 7, 53.75, 54.0),
    ("AK_UNDOG_VOCAL_BKUP_1", 12, 44.0, 51.75),
    ("AK_UNDOG_VOCAL_BKUP_4", 13, 43.75, 50.0),
    ("AK_UNDOG_VOCAL_BKUP_5", 14, 44.0, 56.0),
    ("AK_UNDOG_VOCAL_BKUP_5", 13, 51.0, 51.75),
    ("AK_UNDOG_VOCAL_BKUP_5", 13, 52.0, 56.0),
    ("MILKNSIZZ_BASH_VOX", 17, 44.0, 56.0),
    ("YG_RNB_KICK_1", 1, 56.0, 59.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 2, 56.0, 59.75),
    ("LEXUSBLACK_LBMAIN2", 11, 56.0, 60.0),
    ("LEXUSBLACK_LBMAIN2", 12, 56.0, 60.0),
    ("AK_UNDOG_VOCAL_BKUP_5", 14, 56.0, 60.0),
    ("YG_RNB_KICK_1", 1, 60.0, 64.0),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 2, 60.0, 64.0),
    ("DKBEAR_FREE_TALK_DOING_THIS", 15, 60.0, 62.0),
    ("DKBEAR_FREE_TALK_MUST_DO", 15, 62.0, 63.9),
    ("MILKNSIZZ_BASH_VOX", 17, 60.0, 64.0),
    ("RD_RNB_OTHERPERCUSSIONBEAT_15", 1, 64.0, 71.75),
    ("YG_RNB_KICK_1", 2, 64.0, 71.75),
    ("MILKNSIZZ_BOSSA_CLUBA_DISTORTED_PERCUSSION", 3, 64.0, 71.75),
    ("Y13_PERCUSSION_3", 4, 64.0, 71.75),
    ("Y16_PERCUSSION_1", 5, 64.0, 71.75),
    ("Y55_CLAP_1", 6, 63.5, 71.75),
    ("Y13_SHOUT_2", 9, 63.75, 64.0),
    ("Y13_SHOUT_2", 9, 65.75, 66.0),
    ("Y13_SHOUT_2", 9, 67.75, 68.0),
    ("Y13_SHOUT_2", 9, 69.75, 70.0),
    ("DKBEAR_FREE_TALK_DOING_THIS", 16, 64.0, 66.0),
    ("DKBEAR_FREE_TALK_MUST_DO", 16, 66.0, 67.9),
    ("DKBEAR_FREE_TALK_DOING_THIS", 16, 68.0, 70.0),
    ("DKBEAR_FREE_TALK_MUST_DO", 16, 70.0, 71.75),
    ("MILKNSIZZ_BASH_VOX", 17, 64.0, 71.75),
]

EFFECTS = [
    (8, -15.0, None, None, None),
    (11, 12.0, None, None, None),
    (14, -10.0, None, None, None),
    (14, -15.0, 56.0, -15.0, 60.0),
    (15, -5.0, None, None, None),
    (16, -15.0, None, None, None),
    (17, -25.0, None, None, None),
]


def load_audio(path):
    data, sample_rate = sf.read(path, dtype="float32", always_2d=True)
    if sample_rate != SAMPLE_RATE:
        raise RuntimeError(f"Expected {SAMPLE_RATE} Hz audio for {path}")
    if data.shape[1] == 1:
        data = np.repeat(data, CHANNELS, axis=1)
    if data.shape[1] != CHANNELS:
        raise RuntimeError(f"Expected mono or stereo audio for {path}")
    return np.asarray(data, dtype=np.float32)


def apply_slice_envelope(data, fade_out):
    if not fade_out:
        return
    ramp_length = min(len(data) // 2, int(0.01 * SAMPLE_RATE))
    if ramp_length > 0:
        ramp = np.arange(ramp_length, dtype=np.float32) / ramp_length
        data[-ramp_length:] *= ramp[::-1, None]


def stretch_audio(data, source_tempo, target_samples, work_dir, cache_key):
    if math.isclose(source_tempo, TARGET_TEMPO, rel_tol=0.0, abs_tol=1e-9):
        stretched = data
    else:
        digest = hashlib.sha256(
            f"{STRETCH_CACHE_VERSION}:{cache_key}".encode()
        ).hexdigest()[:20]
        source_path = work_dir / f"stretch-{digest}-source.wav"
        output_path = work_dir / f"stretch-{digest}-output.wav"
        sf.write(source_path, data, SAMPLE_RATE, subtype="FLOAT")
        subprocess.run(
            [
                "rubberband",
                "--quiet",
                "--fast",
                "--centre-focus",
                "--tempo",
                f"{source_tempo}:{TARGET_TEMPO}",
                str(source_path),
                str(output_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        stretched = load_audio(output_path)
        stretched = np.pad(
            stretched,
            ((KALI_COMPAT_DELAY_SAMPLES, 0), (0, 0)),
        )
    if len(stretched) > target_samples:
        stretched = stretched[:target_samples]
    elif len(stretched) < target_samples:
        stretched = np.pad(stretched, ((0, target_samples - len(stretched)), (0, 0)))
    return np.asarray(stretched, dtype=np.float32)


def source_duration_measures(data, source_tempo):
    duration_seconds = len(data) / SAMPLE_RATE
    sixteenths = math.floor(duration_seconds / 60.0 * source_tempo * 4.0 + 0.5)
    return sixteenths / 16.0


def expand_placements(placements, sources):
    expanded = []
    for placement in placements:
        sound = placement["sound"]
        source_duration = source_duration_measures(sources[sound], SOURCE_TEMPOS[sound])
        measure = placement["start_measure"]
        while measure < placement["end_measure"] - 0.01:
            segment_measures = min(source_duration, placement["end_measure"] - measure)
            expanded.append(
                {
                    **placement,
                    "start_measure": measure,
                    "end_measure": measure + segment_measures,
                    "segment_measures": segment_measures,
                    "source_duration_measures": source_duration,
                }
            )
            measure += source_duration
    return expanded


def remove_overlaps(clips):
    kept = []
    by_track = defaultdict(list)
    for clip in clips:
        by_track[clip["track"]].append(clip)
    for track in sorted(by_track):
        accepted = []
        for clip in sorted(
            by_track[track],
            key=lambda item: (item["start_measure"], item["order"]),
        ):
            if not any(
                prior["start_measure"] < clip["end_measure"] - 0.001
                and prior["end_measure"] > clip["start_measure"] + 0.001
                for prior in accepted
            ):
                accepted.append(clip)
        kept.extend(accepted)
    return kept


def gain_curve(track, total_samples):
    points = []
    for effect_track, start_db, start_measure, end_db, end_measure in EFFECTS:
        if effect_track != track:
            continue
        if start_measure is None:
            points.append((1.0, start_db, False))
        else:
            points.append((start_measure, start_db, True))
            points.append((end_measure, end_db, False))
    if not points:
        return np.ones(total_samples, dtype=np.float32)
    points.sort(key=lambda point: point[0])
    if points[0][0] > 1.0:
        points.insert(0, (1.0, points[0][1], False))

    def sample_for_measure(measure):
        return max(
            0,
            min(
                total_samples,
                round((measure - 1.0) * 240.0 / TARGET_TEMPO * SAMPLE_RATE),
            ),
        )

    curve = np.empty(total_samples, dtype=np.float32)
    curve[: sample_for_measure(points[0][0])] = 10.0 ** (points[0][1] / 20.0)
    for index, point in enumerate(points):
        start = sample_for_measure(point[0])
        end = (
            sample_for_measure(points[index + 1][0])
            if index + 1 < len(points)
            else total_samples
        )
        if end <= start:
            continue
        start_gain = 10.0 ** (point[1] / 20.0)
        if point[2] and index + 1 < len(points):
            end_gain = 10.0 ** (points[index + 1][1] / 20.0)
            curve[start:end] = np.linspace(start_gain, end_gain, end - start, endpoint=False)
        else:
            curve[start:end] = start_gain
    return curve


def master_audio(data, output, work_dir):
    premaster = work_dir / "premaster.wav"
    sf.write(premaster, data, SAMPLE_RATE, subtype="FLOAT")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(premaster),
            "-af",
            (
                f"alimiter=level_in={MASTER_INPUT_LEVEL}:level_out=1:"
                f"limit={MASTER_LIMIT}:attack=0.1:release=100:"
                "level=false:latency=true"
            ),
            "-ar",
            str(SAMPLE_RATE),
            "-ac",
            str(CHANNELS),
            "-c:a",
            "pcm_s16le",
            str(output),
        ],
        check=True,
    )


source_dir = Path("/app/data/source_pack")
output = Path("/app/output/final_mix.wav")
usage_path = Path("/app/output/usage.json")
work_dir = Path("/tmp/audio-smoke-direct-render")
work_dir.mkdir(parents=True, exist_ok=True)

placements = [
    {
        "sound": sound,
        "track": track,
        "start_measure": start,
        "end_measure": end,
        "order": order,
    }
    for order, (sound, track, start, end) in enumerate(PLACEMENTS)
]
used = sorted({placement["sound"] for placement in placements})
packaged = sorted(path.stem for path in source_dir.glob("*.flac"))
if packaged != used or sorted(SOURCE_TEMPOS) != used:
    raise RuntimeError("Source pack does not match the direct placement schedule")

sources = {sound: load_audio(source_dir / f"{sound}.flac") for sound in used}
clips = remove_overlaps(expand_placements(placements, sources))
seconds_per_measure = 240.0 / TARGET_TEMPO
song_end_measure = max(clip["end_measure"] for clip in clips)
song_samples = round((song_end_measure - 1.0) * seconds_per_measure * SAMPLE_RATE)
total_samples = song_samples + round(FINAL_RELEASE_SECONDS * SAMPLE_RATE)
tracks = {
    track: np.zeros((total_samples, CHANNELS), dtype=np.float32)
    for track in sorted({clip["track"] for clip in clips})
}
segment_cache = {}

for clip in clips:
    sound = clip["sound"]
    segment_measures = clip["segment_measures"]
    cache_key = (sound, round(segment_measures, 8))
    segment = segment_cache.get(cache_key)
    if segment is None:
        source = sources[sound]
        sliced = not math.isclose(
            segment_measures,
            clip["source_duration_measures"],
            rel_tol=0.0,
            abs_tol=1e-8,
        )
        if sliced:
            source_seconds = segment_measures * 240.0 / SOURCE_TEMPOS[sound]
            source = source[: min(len(source), int(source_seconds * SAMPLE_RATE))].copy()
        else:
            source = source.copy()
        target_length = round(segment_measures * seconds_per_measure * SAMPLE_RATE)
        segment = stretch_audio(
            source,
            SOURCE_TEMPOS[sound],
            target_length,
            work_dir,
            f"{sound}:{segment_measures:.10f}:{sliced}",
        )
        apply_slice_envelope(segment, sliced)
        segment_cache[cache_key] = segment
    start_sample = round((clip["start_measure"] - 1.0) * seconds_per_measure * SAMPLE_RATE)
    end_sample = min(total_samples, start_sample + len(segment))
    tracks[clip["track"]][start_sample:end_sample] += segment[: end_sample - start_sample]

mix = np.zeros((total_samples, CHANNELS), dtype=np.float32)
for track_number, track_audio in tracks.items():
    mix += track_audio * gain_curve(track_number, total_samples)[:, None]

fade_samples = round(FINAL_RELEASE_SECONDS * SAMPLE_RATE)
mix[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples, endpoint=False)[:, None]
master_audio(mix, output, work_dir)

usage_by_source = defaultdict(list)
for clip in clips:
    usage_by_source[clip["sound"]].append(
        {
            "start_seconds": round((clip["start_measure"] - 1.0) * seconds_per_measure, 6),
            "end_seconds": round((clip["end_measure"] - 1.0) * seconds_per_measure, 6),
            "track": clip["track"],
            "operation": "placement",
        }
    )

usage_path.write_text(
    json.dumps(
        {
            "renderer": "direct-rubberband-numpy-ffmpeg-v3",
            "target_tempo_bpm": TARGET_TEMPO,
            "executed_source_count": len(used),
            "placement_count": len(PLACEMENTS),
            "expanded_clip_count": len(clips),
            "sources": [
                {
                    "source": f"{sound}.flac",
                    "intervals": usage_by_source[sound],
                    "principal_transformations": [
                        "tempo fit",
                        "loop or trim",
                        "track level gain automation",
                    ],
                }
                for sound in used
            ],
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
PY
