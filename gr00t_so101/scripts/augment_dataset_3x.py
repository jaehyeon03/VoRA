#!/usr/bin/env python3
"""Create a label-preserving 3x LeRobot dataset from the 50 pre-open episodes."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_SOURCE = Path(
    "/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_preopen50"
)
DEFAULT_OUTPUT = Path(
    "/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_preopen50_aug3x"
)
FFMPEG = Path("/path/to/miniconda3/bin/ffmpeg")
FFPROBE = Path("/path/to/miniconda3/bin/ffprobe")
CAMERA_KEYS = ("observation.images.front", "observation.images.wrist")
VARIANTS = (
    ("original", None),
    ("bright", "eq=brightness=0.04:contrast=1.04:saturation=1.08"),
    ("dark", "eq=brightness=-0.04:contrast=1.04:saturation=0.92"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--video-workers", type=int, default=2)
    return parser.parse_args()


def read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def write_json(path: Path, value: dict) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def update_table(table: pa.Table, episode_index: int, global_index: int) -> pa.Table:
    length = len(table)
    episode_values = pa.array(
        np.full(length, episode_index, dtype=np.int64),
        type=pa.int64(),
    )
    global_values = pa.array(
        np.arange(global_index, global_index + length, dtype=np.int64),
        type=pa.int64(),
    )
    episode_column = table.schema.get_field_index("episode_index")
    index_column = table.schema.get_field_index("index")
    if episode_column < 0 or index_column < 0:
        raise ValueError("Parquet에 episode_index 또는 index가 없습니다.")
    table = table.set_column(episode_column, "episode_index", episode_values)
    return table.set_column(index_column, "index", global_values)


def hardlink_or_copy(source: Path, destination: Path) -> None:
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def frame_count(path: Path) -> int:
    command = [
        str(FFPROBE),
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    return int(result.stdout.strip())


def augment_video(
    source: Path,
    destination: Path,
    video_filter: str | None,
    expected_frames: int,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if video_filter is None:
        hardlink_or_copy(source, destination)
    else:
        command = [
            str(FFMPEG),
            "-n",
            "-v",
            "error",
            "-i",
            str(source),
            "-vf",
            video_filter,
            "-an",
            "-c:v",
            "av1_nvenc",
            "-preset",
            "p4",
            "-cq",
            "30",
            "-b:v",
            "0",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "passthrough",
            "-movflags",
            "+faststart",
            str(destination),
        ]
        subprocess.run(command, check=True)
    actual_frames = frame_count(destination)
    if actual_frames != expected_frames:
        raise ValueError(
            f"영상 프레임 불일치: {destination} "
            f"expected={expected_frames} actual={actual_frames}"
        )


def build_dataset(source: Path, output: Path, video_workers: int) -> None:
    source = source.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"출력 데이터셋이 이미 있습니다: {output}")
    if not FFMPEG.is_file() or not FFPROBE.is_file():
        raise FileNotFoundError("ffmpeg 또는 ffprobe를 찾지 못했습니다.")
    if video_workers < 1 or video_workers > 4:
        raise ValueError("--video-workers는 1~4여야 합니다.")

    info = read_json(source / "meta" / "info.json")
    episodes = read_jsonl(source / "meta" / "episodes.jsonl")
    if int(info["total_episodes"]) != len(episodes):
        raise ValueError("원본 info.json과 episodes.jsonl이 일치하지 않습니다.")
    if len(episodes) != 50:
        raise ValueError(f"원본 episode가 50개가 아닙니다: {len(episodes)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent)
    )
    augmented_episodes: list[dict] = []
    source_records: list[dict] = []
    jobs: list[tuple[Path, Path, str | None, int]] = []
    global_index = 0

    try:
        (staging / "meta").mkdir()
        source_count = len(episodes)
        for variant_index, (variant_name, video_filter) in enumerate(VARIANTS):
            for source_record in episodes:
                source_episode = int(source_record["episode_index"])
                destination_episode = variant_index * source_count + source_episode
                length = int(source_record["length"])
                source_chunk = source_episode // int(info["chunks_size"])
                destination_chunk = destination_episode // int(info["chunks_size"])

                source_parquet = source / info["data_path"].format(
                    episode_chunk=source_chunk,
                    episode_index=source_episode,
                )
                table = pq.read_table(source_parquet)
                if len(table) != length:
                    raise ValueError(f"Parquet 길이 불일치: {source_parquet}")
                table = update_table(table, destination_episode, global_index)
                data_dir = staging / "data" / f"chunk-{destination_chunk:03d}"
                data_dir.mkdir(parents=True, exist_ok=True)
                pq.write_table(
                    table,
                    data_dir / f"episode_{destination_episode:06d}.parquet",
                    compression="zstd",
                )

                for camera_key in CAMERA_KEYS:
                    source_video = source / info["video_path"].format(
                        episode_chunk=source_chunk,
                        episode_index=source_episode,
                        video_key=camera_key,
                    )
                    destination_video = (
                        staging
                        / "videos"
                        / f"chunk-{destination_chunk:03d}"
                        / camera_key
                        / f"episode_{destination_episode:06d}.mp4"
                    )
                    jobs.append(
                        (source_video, destination_video, video_filter, length)
                    )

                augmented_episodes.append(
                    {
                        "episode_index": destination_episode,
                        "tasks": source_record["tasks"],
                        "length": length,
                    }
                )
                source_records.append(
                    {
                        "episode_index": destination_episode,
                        "source_episode_index": source_episode,
                        "augmentation": variant_name,
                        "video_filter": video_filter,
                    }
                )
                global_index += length

        with ThreadPoolExecutor(max_workers=video_workers) as executor:
            futures = [
                executor.submit(augment_video, *job)
                for job in jobs
            ]
            completed = 0
            for future in as_completed(futures):
                future.result()
                completed += 1
                if completed % 20 == 0 or completed == len(futures):
                    print(
                        f"videos: {completed}/{len(futures)}",
                        flush=True,
                    )

        output_info = dict(info)
        output_info["total_episodes"] = len(augmented_episodes)
        output_info["total_frames"] = global_index
        output_info["total_chunks"] = (
            len(augmented_episodes) + int(info["chunks_size"]) - 1
        ) // int(info["chunks_size"])
        output_info["splits"] = {"train": f"0:{len(augmented_episodes)}"}

        write_json(staging / "meta" / "info.json", output_info)
        shutil.copy2(source / "meta" / "stats.json", staging / "meta" / "stats.json")
        shutil.copy2(
            source / "meta" / "modality.json",
            staging / "meta" / "modality.json",
        )
        shutil.copy2(source / "meta" / "tasks.jsonl", staging / "meta" / "tasks.jsonl")
        write_jsonl(staging / "meta" / "episodes.jsonl", augmented_episodes)
        write_jsonl(staging / "meta" / "source_episodes.jsonl", source_records)
        write_json(
            staging / "meta" / "augmentation.json",
            {
                "source": str(source),
                "factor": len(VARIANTS),
                "variants": [
                    {"name": name, "video_filter": video_filter}
                    for name, video_filter in VARIANTS
                ],
                "state_action_changed": False,
                "horizontal_flip": False,
                "spatial_shift": False,
            },
        )

        if len(augmented_episodes) != 150 or global_index != int(info["total_frames"]) * 3:
            raise RuntimeError("3배 episode/frame 검증에 실패했습니다.")
        staging.rename(output)
        print(
            f"완료: {output} episodes={len(augmented_episodes)} "
            f"frames={global_index}",
            flush=True,
        )
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    args = parse_args()
    build_dataset(args.source, args.output, args.video_workers)


if __name__ == "__main__":
    main()
