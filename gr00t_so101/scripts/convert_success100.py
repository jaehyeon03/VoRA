#!/usr/bin/env python3
"""대시보드 LeRobot v3 에피소드의 개별 task를 보존해 GR00T N1.5 v2로 병합한다."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


DEFAULT_SOURCE = Path("/path/to/datasets/pick_to_bowl/success")
DEFAULT_OUTPUT = Path(
    "/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_preopen50"
)
DEFAULT_MODALITY = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "so101_dualcam__modality.json"
)
REQUIRED_COLUMNS = {"action", "observation.state", "timestamp"}
CAMERA_MAPPING = {
    "observation.images.front": "observation.images.front",
    "observation.images.wrist": "observation.images.wrist",
}


def parse_args() -> argparse.Namespace:
    """변환 경로를 명령행에서 받는다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--modality", type=Path, default=DEFAULT_MODALITY)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    """JSON 파일을 읽는다."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def write_json(path: Path, value: dict) -> None:
    """JSON 파일을 보기 좋은 형식으로 저장한다."""
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def numeric_stats(values: np.ndarray) -> dict[str, list[float]]:
    """GR00T 정규화에 필요한 통계를 계산한다."""
    return {
        "min": values.min(axis=0).astype(float).tolist(),
        "max": values.max(axis=0).astype(float).tolist(),
        "mean": values.mean(axis=0).astype(float).tolist(),
        "std": values.std(axis=0).astype(float).tolist(),
        "q01": np.quantile(values, 0.01, axis=0).astype(float).tolist(),
        "q99": np.quantile(values, 0.99, axis=0).astype(float).tolist(),
    }


def convert_table(
    source_table: pa.Table,
    episode_index: int,
    global_start: int,
    task_index: int,
) -> tuple[pa.Table, np.ndarray, np.ndarray]:
    """한 에피소드의 인덱스와 성공 종료 필드를 v2 형식으로 만든다."""
    codes = set(source_table.column_names)
    if not REQUIRED_COLUMNS.issubset(codes):
        missing = sorted(REQUIRED_COLUMNS - codes)
        raise ValueError(f"필수 컬럼이 없습니다: {missing}")

    actions = np.asarray(source_table.column("action").to_pylist(), dtype=np.float32)
    states = np.asarray(source_table.column("observation.state").to_pylist(), dtype=np.float32)
    timestamps = np.asarray(source_table.column("timestamp").to_pylist(), dtype=np.float32)
    frame_count = len(source_table)
    if actions.shape != (frame_count, 6) or states.shape != (frame_count, 6):
        raise ValueError(f"관절 차원이 6이 아닙니다: action={actions.shape}, state={states.shape}")
    if frame_count == 0 or np.any(np.diff(timestamps) < 0):
        raise ValueError("빈 에피소드이거나 timestamp가 역순입니다.")

    vector_type = pa.list_(pa.float32(), 6)
    next_done = np.zeros(frame_count, dtype=bool)
    next_done[-1] = True
    converted = pa.Table.from_arrays(
        [
            pa.array(states.tolist(), type=vector_type),
            pa.array(actions.tolist(), type=vector_type),
            pa.array(timestamps, type=pa.float32()),
            pa.array(np.arange(frame_count), type=pa.int64()),
            pa.array(np.full(frame_count, task_index), type=pa.int64()),
            pa.array(np.full(frame_count, task_index), type=pa.int64()),
            pa.array(np.full(frame_count, episode_index), type=pa.int64()),
            pa.array(np.arange(global_start, global_start + frame_count), type=pa.int64()),
            pa.array(np.zeros(frame_count, dtype=np.float32), type=pa.float32()),
            pa.array(next_done, type=pa.bool_()),
        ],
        names=[
            "observation.state",
            "action",
            "timestamp",
            "frame_index",
            "annotation.human.action.task_description",
            "task_index",
            "episode_index",
            "index",
            "next.reward",
            "next.done",
        ],
    )
    return converted, actions, states


def video_feature(source_feature: dict) -> dict:
    """v3 영상 메타데이터를 v2 키 이름으로 바꾼다."""
    details = source_feature["info"]
    return {
        "dtype": "video",
        "shape": source_feature["shape"],
        "names": ["height", "width", "channel"],
        "video_info": {
            "video.fps": details["video.fps"],
            "video.codec": details["video.codec"],
            "video.pix_fmt": details["video.pix_fmt"],
            "video.is_depth_map": details["is_depth_map"],
            "has_audio": details["has_audio"],
        },
    }


def build_info(reference: dict, episode_count: int, frame_count: int, task_count: int) -> dict:
    """N1.5 로더가 읽는 v2 info.json을 만든다."""
    source_features = reference["features"]
    features = {
        destination: video_feature(source_features[source])
        for destination, source in CAMERA_MAPPING.items()
    }
    features.update(
        {
            "observation.state": source_features["observation.state"],
            "action": source_features["action"],
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "annotation.human.action.task_description": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "next.reward": {"dtype": "float32", "shape": [1]},
            "next.done": {"dtype": "bool", "shape": [1]},
        }
    )
    return {
        "codebase_version": "v2.0",
        "robot_type": "so101_follower",
        "total_episodes": episode_count,
        "total_frames": frame_count,
        "total_tasks": task_count,
        "total_videos": len(CAMERA_MAPPING),
        "total_chunks": math.ceil(episode_count / 1000),
        "chunks_size": 1000,
        "fps": reference["fps"],
        "splits": {"train": f"0:{episode_count}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": features,
    }


def convert(source: Path, output: Path, modality: Path) -> None:
    """원본을 건드리지 않고 임시 폴더에서 변환한 뒤 원자적으로 배치한다."""
    episode_dirs = sorted(path for path in source.iterdir() if path.is_dir())
    if not episode_dirs:
        raise FileNotFoundError(f"변환할 에피소드가 없습니다: {source}")
    if output.exists():
        raise FileExistsError(f"출력 경로가 이미 있습니다: {output}")
    if not modality.is_file():
        raise FileNotFoundError(f"modality 설정이 없습니다: {modality}")

    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    action_values: list[np.ndarray] = []
    state_values: list[np.ndarray] = []
    episode_records: list[dict] = []
    source_records: list[dict] = []
    task_indices: dict[str, int] = {}
    global_index = 0
    reference_info: dict | None = None

    try:
        (staging / "meta").mkdir()
        for episode_index, episode_dir in enumerate(episode_dirs):
            source_info = load_json(episode_dir / "meta" / "info.json")
            dashboard_label = load_json(episode_dir / "dashboard-label.json")
            reference_info = reference_info or source_info
            task = str(dashboard_label.get("task", "")).strip()
            if not task:
                raise ValueError(f"episode task가 없습니다: {episode_dir.name}")
            task_index = task_indices.setdefault(task, len(task_indices))
            source_data = episode_dir / "data" / "chunk-000" / "file-000.parquet"
            source_table = pq.read_table(source_data)
            expected_frames = int(source_info["total_frames"])
            if len(source_table) != expected_frames:
                raise ValueError(f"프레임 수 불일치: {episode_dir.name}")

            table, actions, states = convert_table(
                source_table, episode_index, global_index, task_index
            )
            chunk = episode_index // 1000
            data_dir = staging / "data" / f"chunk-{chunk:03d}"
            data_dir.mkdir(parents=True, exist_ok=True)
            pq.write_table(
                table,
                data_dir / f"episode_{episode_index:06d}.parquet",
                compression="zstd",
            )

            for camera_key, source_camera_key in CAMERA_MAPPING.items():
                source_video = (
                    episode_dir
                    / "videos"
                    / source_camera_key
                    / "chunk-000"
                    / "file-000.mp4"
                )
                if not source_video.is_file():
                    raise FileNotFoundError(f"영상이 없습니다: {source_video}")
                video_dir = staging / "videos" / f"chunk-{chunk:03d}" / camera_key
                video_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_video, video_dir / f"episode_{episode_index:06d}.mp4")

            frame_count = len(table)
            episode_records.append(
                {"episode_index": episode_index, "tasks": [task], "length": frame_count}
            )
            source_records.append({
                "episode_index": episode_index,
                "source_directory": episode_dir.name,
                "task": task,
                "target_object": dashboard_label.get("target_object"),
                "target_position": dashboard_label.get("target_position"),
            })
            action_values.append(actions)
            state_values.append(states)
            global_index += frame_count
            print(f"[{episode_index + 1:02d}/{len(episode_dirs):02d}] {episode_dir.name}: {frame_count} frames")

        if reference_info is None:
            raise RuntimeError("기준 메타데이터를 읽지 못했습니다.")
        tasks = sorted(task_indices.items(), key=lambda item: item[1])
        info = build_info(reference_info, len(episode_records), global_index, len(tasks))
        stats = {
            "action": numeric_stats(np.concatenate(action_values, axis=0)),
            "observation.state": numeric_stats(np.concatenate(state_values, axis=0)),
        }
        write_json(staging / "meta" / "info.json", info)
        write_json(staging / "meta" / "stats.json", stats)
        shutil.copy2(modality, staging / "meta" / "modality.json")
        with (staging / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as file:
            for record in episode_records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        with (staging / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as file:
            for task, task_index in tasks:
                file.write(json.dumps({"task_index": task_index, "task": task}, ensure_ascii=False) + "\n")
        with (staging / "meta" / "source_episodes.jsonl").open("w", encoding="utf-8") as file:
            for record in source_records:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        staging.replace(output)
        print(f"변환 완료: {output}")
        print(f"에피소드={len(episode_records)}, 프레임={global_index}, 작업={len(tasks)}")
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    """명령행 인자로 데이터셋 변환을 실행한다."""
    args = parse_args()
    convert(args.source.resolve(), args.output.resolve(), args.modality.resolve())


if __name__ == "__main__":
    main()

# 구조 이유: 변환과 학습을 분리해 원본 데이터 보호와 반복 가능한 학습을 보장한다.
