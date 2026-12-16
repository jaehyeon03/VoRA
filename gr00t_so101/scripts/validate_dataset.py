#!/usr/bin/env python3
"""변환된 GR00T N1.5 데이터셋의 파일과 실제 로더 출력을 검증한다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from torchcodec.decoders import VideoDecoder

from gr00t.data.dataset import LeRobotSingleDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import load_data_config


DEFAULT_DATASET = Path(
    "/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_preopen50"
)
CAMERA_KEYS = ("observation.images.front", "observation.images.wrist")
EXPECTED_EPISODES = 50
EXPECTED_FRAMES = 13_308
EXPECTED_TASK = "Pick up the toy and place it in the bowl."


def parse_args() -> argparse.Namespace:
    """검증할 데이터셋 경로를 받는다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    return parser.parse_args()


def load_json(path: Path) -> dict:
    """JSON 파일을 읽는다."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: Path) -> list[dict]:
    """JSONL 파일을 행 단위로 읽는다."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def validate_files(dataset_path: Path) -> tuple[int, int]:
    """모든 Parquet과 영상의 프레임 수를 비교한다."""
    info = load_json(dataset_path / "meta" / "info.json")
    episodes = load_jsonl(dataset_path / "meta" / "episodes.jsonl")
    if len(episodes) != info["total_episodes"]:
        raise ValueError("info.json과 episodes.jsonl의 에피소드 수가 다릅니다.")
    if info["total_episodes"] != EXPECTED_EPISODES:
        raise ValueError(f"성공 에피소드 수가 {EXPECTED_EPISODES}개가 아닙니다.")
    if info["total_frames"] != EXPECTED_FRAMES:
        raise ValueError(f"전체 프레임 수가 {EXPECTED_FRAMES}개가 아닙니다.")
    if info.get("splits") != {"train": f"0:{EXPECTED_EPISODES}"}:
        raise ValueError("train split 메타데이터가 실제 에피소드 수와 다릅니다.")
    tasks = load_jsonl(dataset_path / "meta" / "tasks.jsonl")
    if tasks != [{"task_index": 0, "task": EXPECTED_TASK}]:
        raise ValueError("기준 영어 task가 정확히 하나가 아닙니다.")

    total_frames = 0
    for record in episodes:
        episode_index = int(record["episode_index"])
        chunk = episode_index // int(info["chunks_size"])
        parquet_path = dataset_path / info["data_path"].format(
            episode_chunk=chunk, episode_index=episode_index
        )
        table = pq.read_table(parquet_path)
        expected = int(record["length"])
        if len(table) != expected:
            raise ValueError(f"Parquet 프레임 불일치: episode={episode_index}")
        if set(np.asarray(table.column("episode_index"))) != {episode_index}:
            raise ValueError(f"episode_index 불일치: episode={episode_index}")
        for column in ("action", "observation.state", "timestamp"):
            values = np.asarray(table.column(column).to_pylist(), dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"NaN/Inf 발견: episode={episode_index}, column={column}")
        for camera_key in CAMERA_KEYS:
            video_path = dataset_path / info["video_path"].format(
                episode_chunk=chunk,
                episode_index=episode_index,
                video_key=camera_key,
            )
            decoder = VideoDecoder(str(video_path))
            if len(decoder) != expected:
                raise ValueError(
                    f"영상 프레임 불일치: episode={episode_index}, camera={camera_key}"
                )
        total_frames += expected
        print(f"[{episode_index + 1:02d}/{len(episodes):02d}] episode_{episode_index:06d}: OK")

    if total_frames != info["total_frames"]:
        raise ValueError("전체 프레임 합계가 info.json과 다릅니다.")
    return len(episodes), total_frames


def validate_gr00t_loader(dataset_path: Path) -> None:
    """N1.5의 실제 dual-camera 변환까지 실행한다."""
    data_config = load_data_config("so100_dualcam")
    dataset = LeRobotSingleDataset(
        dataset_path=dataset_path,
        modality_configs=data_config.modality_config(),
        transforms=data_config.transform(),
        embodiment_tag=EmbodimentTag.NEW_EMBODIMENT,
        video_backend="torchcodec",
    )
    for index in (0, len(dataset) // 2, len(dataset) - 1):
        sample = dataset[index]
        print(f"GR00T sample index={index}: keys={sorted(sample)}")


def main() -> None:
    """파일 검증 후 실제 GR00T 로더를 검증한다."""
    dataset_path = parse_args().dataset.resolve()
    episode_count, frame_count = validate_files(dataset_path)
    validate_gr00t_loader(dataset_path)
    print(f"검증 완료: episodes={episode_count}, frames={frame_count}")


if __name__ == "__main__":
    main()

# 구조 이유: 정적 파일 검사와 실제 GR00T 로더 검사를 한 번에 수행해 손상 데이터를 차단한다.
