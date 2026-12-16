#!/usr/bin/env python3
"""Generate a checkpoint-bound SO-101 runtime safety profile from a LeRobot v2 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


EXPECTED_JOINT_ORDER = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
EXPECTED_TASKS = (
    "Pick up the green grape and place it in the bowl.",
    "Pick up the red and green watermelon and place it in the bowl.",
    "Pick up the brown fish and place it in the bowl.",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_tasks(path: Path) -> list[str]:
    tasks = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                tasks.append(str(record["task"]))
    return tasks


def generate_runtime_profile(dataset: Path, checkpoint: Path, output: Path) -> dict:
    dataset = dataset.resolve()
    checkpoint = checkpoint.resolve()
    output = output.resolve()
    info_path = dataset / "meta" / "info.json"
    tasks_path = dataset / "meta" / "tasks.jsonl"
    metadata_path = checkpoint / "experiment_cfg" / "metadata.json"
    calibration_path = Path(
        "/path/to/VORA/calibration/follower/my_follower.json"
    )
    for required in (info_path, tasks_path, metadata_path, calibration_path):
        if not required.is_file():
            raise FileNotFoundError(f"필수 파일이 없습니다: {required}")

    info = load_json(info_path)
    state_names = tuple(info["features"]["observation.state"]["names"])
    action_names = tuple(info["features"]["action"]["names"])
    if state_names != EXPECTED_JOINT_ORDER or action_names != EXPECTED_JOINT_ORDER:
        raise RuntimeError(
            f"joint 순서 불일치: state={state_names}, action={action_names}"
        )
    tasks = load_tasks(tasks_path)
    if tuple(tasks) != EXPECTED_TASKS:
        raise RuntimeError(f"학습 task 목록이 예상과 다릅니다: {tasks}")

    total_episodes = int(info["total_episodes"])
    chunk_size = int(info["chunks_size"])
    start_states = []
    durations = []
    frame_count = 0
    action_leads = []
    for episode_index in range(total_episodes):
        episode_chunk = episode_index // chunk_size
        relative = info["data_path"].format(
            episode_chunk=episode_chunk, episode_index=episode_index
        )
        parquet_path = dataset / relative
        if not parquet_path.is_file():
            raise FileNotFoundError(f"episode parquet이 없습니다: {parquet_path}")
        table = pq.read_table(
            parquet_path,
            columns=["observation.state", "action", "timestamp", "episode_index"],
        )
        if table.num_rows < 2:
            raise RuntimeError(f"episode {episode_index}의 frame이 2개 미만입니다.")
        episode_values = np.asarray(table["episode_index"].to_numpy())
        if not np.all(episode_values == episode_index):
            raise RuntimeError(f"episode_index 불일치: {parquet_path}")
        start_state = np.asarray(table["observation.state"][0].as_py(), dtype=np.float64)
        if start_state.shape != (6,) or not np.isfinite(start_state).all():
            raise RuntimeError(f"잘못된 시작 state: {parquet_path}")
        timestamps = np.asarray(table["timestamp"].to_numpy(), dtype=np.float64)
        if not np.isfinite(timestamps).all() or np.any(np.diff(timestamps) <= 0):
            raise RuntimeError(f"timestamp 불량: {parquet_path}")
        start_states.append(start_state)
        measured = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
        actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
        if actions.shape != measured.shape or not np.isfinite(actions).all() or not np.isfinite(measured).all():
            raise RuntimeError(f"잘못된 state/action: {parquet_path}")
        action_leads.append(np.abs(actions - measured))
        durations.append(float(timestamps[-1] - timestamps[0]))
        frame_count += table.num_rows

    if frame_count != int(info["total_frames"]):
        raise RuntimeError(
            f"frame 수 불일치: parquet={frame_count}, info={info['total_frames']}"
        )

    metadata = load_json(metadata_path)["new_embodiment"]["statistics"]
    for modality in ("state", "action"):
        size = len(metadata[modality]["single_arm"]["min"]) + len(
            metadata[modality]["gripper"]["min"]
        )
        if size != 6:
            raise RuntimeError(f"checkpoint {modality} 통계 차원이 6이 아닙니다: {size}")

    states = np.asarray(start_states, dtype=np.float64)
    duration_values = np.asarray(durations, dtype=np.float64)
    action_lead_p95 = np.percentile(np.concatenate(action_leads), 95, axis=0)
    profile = {
        "version": 3,
        "generated_from": {
            "dataset": str(dataset),
            "episodes": total_episodes,
            "frames": frame_count,
            "tasks": tasks,
            "dataset_info_sha256": sha256(info_path),
            "checkpoint": str(checkpoint),
            "checkpoint_metadata_sha256": sha256(metadata_path),
            "calibration": str(calibration_path),
            "calibration_sha256": sha256(calibration_path),
        },
        "joint_order": list(EXPECTED_JOINT_ORDER),
        "start_state": {
            "min": states.min(axis=0).tolist(),
            "max": states.max(axis=0).tolist(),
            "mean": states.mean(axis=0).tolist(),
            "std": states.std(axis=0).tolist(),
        },
        "episode_duration_seconds": {
            "min": float(duration_values.min()),
            "median": float(np.median(duration_values)),
            "max": float(duration_values.max()),
        },
        "tracking": {
            "action_state_abs_p95": action_lead_p95.tolist(),
            # Learned goal lead is distinct from a per-command slew limit.
            # Keep the existing gripper limit; only the body lead is calibrated.
            "max_relative_target": [
                *np.maximum(5.0, np.ceil(action_lead_p95[:5])).tolist(),
                15.0,
            ],
            "max_command_step": [5.0, 5.0, 5.0, 5.0, 5.0, 15.0],
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    return profile


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    profile = generate_runtime_profile(args.dataset, args.checkpoint, args.output)
    print(json.dumps(profile, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
