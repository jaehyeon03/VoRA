#!/usr/bin/env python3
"""Safely inspect or replay absolute SO-101 actions from one LeRobot episode."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

DATASET = Path("/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_clean")
PROJECT_ROOT = Path("/path/to/VORA")
CALIBRATION_DIR = PROJECT_ROOT / "calibration/follower"
ROBOT_PORT = "/dev/serial/by-id/YOUR_ROBOT_DEVICE"
OUTPUT_DIR = PROJECT_ROOT / "gr00t_so101/eval"
MOTOR_KEYS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=60)
    parser.add_argument("--playback-hz", type=float, default=5.0)
    parser.add_argument("--max-arm-step", type=float, default=1.0)
    parser.add_argument("--max-gripper-step", type=float, default=2.0)
    parser.add_argument("--start-tolerance-arm", type=float, default=3.0)
    parser.add_argument("--start-tolerance-gripper", type=float, default=5.0)
    parser.add_argument("--robot-port", default=ROBOT_PORT)
    parser.add_argument("--calibration-dir", type=Path, default=CALIBRATION_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--full-dataset-range",
        action="store_true",
        help="q01~q99 대신 dataset min~max 범위를 허용합니다.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="실제 모터를 연결합니다. 생략하면 dry-run입니다.",
    )
    parser.add_argument(
        "--confirm",
        default="",
        help="실행 시 정확히 MOVE_SO101을 입력해야 합니다.",
    )
    return parser.parse_args()


def load_episode(dataset: Path, episode: int):
    info = json.loads((dataset / "meta/info.json").read_text(encoding="utf-8"))
    names = info["features"]["action"]["names"]
    if names != list(MOTOR_KEYS):
        raise ValueError(f"action joint order mismatch: {names}")
    chunk = episode // int(info["chunks_size"])
    relative = info["data_path"].format(
        episode_chunk=chunk, episode_index=episode
    )
    path = dataset / relative
    table = pq.read_table(
        path,
        columns=["frame_index", "timestamp", "observation.state", "action"],
    )
    return info, path, table


def dataset_limits(dataset: Path, full_range: bool):
    stats = json.loads((dataset / "meta/stats.json").read_text(encoding="utf-8"))["action"]
    low_key, high_key = ("min", "max") if full_range else ("q01", "q99")
    return np.asarray(stats[low_key], dtype=np.float64), np.asarray(
        stats[high_key], dtype=np.float64
    )


def calibration_identity(calibration_dir: Path):
    path = calibration_dir / "my_follower.json"
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def print_preview(frame_indices, timestamps, actions):
    print("representation: ABSOLUTE joint target (dataset values are already denormalized)")
    print("units: arm joints=degree, gripper=range_0_100")
    print("index order:", ", ".join(MOTOR_KEYS))
    print("selected frames:", len(actions))
    for frame, timestamp, action in zip(
        frame_indices[:10], timestamps[:10], actions[:10], strict=True
    ):
        print(
            f"frame={int(frame):4d} dataset_t={timestamp:8.4f} action="
            f"{np.round(action, 3).tolist()}"
        )


def main() -> None:
    args = parse_args()
    if args.episode < 0 or args.start_frame < 0 or args.max_frames < 1:
        raise ValueError("episode/start-frame/max-frames 값이 올바르지 않습니다.")
    if not 0 < args.playback_hz <= 30:
        raise ValueError("--playback-hz는 0보다 크고 30 이하여야 합니다.")
    if args.max_arm_step <= 0 or args.max_gripper_step <= 0:
        raise ValueError("step limit은 0보다 커야 합니다.")

    info, parquet_path, table = load_episode(args.dataset.resolve(), args.episode)
    frames = np.asarray(table["frame_index"], dtype=np.int64)
    timestamps = np.asarray(table["timestamp"], dtype=np.float64)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    selection = (frames >= args.start_frame) & (
        frames < args.start_frame + args.max_frames
    )
    frames, timestamps, states, actions = (
        value[selection] for value in (frames, timestamps, states, actions)
    )
    if len(actions) == 0:
        raise ValueError("선택한 frame이 없습니다.")

    low, high = dataset_limits(args.dataset, args.full_dataset_range)
    clipped_actions = np.clip(actions, low, high)
    calibration_path, calibration_sha = calibration_identity(args.calibration_dir)
    print("dataset:", args.dataset.resolve())
    print("parquet:", parquet_path)
    print("dataset fps:", info["fps"], "playback Hz:", args.playback_hz)
    print("calibration:", calibration_path)
    print("calibration sha256:", calibration_sha)
    print("safety range low:", np.round(low, 3).tolist())
    print("safety range high:", np.round(high, 3).tolist())
    print_preview(frames, timestamps, clipped_actions)

    if not args.execute:
        print("\nDRY-RUN 완료: 모터에 연결하거나 명령을 보내지 않았습니다.")
        print("실행하려면 물체를 치우고 시작 자세를 수동으로 맞춘 뒤")
        print("--execute --confirm MOVE_SO101 을 함께 지정하세요.")
        return
    if args.confirm != "MOVE_SO101":
        raise RuntimeError("실행 거부: --confirm MOVE_SO101이 필요합니다.")

    from lerobot.robots import make_robot_from_config
    from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig

    step_limits = {
        key.removesuffix(".pos"): (
            args.max_gripper_step if index == 5 else args.max_arm_step
        )
        for index, key in enumerate(MOTOR_KEYS)
    }
    robot = make_robot_from_config(
        SO101FollowerConfig(
            port=args.robot_port,
            id="my_follower",
            calibration_dir=args.calibration_dir,
            cameras={},
            max_relative_target=step_limits,
        )
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / (
        f"replay_episode{args.episode:06d}_{datetime.now():%Y%m%d-%H%M%S}.csv"
    )
    fields = [
        "wall_time",
        "elapsed_s",
        "dataset_frame",
        "dataset_timestamp",
        "joint_index",
        "joint_name",
        "recorded_action",
        "range_clipped_action",
        "measured_before",
        "final_robot_command",
        "measured_after",
        "command_minus_measured_after",
    ]

    connected = False
    try:
        robot.connect()
        connected = True
        observation = robot.get_observation()
        measured = np.asarray([observation[key] for key in MOTOR_KEYS], dtype=np.float64)
        tolerance = np.asarray(
            [args.start_tolerance_arm] * 5 + [args.start_tolerance_gripper],
            dtype=np.float64,
        )
        start_error = np.abs(clipped_actions[0] - measured)
        if np.any(start_error > tolerance):
            bad = {
                MOTOR_KEYS[index]: {
                    "measured": float(measured[index]),
                    "first_action": float(clipped_actions[0, index]),
                    "error": float(start_error[index]),
                    "tolerance": float(tolerance[index]),
                }
                for index in np.flatnonzero(start_error > tolerance)
            }
            raise RuntimeError(
                "시작 자세가 첫 recorded action과 너무 다릅니다. "
                "자동 이동하지 않았습니다: " + json.dumps(bad, ensure_ascii=False)
            )

        interval = 1.0 / args.playback_hz
        started = time.monotonic()
        target_time = started
        with output_path.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for frame, dataset_t, recorded, command in zip(
                frames, timestamps, actions, clipped_actions, strict=True
            ):
                observation = robot.get_observation()
                measured_before = np.asarray(
                    [observation[key] for key in MOTOR_KEYS], dtype=np.float64
                )
                sent = robot.send_action(
                    {key: float(value) for key, value in zip(MOTOR_KEYS, command, strict=True)}
                )
                sent_values = np.asarray(
                    [sent[key] for key in MOTOR_KEYS], dtype=np.float64
                )
                observation = robot.get_observation()
                measured_after = np.asarray(
                    [observation[key] for key in MOTOR_KEYS], dtype=np.float64
                )
                now = datetime.now().astimezone().isoformat(timespec="microseconds")
                elapsed = time.monotonic() - started
                for index, key in enumerate(MOTOR_KEYS):
                    writer.writerow(
                        {
                            "wall_time": now,
                            "elapsed_s": elapsed,
                            "dataset_frame": int(frame),
                            "dataset_timestamp": float(dataset_t),
                            "joint_index": index,
                            "joint_name": key,
                            "recorded_action": recorded[index],
                            "range_clipped_action": command[index],
                            "measured_before": measured_before[index],
                            "final_robot_command": sent_values[index],
                            "measured_after": measured_after[index],
                            "command_minus_measured_after": sent_values[index]
                            - measured_after[index],
                        }
                    )
                file.flush()
                target_time += interval
                remaining = target_time - time.monotonic()
                if remaining > 0:
                    time.sleep(remaining)
        print("replay 완료:", output_path)
    finally:
        if connected and robot.is_connected:
            robot.disconnect()
            print("robot disconnected; torque disabled")


if __name__ == "__main__":
    main()
