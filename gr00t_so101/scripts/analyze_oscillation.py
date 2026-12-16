#!/usr/bin/env python3
"""Analyze per-joint GR00T inference CSV logs for oscillation and chunk discontinuities."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

JOINTS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path)
    parser.add_argument(
        "--delta-threshold",
        type=float,
        default=0.05,
        help="sign flip 계산에서 무시할 작은 command delta (기본 0.05)",
    )
    parser.add_argument("--output-prefix", type=Path)
    return parser.parse_args()


def as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes"}


def load_rows(path: Path):
    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"빈 CSV입니다: {path}")
    required = {
        "send_timestamp_monotonic",
        "chunk_id",
        "step_id",
        "is_chunk_boundary",
        "joint_name",
        "predicted_denormalized_action",
        "final_robot_command",
        "measured_state_after",
        "command_minus_measured_after",
        "hard_limit_clipped",
        "relative_safety_clipped",
    }
    missing = required - set(rows[0])
    if missing:
        raise ValueError(f"필수 column이 없습니다: {sorted(missing)}")
    return rows


def sign_flip_rate(values: np.ndarray, threshold: float):
    delta = np.diff(values)
    if len(delta) < 2:
        return 0.0, 0
    valid = (np.abs(delta[:-1]) > threshold) & (np.abs(delta[1:]) > threshold)
    flips = (delta[:-1] * delta[1:] < 0) & valid
    return float(flips.sum() / max(1, valid.sum())), int(flips.sum())


def zero_crossing_rate(values: np.ndarray, threshold: float):
    if len(values) < 2:
        return 0.0, 0
    valid = (np.abs(values[:-1]) > threshold) & (np.abs(values[1:]) > threshold)
    crossings = (values[:-1] * values[1:] < 0) & valid
    return float(crossings.sum() / max(1, valid.sum())), int(crossings.sum())


def main() -> None:
    args = parse_args()
    rows = load_rows(args.csv_path)
    prefix = args.output_prefix or args.csv_path.with_suffix("")
    prefix.parent.mkdir(parents=True, exist_ok=True)

    by_joint = {joint: [] for joint in JOINTS}
    for row in rows:
        joint = row["joint_name"]
        if joint in by_joint:
            by_joint[joint].append(row)
    missing_joints = [joint for joint, values in by_joint.items() if not values]
    if missing_joints:
        raise ValueError(f"joint row가 없습니다: {missing_joints}")

    summary = {
        "source": str(args.csv_path.resolve()),
        "delta_threshold": args.delta_threshold,
        "joints": {},
    }
    flip_masks = []
    time_axis = None
    for joint in JOINTS:
        values = sorted(
            by_joint[joint],
            key=lambda row: float(row["send_timestamp_monotonic"]),
        )
        timestamp = np.asarray(
            [float(row["send_timestamp_monotonic"]) for row in values], dtype=np.float64
        )
        timestamp -= timestamp[0]
        command = np.asarray([float(row["final_robot_command"]) for row in values])
        measured = np.asarray([float(row["measured_state_after"]) for row in values])
        predicted = np.asarray(
            [float(row["predicted_denormalized_action"]) for row in values]
        )
        error = command - measured
        chunk_boundary = np.asarray([as_bool(row["is_chunk_boundary"]) for row in values])
        hard_clip = np.asarray([as_bool(row["hard_limit_clipped"]) for row in values])
        relative_clip = np.asarray(
            [as_bool(row["relative_safety_clipped"]) for row in values]
        )
        delta = np.diff(command)
        boundary_indices = np.flatnonzero(chunk_boundary)[1:]
        boundary_delta = np.abs(command[boundary_indices] - command[boundary_indices - 1])
        internal_mask = np.ones(len(delta), dtype=bool)
        internal_mask[np.maximum(0, boundary_indices - 1)] = False
        internal_delta = np.abs(delta[internal_mask])

        flip_rate, flip_count = sign_flip_rate(command, args.delta_threshold)
        crossing_rate, crossing_count = zero_crossing_rate(
            error, args.delta_threshold
        )
        active = np.abs(delta) > args.delta_threshold
        flip_mask = np.zeros(max(0, len(delta) - 1), dtype=bool)
        if len(delta) >= 2:
            flip_mask = (
                (delta[:-1] * delta[1:] < 0)
                & active[:-1]
                & active[1:]
            )
        flip_masks.append(flip_mask)
        time_axis = timestamp
        summary["joints"][joint] = {
            "commands": len(command),
            "command_sign_flip_rate": flip_rate,
            "command_sign_flip_count": flip_count,
            "tracking_error_zero_crossing_rate": crossing_rate,
            "tracking_error_zero_crossing_count": crossing_count,
            "tracking_error_rmse": float(np.sqrt(np.mean(error**2))),
            "tracking_error_mean_abs": float(np.mean(np.abs(error))),
            "tracking_error_max_abs": float(np.max(np.abs(error))),
            "mean_internal_command_delta": (
                None if internal_delta.size == 0 else float(internal_delta.mean())
            ),
            "mean_chunk_boundary_delta": (
                None if boundary_delta.size == 0 else float(boundary_delta.mean())
            ),
            "p95_chunk_boundary_delta": (
                None
                if boundary_delta.size == 0
                else float(np.quantile(boundary_delta, 0.95))
            ),
            "hard_limit_clip_rate": float(hard_clip.mean()),
            "relative_safety_clip_rate": float(relative_clip.mean()),
        }

    common = min(len(mask) for mask in flip_masks)
    stacked_flips = np.stack([mask[:common] for mask in flip_masks], axis=1)
    simultaneous = (stacked_flips.sum(axis=1) >= 3) if common else np.zeros(0, dtype=bool)
    summary["simultaneous_reversal"] = {
        "definition": "3개 이상 joint의 command delta 방향이 같은 step에서 반전",
        "count": int(simultaneous.sum()),
        "rate": float(simultaneous.mean()) if simultaneous.size else 0.0,
    }

    if time_axis is not None and len(time_axis) > 1:
        dt = np.diff(time_axis)
        summary["control_timing"] = {
            "average_hz": float(1.0 / dt.mean()),
            "min_hz": float(1.0 / dt.max()),
            "max_interval_s": float(dt.max()),
        }

    json_path = Path(str(prefix) + "_oscillation.json")
    json_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(6, 1, figsize=(15, 18), sharex=True)
    for axis, joint in zip(axes, JOINTS, strict=True):
        values = sorted(
            by_joint[joint],
            key=lambda row: float(row["send_timestamp_monotonic"]),
        )
        timestamp = np.asarray(
            [float(row["send_timestamp_monotonic"]) for row in values]
        )
        timestamp -= timestamp[0]
        predicted = np.asarray(
            [float(row["predicted_denormalized_action"]) for row in values]
        )
        command = np.asarray([float(row["final_robot_command"]) for row in values])
        measured = np.asarray([float(row["measured_state_after"]) for row in values])
        boundaries = np.asarray([as_bool(row["is_chunk_boundary"]) for row in values])
        axis.plot(timestamp, predicted, alpha=0.45, linewidth=0.8, label="prediction")
        axis.plot(timestamp, command, linewidth=1.0, label="command")
        axis.plot(timestamp, measured, linewidth=1.0, label="measured")
        for boundary_time in timestamp[boundaries]:
            axis.axvline(boundary_time, color="black", alpha=0.08, linewidth=0.6)
        axis.set_ylabel(joint.removesuffix(".pos"))
        axis.grid(alpha=0.2)
    axes[0].legend(ncol=3, loc="upper right")
    axes[-1].set_xlabel("elapsed time (s); vertical lines are chunk boundaries")
    figure.suptitle("GR00T SO-101 inference: prediction / command / measured")
    figure.tight_layout()
    plot_path = Path(str(prefix) + "_oscillation.png")
    figure.savefig(plot_path, dpi=150)
    plt.close(figure)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("summary:", json_path)
    print("plot:", plot_path)


if __name__ == "__main__":
    main()
