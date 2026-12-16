"""Bound learned absolute goals without resetting every goal to state +/- 5deg."""

from __future__ import annotations

import numpy as np


class JointCommandLimiter:
    def __init__(self, joint_order, profile, action_min, action_max, calibration):
        settings = profile["tracking"]
        self.lead = self._vector(settings["max_relative_target"])
        self.step = self._vector(settings["max_command_step"])
        # Larger empirical percentiles are not permission for unbounded goals.
        if np.any(self.lead <= 0) or np.any(self.lead > [30, 30, 30, 20, 20, 15]):
            raise ValueError("학습 기반 목표 선행 제한이 허용 범위를 벗어났습니다.")
        if np.any(self.step <= 0) or np.any(self.step > [5, 5, 5, 5, 5, 15]):
            raise ValueError("명령 변화량 제한이 허용 범위를 벗어났습니다.")
        lower, upper = [], []
        for key in joint_order:
            name = key.removesuffix(".pos")
            motor = calibration[name]
            width = motor["range_max"] - motor["range_min"]
            if width <= 0:
                raise ValueError(f"잘못된 관절 캘리브레이션: {name}")
            # STS3215 degrees use the range midpoint and 4095 encoder ticks.
            extent = width * 180.0 / 4095.0
            lower.append(0.0 if name == "gripper" else -extent)
            upper.append(100.0 if name == "gripper" else extent)
        self.hardware_minimum = np.asarray(lower)
        self.hardware_maximum = np.asarray(upper)
        self.minimum = np.maximum(self._vector(action_min), self.hardware_minimum)
        self.maximum = np.minimum(self._vector(action_max), self.hardware_maximum)
        if np.any(self.minimum >= self.maximum):
            raise ValueError("학습 범위와 캘리브레이션 범위가 겹치지 않습니다.")
        self.previous = None

    @staticmethod
    def _vector(values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("관절값은 유한한 6개 값이어야 합니다.")
        return values.copy()

    def limit(self, desired, measured):
        desired, measured = self._vector(desired), self._vector(measured)
        if np.any(measured < self.hardware_minimum - 1) or np.any(measured > self.hardware_maximum + 1):
            raise ValueError("실측 관절이 캘리브레이션 범위를 벗어났습니다. 연결·캘리브레이션을 확인하세요.")
        desired = np.clip(desired, self.minimum, self.maximum)
        anchor = measured if self.previous is None else self.previous
        command = anchor + np.clip(desired - anchor, -self.step, self.step)
        # Measured lead has priority if an external disturbance moved the arm.
        command = np.clip(command, measured - self.lead, measured + self.lead)
        # Permit gradual recovery if the initial measured pose is outside the
        # learned bounds; never jump directly to a distant bound in one step.
        return np.clip(command, self.hardware_minimum, self.hardware_maximum)

    def acknowledge(self, sent):
        # The driver reads the encoders again and may further limit the goal.
        self.previous = self._vector(sent)
