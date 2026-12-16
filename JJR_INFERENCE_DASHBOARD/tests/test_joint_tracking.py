import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from joint_tracking import JointCommandLimiter


JOINTS = ('shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos',
          'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos')


def limiter():
    calibration = {key[:-4]: {'range_min': 0, 'range_max': 4095} for key in JOINTS}
    calibration['elbow_flex'] = {'range_min': 54, 'range_max': 2047}
    return JointCommandLimiter(JOINTS, {'tracking': {
        'max_relative_target': [15,18,20,10,10,15],
        'max_command_step': [5,5,5,5,5,15]}},
        [-100,-100,-100,-100,-100,0], [100,100,100,100,100,100], calibration)


class JointTrackingTests(unittest.TestCase):
    def test_loaded_shoulder_tracks_return_without_large_command_steps(self):
        def run(use_new):
            control = limiter()
            measured = np.array([0.,16.,0.,0.,0.,60.])
            desired = measured.copy(); desired[1] = -23.4
            previous = measured.copy()
            for _ in range(60):
                command = (control.limit(desired, measured) if use_new else
                           measured + np.clip(desired-measured, -5, 5))
                if use_new:
                    self.assertLessEqual(abs(command[1]-previous[1]), 5.00001)
                    self.assertLessEqual(abs(command[1]-measured[1]), 18.00001)
                # Simple load/deadband model, not a physical-robot validation.
                error = command-measured
                measured += .12*np.sign(error)*np.maximum(np.abs(error)-4, 0)
                control.acknowledge(command)
                previous = command
            return abs(desired[1]-measured[1])
        self.assertLess(run(True), run(False)/3)

    def test_stationary_arm_cannot_accumulate_unbounded_lead(self):
        control = limiter(); measured = np.zeros(6)
        for _ in range(100):
            command = control.limit(np.full(6, 100.), measured)
            self.assertTrue((np.abs(command-measured) <= control.lead).all())
            control.acknowledge(command)
        self.assertEqual(command[1], 18)

    def test_calibrated_elbow_range_overrides_checkpoint_goal(self):
        control = limiter(); measured = np.array([0.,0.,82.,0.,0.,0.])
        for _ in range(12):
            desired = measured.copy(); desired[2] = 99.
            command = control.limit(desired, measured)
            self.assertLessEqual(command[2], 1993*180/4095)
            measured = command; control.acknowledge(command)
        self.assertAlmostEqual(command[2], 1993*180/4095)

    def test_driver_clipping_is_used_as_next_command_anchor(self):
        control = limiter(); measured = np.zeros(6)
        control.limit(np.full(6, 100.), measured)
        control.acknowledge(np.ones(6))
        command = control.limit(np.full(6, 100.), measured)
        self.assertEqual(command[1], 6)

    def test_reversal_respects_command_slew(self):
        control = limiter(); measured = np.array([0.,16.,0.,0.,0.,60.])
        previous = measured.copy()
        for goal in [-23.4]*10 + [30.]*10:
            desired = measured.copy(); desired[1] = goal
            command = control.limit(desired, measured)
            self.assertLessEqual(abs(command[1]-previous[1]), 5.00001)
            control.acknowledge(command); previous = command
            measured += (command-measured)*.2

    def test_bad_model_output_is_rejected(self):
        for value in (float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                limiter().limit(np.full(6, value), np.zeros(6))

    def test_out_of_calibration_measurement_is_rejected(self):
        measured = np.zeros(6); measured[2] = 99
        with self.assertRaisesRegex(ValueError, '캘리브레이션'):
            limiter().limit(np.zeros(6), measured)
