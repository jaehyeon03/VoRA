import sys
import json
import tempfile
from concurrent.futures import Future
import unittest
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_session import InferenceSession, MOTOR_KEYS


class SynchronousPolicyTests(unittest.TestCase):
    def test_one_query_per_chunk_no_prefetch_and_no_previous_prediction_mixing(self):
        self.run_loop(False, False)

    def test_restored_prefetch_ensemble_and_tracking_run_together(self):
        self.run_loop(True, True)

    def run_loop(self, prefetch_enabled, ensemble_enabled):
        session = InferenceSession()
        session.duration = 1.
        session.action_horizon = 8
        robot, client = Mock(), Mock()
        now = [0.]
        commands = []
        state = np.zeros(6)
        profile = {'tracking': {'max_relative_target': [15,18,20,10,10,15],
                                'max_command_step': [5,5,5,5,5,15]}}
        stats = {key: np.full(6, value) for key, value in (
            ('state_min', -1000), ('state_max', 1000), ('action_min', -1000), ('action_max', 1000))}
        stats.update(metadata_path='test', metadata_sha256='test')
        client.get_action.side_effect = lambda _: client.get_action.call_count

        def send(action):
            commands.append([action[k] for k in MOTOR_KEYS])
            state[:] = commands[-1]
            return action

        robot.send_action.side_effect = send
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            (root/'my_follower.json').write_text(json.dumps({
                key.removesuffix('.pos'): {'range_min': 0, 'range_max': 4095} for key in MOTOR_KEYS}))
            (root/'profile.json').write_text('{}')
            for key, value in [('RESULTS_ROOT', root), ('CALIBRATION_DIR', root),
                               ('RUNTIME_PROFILE_PATH', root/'profile.json'),
                               ('POLICY_PREFETCH_ENABLED', prefetch_enabled), ('TEMPORAL_ENSEMBLE_ENABLED', ensemble_enabled)]:
                stack.enter_context(patch('inference_session.'+key, value))
            for name in ('monotonic', 'perf_counter'):
                stack.enter_context(patch('inference_session.time.'+name, side_effect=lambda: now[0]))
            stack.enter_context(patch('inference_session.time.sleep', side_effect=lambda dt: now.__setitem__(0,now[0]+dt)))
            stack.enter_context(patch('inference_session.PolicyClient', return_value=client))
            prefetch = stack.enter_context(patch('inference_session.PolicyPrefetcher'))
            def submit(observation):
                future = Future()
                future.set_result((client.get_action(observation), .01))
                return future
            prefetch.return_value.submit.side_effect = submit
            prefetch.return_value.wait.side_effect = lambda future, _: future.result()
            stack.enter_context(patch('inference_session.make_robot_from_config', return_value=robot))
            for method, value in [('_load_checkpoint_statistics', stats), ('_load_runtime_profile', profile),
                                  ('_start_state_outliers', []), ('_policy_observation', {})]:
                stack.enter_context(patch.object(session, method, return_value=value))
            stack.enter_context(patch.object(session, '_update_observation', side_effect=lambda _: (state.copy(), None, None)))
            stack.enter_context(patch.object(session, '_action_chunk',
                side_effect=lambda index, *_: (np.full((16,6), index*10., dtype=np.float32), None)))
            stack.enter_context(patch.object(session, '_return_to_pose'))
            stack.enter_context(patch.object(session, 'stop_preview'))
            stack.enter_context(patch.object(session, 'start_preview'))
            session._inference_loop()
            records = [json.loads(line) for p in root.glob('*_actions.jsonl') for line in p.read_text().splitlines()]
        self.assertEqual(session.inference_status, 'done', session.inference_error)
        self.assertGreater(session.chunk_count, 2)
        self.assertEqual(client.get_action.call_count, session.chunk_count + int(prefetch_enabled))
        self.assertEqual(len(commands), session.chunk_count*8)
        actions = [r for r in records if r['record_type']=='action_step']
        for index, action in enumerate(actions):
            current = (index//8+1)*10.
            self.assertEqual(action['model_raw_joint1'], current)
            self.assertEqual(action['raw_gripper'], current)
            if not ensemble_enabled or index//8 == 0:
                self.assertEqual(action['raw_joint1'], current)
        delta = np.diff(np.vstack([np.zeros(6), commands]), axis=0)
        self.assertTrue((np.abs(delta) <= [5,5,5,5,5,15]).all())
        if prefetch_enabled:
            prefetch.assert_called_once()
            prefetch.return_value.close.assert_called_once()
        else:
            prefetch.assert_not_called()
        chunks = [r for r in records if r['record_type']=='chunk_summary']
        if ensemble_enabled:
            self.assertGreater(chunks[1]['temporal_ensemble_overlap'], 0)
            self.assertEqual(actions[8]['raw_joint1'], 15.)
        else:
            self.assertTrue(all(r['temporal_ensemble_overlap']==0 for r in chunks))
        summary = next(r for r in records if r['record_type']=='session_summary')
        self.assertEqual(summary['policy_prefetch_enabled'], prefetch_enabled)
        self.assertEqual(summary['temporal_ensemble_enabled'], ensemble_enabled)
        self.assertEqual(len(summary['tracking_command_error_p95']), 6)
