import sys
import unittest
from pathlib import Path
from unittest.mock import Mock,patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from inference_session import InferenceSession,MOTOR_KEYS


class ReturnControlTests(unittest.TestCase):
    def test_return_keeps_25_second_limit(self):
        for method in ('_return_to_pose','_return_to_pose_without_cameras'):
            with self.subTest(method=method):
                session=InferenceSession();robot=Mock();state=np.zeros(6);now=[0.]
                def send(action):
                    state[:]+=np.clip(np.array([action[k] for k in MOTOR_KEYS])-state,-.1,.1)
                    return action
                robot.send_action.side_effect=send
                robot.get_observation.side_effect=lambda:dict(zip(MOTOR_KEYS,state))
                with patch('inference_session.time.sleep',side_effect=lambda dt:now.__setitem__(0,now[0]+dt)), \
                     patch('inference_session.time.monotonic',side_effect=lambda:now[0]), \
                     patch.object(session,'_update_observation',side_effect=lambda obs:(state.copy(),None,None)):
                    with self.assertRaisesRegex(RuntimeError,'25초 안에'):
                        getattr(session,method)(robot,np.full(6,60.))
                self.assertGreaterEqual(now[0],25.)
                self.assertLess(now[0],25.1)

    def test_emergency_stop_interrupts_before_timeout(self):
        for method in ('_return_to_pose','_return_to_pose_without_cameras'):
            with self.subTest(method=method):
                session=InferenceSession();robot=Mock();state=np.zeros(6);now=[0.]
                robot.get_observation.return_value=dict(zip(MOTOR_KEYS,state))
                def sleep(dt):
                    now[0]+=dt
                    if now[0]>=10:session.inference_stop.set()
                with patch('inference_session.time.sleep',side_effect=sleep), \
                     patch('inference_session.time.monotonic',side_effect=lambda:now[0]), \
                     patch.object(session,'_update_observation',return_value=(state,None,None)):
                    with self.assertRaises(InterruptedError):
                        getattr(session,method)(robot,np.full(6,60.))
                self.assertLess(now[0],25.)
