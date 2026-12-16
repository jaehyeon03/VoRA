import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inference_session import InferenceSession, WRIST_CAMERA


class CameraPreviewTests(unittest.TestCase):
    def test_missing_wrist_retries_and_recovers_when_camera_returns(self):
        session = InferenceSession()
        wrist_attempts = 0

        class Capture:
            def __init__(self, index, _backend):
                nonlocal wrist_attempts
                self.opened = True
                if index == WRIST_CAMERA:
                    wrist_attempts += 1
                    self.opened = wrist_attempts > 1

            def isOpened(self):
                return self.opened

            def set(self, *_args):
                return True

            def read(self):
                return True, np.zeros((4, 4, 3), dtype=np.uint8)

            def release(self):
                pass

        with patch("inference_session.cv2.VideoCapture", side_effect=Capture), patch(
            "inference_session.PREVIEW_RETRY_SECONDS", 0.01
        ):
            try:
                session.start_preview()
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    preview = session.snapshot()["preview"]
                    if preview["status"] == "running" and preview["front_ready"] and preview["wrist_ready"]:
                        break
                    time.sleep(0.01)
                else:
                    self.fail(f"camera preview did not recover: {preview}")
                self.assertGreaterEqual(wrist_attempts, 2)
                self.assertIsNone(preview["error"])
            finally:
                session.stop_preview()
        self.assertFalse(session.snapshot()["preview"]["front_ready"])

    def test_stale_frames_are_not_reported_as_ready(self):
        session = InferenceSession()
        with session.lock:
            session.frames["front"] = np.zeros((4, 4, 3), dtype=np.uint8)
            session.frames["wrist"] = np.zeros((4, 4, 3), dtype=np.uint8)
            session.frame_times["front"] = time.monotonic() - 3
            session.frame_times["wrist"] = time.monotonic() - 3
        preview = session.snapshot()["preview"]
        self.assertFalse(preview["front_ready"])
        self.assertFalse(preview["wrist_ready"])
        self.assertIsNone(session.front_snapshot_jpeg())

    def test_missing_camera_blocks_inference_before_model_start(self):
        session = InferenceSession()
        with patch("inference_session.WRIST_CAMERA", "/no-such-jjr-wrist-camera"):
            with self.assertRaisesRegex(RuntimeError, "손목 카메라"):
                session.start_inference(target_object="brown_fish")
        self.assertEqual(session.inference_status, "idle")
        self.assertIsNone(session.inference_thread)


if __name__ == "__main__":
    unittest.main()
