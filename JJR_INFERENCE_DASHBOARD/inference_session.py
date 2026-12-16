from __future__ import annotations

import csv
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig


PROJECT_ROOT = Path("/path/to/VORA")
WORKSPACE_ROOT = PROJECT_ROOT / "gr00t_so101"
GR00T_ROOT = WORKSPACE_ROOT / "src" / "Isaac-GR00T"
RUN_NAME = "named_objects_432_b8_ga4_30k"
CHECKPOINT_STEP = 30000
CHECKPOINT_PATH = WORKSPACE_ROOT / "runs" / RUN_NAME / f"checkpoint-{CHECKPOINT_STEP}"
DATASET_PATH = Path("/path/to/datasets/so101_named_objects_to_bowl_gr00t_n15_v2_432")
RUNTIME_PROFILE_PATH = Path(__file__).with_name("config") / "runtime_profile.json"
RESULTS_ROOT = WORKSPACE_ROOT / "eval"
CONTROL_HZ = 30.0
CONTROL_DT = 1.0 / CONTROL_HZ
POLICY_PREFETCH_ENABLED = os.environ.get("JJR_POLICY_PREFETCH", "1") == "1"
TEMPORAL_ENSEMBLE_ENABLED = os.environ.get("JJR_TEMPORAL_ENSEMBLE", "1") == "1"
GR00T_PYTHON = Path("/path/to/miniconda3/envs/gr00t-so101-n15/bin/python")
ROBOT_PORT = "/dev/serial/by-id/YOUR_ROBOT_DEVICE"
CALIBRATION_DIR = PROJECT_ROOT / "calibration/follower"
FRONT_CAMERA = "/dev/v4l/by-id/usb-046d_HD_Webcam_C525_58B48460-video-index0"
WRIST_CAMERA = "/dev/v4l/by-id/usb-Hewlett_Packard_HP_Webcam_HD_4310-video-index0"
PREVIEW_RETRY_SECONDS = 2.0
MOTOR_KEYS = (
    "shoulder_pan.pos",
    "shoulder_lift.pos",
    "elbow_flex.pos",
    "wrist_flex.pos",
    "wrist_roll.pos",
    "gripper.pos",
)
TARGET_OBJECTS = {
    "green_grape": {
        "label": "Green grape",
        "instruction": "Pick up the green grape and place it in the bowl.",
    },
    "red_green_watermelon": {
        "label": "Red and green watermelon",
        "instruction": "Pick up the red and green watermelon and place it in the bowl.",
    },
    "brown_fish": {
        "label": "Brown fish",
        "instruction": "Pick up the brown fish and place it in the bowl.",
    },
}
DEFAULT_TARGET_OBJECT = "green_grape"
MAX_RELATIVE_TARGET = {
    # Manual home return keeps its existing driver envelope. Learned policy
    # execution uses the dataset-bound per-joint limits from runtime_profile.
    "shoulder_pan": 5.0,
    "shoulder_lift": 5.0,
    "elbow_flex": 5.0,
    "wrist_flex": 5.0,
    "wrist_roll": 5.0,
    "gripper": 15.0,
}

DEBUG_CSV_FIELDS = (
    "timestamp",
    "send_timestamp_monotonic",
    "chunk_id",
    "step_id",
    "joint_index",
    "joint_name",
    "unit",
    "control_hz_target",
    "inference_latency_s",
    "command_dt_s",
    "is_chunk_boundary",
    "model_input_raw_state",
    "model_input_normalized_state",
    "measured_state_before",
    "model_predicted_denormalized_action",
    "predicted_normalized_action",
    "predicted_denormalized_action",
    "safety_clipped_action",
    "tracking_limited_action",
    "final_robot_command",
    "measured_state_after",
    "command_minus_measured_after",
    "target_minus_measured_before",
    "hard_limit_clipped",
    "relative_safety_clipped",
    "tracking_limited",
)
ACTION_LOG_AXES = ("joint1", "joint2", "joint3", "joint4", "joint5", "gripper")

sys.path.insert(0, str(WORKSPACE_ROOT))
from runtime.policy_client import PolicyClient  # noqa: E402
from generate_runtime_profile import generate_runtime_profile  # noqa: E402
from policy_prefetch import PolicyPrefetcher, align_prediction, prefetch_offset  # noqa: E402
from joint_tracking import JointCommandLimiter  # noqa: E402


def checkpoint_is_ready():
    weights_ready = (
        (CHECKPOINT_PATH / "model.safetensors.index.json").is_file()
        or (CHECKPOINT_PATH / "model.safetensors").is_file()
    )
    metadata_ready = (CHECKPOINT_PATH / "experiment_cfg" / "metadata.json").is_file()
    completion_path = CHECKPOINT_PATH.parent / "completion.json"
    if not weights_ready or not metadata_ready or not completion_path.is_file():
        return False
    try:
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        completion.get("checkpoint") == str(CHECKPOINT_PATH)
        and completion.get("checkpoints") == [CHECKPOINT_PATH.name]
    )


class InferenceSession:
    def __init__(self):
        self.lock = threading.RLock()
        self.logs = deque(maxlen=160)
        self.frames = {"front": None, "wrist": None}
        self.frame_times = {"front": None, "wrist": None}
        self.model_process = None
        self.model_status = "stopped"
        self.model_error = None
        self.model_started_at = None
        self.preview_thread = None
        self.preview_stop = threading.Event()
        self.preview_status = "stopped"
        self.camera_error = None
        self.recording_thread = None
        self.recording_stop = threading.Event()
        self.recording_status = "idle"
        self.recording_error = None
        self.recording_started_at = None
        self.recording_video = None
        self.recording_frame_count = 0
        self.inference_thread = None
        self.inference_stop = threading.Event()
        self.return_after_stop = False
        self.inference_status = "idle"
        self.inference_error = None
        self.inference_started_at = None
        self.last_elapsed = 0.0
        self.duration = 20.0
        self.action_horizon = 8
        self.target_object = DEFAULT_TARGET_OBJECT
        self.task = TARGET_OBJECTS[self.target_object]["instruction"]
        self.chunk_count = 0
        self.command_count = 0
        self.current_state = None
        self.predicted_action = None
        self.home_pose = None
        self.latest_video = None
        self.latest_action_log = None
        self.latest_result = None
        self.last_inference_seconds = None
        self.start_state_warning = None
        self.temporal_ensemble_overlap = 0
        self.latest_debug_csv = None
        self.tracking_feedback = None
        self._add_log("dashboard", "추론 대시보드 세션 준비 완료")

    def _add_log(self, source: str, message: str):
        line = {
            "time": datetime.now().strftime("%H:%M:%S"),
            "source": source,
            "message": str(message).strip(),
        }
        with self.lock:
            self.logs.append(line)

    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            elapsed = self.last_elapsed
            if self.inference_started_at is not None:
                elapsed = max(0.0, time.monotonic() - self.inference_started_at)
            remaining = max(0.0, self.duration - elapsed)
            return {
                "checkpoint": str(CHECKPOINT_PATH),
                "checkpoint_name": CHECKPOINT_PATH.name,
                "checkpoint_ready": checkpoint_is_ready(),
                "run_name": RUN_NAME,
                "targets": [
                    {"id": target_id, **target}
                    for target_id, target in TARGET_OBJECTS.items()
                ],
                "model": {
                    "status": self.model_status,
                    "error": self.model_error,
                    "pid": self.model_process.pid
                    if self.model_process and self.model_process.poll() is None
                    else None,
                },
                "preview": {
                    "status": self.preview_status,
                    "error": self.camera_error,
                    "front_ready": self.frames["front"] is not None and self.frame_times["front"] is not None and now - self.frame_times["front"] < 2,
                    "wrist_ready": self.frames["wrist"] is not None and self.frame_times["wrist"] is not None and now - self.frame_times["wrist"] < 2,
                },
                "recording": {
                    "status": self.recording_status,
                    "error": self.recording_error,
                    "video": self.recording_video,
                    "frames": self.recording_frame_count,
                    "elapsed": 0.0
                    if self.recording_started_at is None
                    else max(0.0, time.monotonic() - self.recording_started_at),
                },
                "inference": {
                    "status": self.inference_status,
                    "error": self.inference_error,
                    "target_object": self.target_object,
                    "task": self.task,
                    "duration": self.duration,
                    "elapsed": elapsed,
                    "remaining": remaining,
                    "action_horizon": self.action_horizon,
                    "control_hz_target": CONTROL_HZ,
                    "policy_prefetch_enabled": POLICY_PREFETCH_ENABLED,
                    "temporal_ensemble_enabled": TEMPORAL_ENSEMBLE_ENABLED,
                    "tracking_feedback": self.tracking_feedback,
                    "chunks": self.chunk_count,
                    "commands": self.command_count,
                    "last_inference_seconds": self.last_inference_seconds,
                    "start_state_warning": self.start_state_warning,
                    "temporal_ensemble_overlap": self.temporal_ensemble_overlap,
                    "current_state": None
                    if self.current_state is None
                    else self.current_state.tolist(),
                    "predicted_action": None
                    if self.predicted_action is None
                    else self.predicted_action.tolist(),
                    "home_pose": None if self.home_pose is None else self.home_pose.tolist(),
                    "latest_video": self.latest_video,
                    "latest_action_log": self.latest_action_log,
                    "latest_debug_csv": self.latest_debug_csv,
                    "latest_result": self.latest_result,
                },
                "logs": list(self.logs),
            }

    def start_model(self):
        with self.lock:
            if self.model_process and self.model_process.poll() is None:
                return
            if not GR00T_PYTHON.is_file():
                raise FileNotFoundError(f"GR00T Python이 없습니다: {GR00T_PYTHON}")
            if not checkpoint_is_ready():
                raise FileNotFoundError(
                    f"{CHECKPOINT_PATH.name}의 학습·최종 검증이 아직 완료되지 않았습니다: "
                    f"{CHECKPOINT_PATH}"
                )
            self.model_status = "loading"
            self.model_error = None
            self.model_started_at = time.monotonic()

        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = env.get("CUDA_VISIBLE_DEVICES", "0")
        env["PYTHONPATH"] = (
            str(GR00T_ROOT)
            + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        )
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["TOKENIZERS_PARALLELISM"] = "false"
        env["NO_ALBUMENTATIONS_UPDATE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        command = [
            str(GR00T_PYTHON),
            str(GR00T_ROOT / "scripts/inference_service.py"),
            "--server",
            "--model-path",
            str(CHECKPOINT_PATH),
            "--embodiment-tag",
            "new_embodiment",
            "--data-config",
            "so100_dualcam",
            "--denoising-steps",
            "4",
            "--port",
            "5555",
        ]
        process = subprocess.Popen(
            command,
            cwd=GR00T_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        with self.lock:
            self.model_process = process
        self._add_log("model", f"{CHECKPOINT_PATH.name} 로딩 시작")
        threading.Thread(target=self._watch_model, args=(process,), daemon=True).start()

    def _watch_model(self, process):
        assert process.stdout is not None
        for raw_line in process.stdout:
            line = raw_line.strip()
            if not line:
                continue
            self._add_log("model", line)
            if "Server is ready and listening" in line:
                with self.lock:
                    if self.model_process is process:
                        self.model_status = "ready"
                        self.model_error = None
        return_code = process.wait()
        with self.lock:
            if self.model_process is process:
                if self.model_status == "stopping":
                    self.model_status = "stopped"
                elif return_code != 0:
                    self.model_status = "error"
                    self.model_error = f"모델 서버가 종료되었습니다 (code={return_code})"
                else:
                    self.model_status = "stopped"
                self.model_process = None
        self._add_log("model", f"모델 서버 종료 (code={return_code})")

    def stop_model(self):
        with self.lock:
            if self.inference_thread and self.inference_thread.is_alive():
                raise RuntimeError("추론을 먼저 중지하세요.")
            process = self.model_process
            if process is None or process.poll() is not None:
                self.model_status = "stopped"
                return
            self.model_status = "stopping"
        os.killpg(process.pid, signal.SIGINT)
        try:
            process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=3)

    def start_preview(self):
        with self.lock:
            if self.inference_thread and self.inference_thread.is_alive():
                return
            if self.preview_thread and self.preview_thread.is_alive():
                return
            self.preview_stop.clear()
            self.preview_status = "starting"
            self.camera_error = None
            self.preview_thread = threading.Thread(target=self._preview_loop, daemon=True)
            self.preview_thread.start()

    def _preview_loop(self):
        last_error = None
        while not self.preview_stop.is_set():
            captures = {}
            try:
                with self.lock:
                    for key in self.frames:
                        self.frames[key] = None
                        self.frame_times[key] = None
                for key, index in (("front", FRONT_CAMERA), ("wrist", WRIST_CAMERA)):
                    capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
                    captures[key] = capture
                    if not capture.isOpened():
                        raise RuntimeError(f"{key} 카메라({index})를 열 수 없습니다.")
                    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    capture.set(cv2.CAP_PROP_FPS, 30)
                with self.lock:
                    self.preview_status = "running"
                    self.camera_error = None
                last_error = None
                self._add_log("camera", "front·wrist 미리보기 시작")
                opened_at = time.monotonic()
                while not self.preview_stop.is_set():
                    for key, capture in captures.items():
                        success, frame = capture.read()
                        if success:
                            with self.lock:
                                self.frames[key] = frame
                                self.frame_times[key] = time.monotonic()
                    with self.lock:
                        now = time.monotonic()
                        stalled = [key for key in captures if now - (self.frame_times[key] or opened_at) > 2]
                    if stalled:
                        raise RuntimeError(f"{', '.join(stalled)} 카메라 영상이 끊겼습니다.")
                    time.sleep(0.001)
            except Exception as error:
                if not self.preview_stop.is_set():
                    with self.lock:
                        self.preview_status = "error"
                        self.camera_error = str(error)
                        for key in self.frames:
                            self.frames[key] = None
                            self.frame_times[key] = None
                    if str(error) != last_error:
                        self._add_log("camera", f"미리보기 오류: {error}; 재연결 대기 중")
                    last_error = str(error)
                    self.preview_stop.wait(PREVIEW_RETRY_SECONDS)
            finally:
                for capture in captures.values():
                    capture.release()
        with self.lock:
            self.preview_status = "stopped"
            for key in self.frames:
                self.frames[key] = None
                self.frame_times[key] = None

    def stop_preview(self):
        with self.lock:
            thread = self.preview_thread
            self.preview_stop.set()
        if thread and thread is not threading.current_thread():
            thread.join(timeout=4)
        with self.lock:
            self.preview_thread = None

    def jpeg(self, key: str):
        if key not in self.frames:
            return None
        with self.lock:
            fresh = self.frame_times[key] is not None and time.monotonic() - self.frame_times[key] < 2
            frame = self.frames[key].copy() if fresh and self.frames[key] is not None else None
        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(
                frame,
                "CAMERA WAITING",
                (165, 245),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (110, 130, 145),
                2,
            )
        success, encoded = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82]
        )
        return encoded.tobytes() if success else None

    def front_snapshot_jpeg(self):
        """Return only a recent real front-camera frame, never the stream placeholder."""
        with self.lock:
            captured_at = self.frame_times["front"]
            if (captured_at is None or time.monotonic() - captured_at > 2
                    or self.frames["front"] is None):
                return None
            frame = self.frames["front"].copy()
        success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return encoded.tobytes() if success else None

    def start_recording(self):
        with self.lock:
            if self.recording_thread and self.recording_thread.is_alive():
                raise RuntimeError("이미 영상을 녹화 중입니다.")
            camera_producer_active = (
                self.preview_thread is not None and self.preview_thread.is_alive()
            ) or (
                self.inference_thread is not None and self.inference_thread.is_alive()
            )
            if (
                not camera_producer_active
                or self.frames["front"] is None
                or self.frames["wrist"] is None
            ):
                raise RuntimeError("두 카메라가 실시간 동작 중일 때 녹화를 시작하세요.")
            self.recording_stop.clear()
            self.recording_status = "recording"
            self.recording_error = None
            self.recording_started_at = time.monotonic()
            self.recording_frame_count = 0
            self.latest_video = None
            target_object = self.target_object
            video_name = (
                f"manual_{target_object}_{datetime.now():%Y%m%d-%H%M%S-%f}.mp4"
            )
            self.recording_video = video_name
            self.recording_thread = threading.Thread(
                target=self._recording_loop,
                args=(video_name,),
                daemon=True,
            )
            self.recording_thread.start()
        self._add_log("recording", f"수동 영상 녹화 시작: {video_name}")

    def _recording_loop(self, video_name):
        RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
        video_path = RESULTS_ROOT / video_name
        writer = None
        completed = False
        try:
            next_frame_at = time.perf_counter()
            while not self.recording_stop.is_set():
                with self.lock:
                    front = (
                        None
                        if self.frames["front"] is None
                        else self.frames["front"].copy()
                    )
                    wrist = (
                        None
                        if self.frames["wrist"] is None
                        else self.frames["wrist"].copy()
                    )
                    inference_status = self.inference_status
                    target_label = TARGET_OBJECTS[self.target_object]["label"]
                if front is None or wrist is None:
                    self.recording_stop.wait(0.05)
                    continue
                frame = self._video_frame(
                    front,
                    wrist,
                    f"REC | {target_label} | {inference_status.upper()}",
                )
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(video_path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        20,
                        (frame.shape[1], frame.shape[0]),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"영상 저장 파일을 열 수 없습니다: {video_path}")
                writer.write(frame)
                with self.lock:
                    self.recording_frame_count += 1
                next_frame_at += 1.0 / 20.0
                wait_seconds = next_frame_at - time.perf_counter()
                if wait_seconds <= 0:
                    next_frame_at = time.perf_counter()
                else:
                    self.recording_stop.wait(wait_seconds)
            completed = True
        except Exception as error:
            with self.lock:
                self.recording_status = "error"
                self.recording_error = str(error)
            self._add_log("error", f"수동 영상 녹화 오류: {error}")
        finally:
            if writer is not None:
                writer.release()
            with self.lock:
                frame_count = self.recording_frame_count
                if completed and frame_count > 0 and video_path.is_file():
                    self.latest_video = video_name
                if self.recording_status != "error":
                    self.recording_status = "idle"
                self.recording_thread = None
                self.recording_started_at = None
                self.recording_video = None
            if completed and frame_count > 0:
                self._add_log(
                    "recording",
                    f"수동 영상 녹화 완료: {video_name} ({frame_count} frames)",
                )
            elif video_path.is_file():
                video_path.unlink()

    def stop_recording(self):
        with self.lock:
            thread = self.recording_thread
            if thread is None or not thread.is_alive():
                return
            self.recording_status = "stopping"
            self.recording_stop.set()
        if thread is not threading.current_thread():
            thread.join(timeout=4)
        if thread.is_alive():
            raise RuntimeError("영상 녹화 종료가 지연되고 있습니다.")

    @staticmethod
    def resolve_target(target_object):
        target_id = str(target_object or "").strip()
        if target_id not in TARGET_OBJECTS:
            choices = ", ".join(TARGET_OBJECTS)
            raise ValueError(f"대상 물체는 다음 중 하나여야 합니다: {choices}")
        return target_id, TARGET_OBJECTS[target_id]["instruction"]

    def start_inference(self, duration=20.0, action_horizon=8, target_object=None):
        duration = float(duration)
        action_horizon = int(action_horizon)
        target_id, task = self.resolve_target(target_object)
        if not 3 <= duration <= 180:
            raise ValueError("실행 시간은 3~180초여야 합니다.")
        if not 1 <= action_horizon <= 16:
            raise ValueError("action horizon은 1~16이어야 합니다.")
        missing = [label for label, path in (
            ("전면 카메라", FRONT_CAMERA),
            ("손목 카메라", WRIST_CAMERA),
            ("로봇팔 시리얼", ROBOT_PORT),
        ) if not Path(path).exists()]
        if missing:
            raise RuntimeError(f"USB 장치가 연결되지 않았습니다: {', '.join(missing)}")
        with self.lock:
            if self.inference_thread and self.inference_thread.is_alive():
                raise RuntimeError("이미 추론 중입니다.")
            if self.model_status == "stopping":
                raise RuntimeError("모델 서버가 종료 중입니다. 잠시 후 다시 눌러주세요.")
            self.duration = duration
            self.action_horizon = action_horizon
            self.target_object = target_id
            self.task = task
            self.inference_status = "preparing"
            self.inference_error = None
            self.tracking_feedback = None
            self.inference_started_at = None
            self.last_elapsed = 0.0
            self.chunk_count = 0
            self.command_count = 0
            self.current_state = None
            self.predicted_action = None
            self.latest_action_log = None
            self.latest_result = None
            self.start_state_warning = None
            self.temporal_ensemble_overlap = 0
            self.latest_debug_csv = None
            self.home_pose = None
            self.inference_stop.clear()
            self.return_after_stop = False
            self.inference_thread = threading.Thread(
                target=self._automatic_inference_worker, daemon=True
            )
            self.inference_thread.start()
        self._add_log(
            "control",
            f"원클릭 추론 요청 · {TARGET_OBJECTS[target_id]['label']} · "
            f"{CHECKPOINT_PATH.name} 자동 준비 시작",
        )

    def _automatic_inference_worker(self):
        try:
            with self.lock:
                model_status = self.model_status
            if model_status != "ready":
                self.start_model()

            deadline = time.monotonic() + 120.0
            while True:
                if self.inference_stop.wait(0.2):
                    with self.lock:
                        self.inference_status = "stopped"
                        self.inference_thread = None
                    self._add_log("control", "모델 준비 중 추론 요청 취소")
                    return
                with self.lock:
                    model_status = self.model_status
                    model_error = self.model_error
                if model_status == "ready":
                    break
                if model_status == "error":
                    raise RuntimeError(model_error or "모델 서버 준비 실패")
                if model_status == "stopped":
                    raise RuntimeError("모델 서버가 준비 중 종료되었습니다.")
                if time.monotonic() >= deadline:
                    raise TimeoutError("모델 서버 준비 시간이 120초를 넘었습니다.")

            if self.inference_stop.is_set():
                raise InterruptedError("시작 전 중지됨")
            with self.lock:
                self.inference_status = "starting"
            self._add_log("control", "모델 준비 완료 · 로봇 연결 단계로 이동")
            self._inference_loop()
        except InterruptedError as error:
            with self.lock:
                self.inference_status = "stopped"
                self.inference_thread = None
            self._add_log("control", str(error))
        except Exception as error:
            with self.lock:
                self.inference_status = "error"
                self.inference_error = str(error)
                self.inference_thread = None
            self._add_log("error", f"원클릭 준비 오류: {error}")

    def stop_inference(self, return_home: bool):
        with self.lock:
            if not self.inference_thread or not self.inference_thread.is_alive():
                return
            self.return_after_stop = bool(return_home)
            self.inference_status = "stopping"
            self.inference_stop.set()
        self._add_log("control", "중지 후 원위치 요청" if return_home else "비상 정지 요청")

    @staticmethod
    def _policy_observation(observation, task):
        state = np.array([observation[key] for key in MOTOR_KEYS], dtype=np.float64)
        return {
            "video.front": np.array(observation["front"], dtype=np.uint8, copy=True)[None, ...],
            "video.wrist": np.array(observation["wrist"], dtype=np.uint8, copy=True)[None, ...],
            "state.single_arm": state[:5].copy()[None, ...],
            "state.gripper": state[5:6].copy()[None, ...],
            "annotation.human.task_description": [task],
        }

    @staticmethod
    def _action_chunk(response, action_min, action_max):
        arm = np.asarray(response["action.single_arm"], dtype=np.float32)
        gripper = np.asarray(response["action.gripper"], dtype=np.float32)
        raw_chunk = np.concatenate((arm, gripper), axis=-1)
        if raw_chunk.ndim != 2 or raw_chunk.shape[1] != 6:
            raise RuntimeError(f"잘못된 action shape: {raw_chunk.shape}")
        if not np.isfinite(raw_chunk).all():
            raise RuntimeError("예측 action에 NaN 또는 Inf가 있습니다.")
        clipped_chunk = np.clip(raw_chunk, action_min, action_max)
        return raw_chunk, clipped_chunk

    @staticmethod
    def _temporal_ensemble(current_chunk, previous_tail):
        """Average predictions that refer to the same future control steps."""
        current = np.asarray(current_chunk, dtype=np.float32).copy()
        if not TEMPORAL_ENSEMBLE_ENABLED or previous_tail is None:
            return current, 0
        previous = np.asarray(previous_tail, dtype=np.float32)
        overlap = min(len(current), len(previous))
        if overlap:
            current[:overlap, :5] = (
                previous[:overlap, :5] + current[:overlap, :5]
            ) / 2.0
        return current, overlap

    @staticmethod
    def _load_runtime_profile(checkpoint_stats):
        profile = None
        if RUNTIME_PROFILE_PATH.is_file():
            with RUNTIME_PROFILE_PATH.open("r", encoding="utf-8") as file:
                profile = json.load(file)
        source = {} if profile is None else profile.get("generated_from", {})
        needs_regeneration = (
            profile is None
            or profile.get("version") != 3
            or source.get("dataset") != str(DATASET_PATH)
            or source.get("checkpoint") != str(CHECKPOINT_PATH)
            or source.get("checkpoint_metadata_sha256")
            != checkpoint_stats["metadata_sha256"]
        )
        if needs_regeneration:
            profile = generate_runtime_profile(
                DATASET_PATH, CHECKPOINT_PATH, RUNTIME_PROFILE_PATH
            )
            source = profile["generated_from"]
        calibration_path = CALIBRATION_DIR / "my_follower.json"
        calibration_sha256 = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
        if source["calibration_sha256"] != calibration_sha256:
            raise RuntimeError("런타임 프로필과 follower calibration 해시가 다릅니다.")
        if tuple(profile["joint_order"]) != MOTOR_KEYS:
            raise RuntimeError("런타임 프로필과 추론 joint 순서가 다릅니다.")
        return profile

    @staticmethod
    def _start_state_outliers(state, runtime_profile):
        state = np.asarray(state, dtype=np.float64)
        minimum = np.asarray(runtime_profile["start_state"]["min"], dtype=np.float64)
        maximum = np.asarray(runtime_profile["start_state"]["max"], dtype=np.float64)
        outside = (state < minimum) | (state > maximum)
        return [MOTOR_KEYS[index] for index in np.flatnonzero(outside)]

    @staticmethod
    def _action_dict(values):
        return {key: float(value) for key, value in zip(MOTOR_KEYS, values, strict=True)}

    @staticmethod
    def _load_checkpoint_statistics():
        """Load the exact statistics used by the GR00T policy server."""
        metadata_path = CHECKPOINT_PATH / "experiment_cfg" / "metadata.json"
        with metadata_path.open("r", encoding="utf-8") as file:
            metadata = json.load(file)["new_embodiment"]["statistics"]

        def joined(modality, field):
            values = [*metadata[modality]["single_arm"][field]]
            values += metadata[modality]["gripper"][field]
            return np.asarray(values, dtype=np.float64)

        return {
            "metadata_path": metadata_path,
            "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
            "state_min": joined("state", "min"),
            "state_max": joined("state", "max"),
            "action_min": joined("action", "min"),
            "action_max": joined("action", "max"),
        }

    @staticmethod
    def _minmax_normalize(values, minimum, maximum):
        """Mirror GR00T Normalizer.forward(mode='min_max') exactly."""
        values = np.asarray(values, dtype=np.float64)
        minimum = np.asarray(minimum, dtype=np.float64)
        maximum = np.asarray(maximum, dtype=np.float64)
        span = maximum - minimum
        normalized = np.zeros_like(values, dtype=np.float64)
        mask = span != 0
        normalized[..., mask] = (
            2.0 * (values[..., mask] - minimum[mask]) / span[mask] - 1.0
        )
        return normalized

    @staticmethod
    def _log_axis_values(prefix, values):
        return {
            f"{prefix}_{axis}": float(value)
            for axis, value in zip(ACTION_LOG_AXES, values, strict=True)
        }

    @staticmethod
    def _delta_stats(values):
        values = np.asarray(values, dtype=np.float64)
        if len(values) < 2:
            zeros = np.zeros(len(ACTION_LOG_AXES), dtype=np.float64)
            return zeros, zeros
        deltas = np.abs(np.diff(values, axis=0))
        return deltas.mean(axis=0), deltas.max(axis=0)

    @staticmethod
    def _named_axis_values(values):
        return {
            axis: float(value)
            for axis, value in zip(ACTION_LOG_AXES, values, strict=True)
        }

    def _update_observation(self, observation):
        state = np.array([observation[key] for key in MOTOR_KEYS], dtype=np.float64)
        front = cv2.cvtColor(np.asarray(observation["front"]), cv2.COLOR_RGB2BGR)
        wrist = cv2.cvtColor(np.asarray(observation["wrist"]), cv2.COLOR_RGB2BGR)
        with self.lock:
            self.current_state = state
            self.frames["front"] = front
            self.frames["wrist"] = wrist
            captured_at = time.monotonic()
            self.frame_times["front"] = captured_at
            self.frame_times["wrist"] = captured_at
        return state, front, wrist

    def _video_frame(self, front, wrist, text):
        if front.shape[:2] != wrist.shape[:2]:
            wrist = cv2.resize(wrist, (front.shape[1], front.shape[0]))
        frame = np.concatenate((front, wrist), axis=1)
        cv2.rectangle(frame, (0, 0), (frame.shape[1], 42), (7, 12, 18), -1)
        cv2.putText(
            frame,
            text,
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (89, 231, 255),
            2,
            cv2.LINE_AA,
        )
        return frame

    def _inference_loop(self):
        robot = None
        client = None
        policy_prefetcher = None
        action_log_file = None
        action_log_path = None
        debug_csv_file = None
        debug_csv_writer = None
        debug_csv_path = None
        checkpoint_stats = None
        runtime_profile = None
        normal_completion = False
        previous_send_timestamp = None
        previous_chunk_last_raw = None
        previous_chunk_last_clipped = None
        previous_chunk_last_sent = None
        previous_prediction_tail = None
        command_dts = []
        chunk_boundary_intervals = []
        prefetch_misses = 0
        tracking_errors = []
        tracking_command_errors = []
        tracking_limited_counts = np.zeros(6, dtype=np.int64)
        tracking_warning_at = 0.0
        with self.lock:
            target_object = self.target_object
            task_instruction = self.task
        run_stem = (
            f"dashboard_{target_object}_{datetime.now():%Y%m%d-%H%M%S-%f}"
        )

        def write_action_log(record):
            nonlocal action_log_file
            if action_log_file is None:
                return
            try:
                action_log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            except Exception as error:
                try:
                    action_log_file.close()
                finally:
                    action_log_file = None
                self._add_log("error", f"action 로그 쓰기 실패: {error}")


        try:
            self.stop_preview()
            time.sleep(0.35)
            # 비상 정지 요청이 모델 응답 대기 때문에 오래 지연되지 않게 제한한다.
            checkpoint_stats = self._load_checkpoint_statistics()
            runtime_profile = self._load_runtime_profile(checkpoint_stats)
            command_limiter = JointCommandLimiter(
                MOTOR_KEYS, runtime_profile,
                checkpoint_stats["action_min"], checkpoint_stats["action_max"],
                json.loads((CALIBRATION_DIR / "my_follower.json").read_text()),
            )
            tracking_limits = {
                key.removesuffix(".pos"): float(value)
                for key, value in zip(MOTOR_KEYS, command_limiter.lead, strict=True)
            }
            client = PolicyClient("127.0.0.1", 5555, timeout_ms=8_000)
            if not client.ping():
                raise RuntimeError("모델 서버 ping 실패")
            if POLICY_PREFETCH_ENABLED:
                policy_prefetcher = PolicyPrefetcher(
                    lambda: PolicyClient("127.0.0.1", 5555, timeout_ms=8_000)
                )
            cameras = {
                "front": OpenCVCameraConfig(
                    index_or_path=FRONT_CAMERA, width=640, height=480, fps=30
                ),
                "wrist": OpenCVCameraConfig(
                    index_or_path=WRIST_CAMERA, width=640, height=480, fps=30
                ),
            }
            robot = make_robot_from_config(
                SO101FollowerConfig(
                    port=ROBOT_PORT,
                    id="my_follower",
                    calibration_dir=CALIBRATION_DIR,
                    cameras=cameras,
                    max_relative_target=tracking_limits,
                )
            )
            robot.connect()
            RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
            action_log_path = RESULTS_ROOT / f"{run_stem}_actions.jsonl"
            debug_csv_path = RESULTS_ROOT / f"{run_stem}_debug.csv"
            try:
                action_log_file = action_log_path.open("x", encoding="utf-8")
                debug_csv_file = debug_csv_path.open("x", encoding="utf-8", newline="")
                debug_csv_writer = csv.DictWriter(debug_csv_file, fieldnames=DEBUG_CSV_FIELDS)
                debug_csv_writer.writeheader()
                with self.lock:
                    self.latest_action_log = action_log_path.name
                    self.latest_debug_csv = debug_csv_path.name
                write_action_log(
                    {
                        "record_type": "session_start",
                        "timestamp": datetime.now().astimezone().isoformat(timespec="microseconds"),
                        "control_hz": CONTROL_HZ,
                        "control_dt": CONTROL_DT,
                        "max_relative_target": tracking_limits,
                        "max_command_step": command_limiter.step.tolist(),
                        "calibrated_action_min": command_limiter.minimum.tolist(),
                        "calibrated_action_max": command_limiter.maximum.tolist(),
                        "policy_prefetch_enabled": POLICY_PREFETCH_ENABLED,
                        "action_horizon": self.action_horizon,
                        "checkpoint": str(CHECKPOINT_PATH),
                        "target_object": target_object,
                        "task": task_instruction,
                        "normalization_metadata": str(checkpoint_stats["metadata_path"]),
                        "normalization_metadata_sha256": checkpoint_stats["metadata_sha256"],
                        "inference_hard_action_min": checkpoint_stats["action_min"].tolist(),
                        "inference_hard_action_max": checkpoint_stats["action_max"].tolist(),
                        "action_bound_source": "checkpoint_metadata",
                        "runtime_profile": str(RUNTIME_PROFILE_PATH),
                        "runtime_profile_sha256": hashlib.sha256(
                            RUNTIME_PROFILE_PATH.read_bytes()
                        ).hexdigest(),
                        "temporal_ensemble": "uniform_overlap_average" if TEMPORAL_ENSEMBLE_ENABLED else "disabled",
                        "calibration_file": str(CALIBRATION_DIR / "my_follower.json"),
                        "calibration_sha256": hashlib.sha256(
                            (CALIBRATION_DIR / "my_follower.json").read_bytes()
                        ).hexdigest(),
                        "checkpoint_action_min": checkpoint_stats["action_min"].tolist(),
                        "checkpoint_action_max": checkpoint_stats["action_max"].tolist(),
                    }
                )
                action_log_file.flush()
            except OSError as error:
                if action_log_file is not None:
                    action_log_file.close()
                action_log_file = None
                if debug_csv_file is not None:
                    debug_csv_file.close()
                debug_csv_file = None
                debug_csv_writer = None
                self._add_log("error", f"action 로그 파일 생성 실패(추론은 계속): {error}")
            self._add_log("robot", "SO-101·카메라 연결 완료")
            self._add_log("control", f"학습 기반 목표 선행 제한: {tracking_limits} · 명령 변화량 최대 5도")

            if not self.inference_stop.is_set():
                observation = robot.get_observation()
                state, _, _ = self._update_observation(observation)
                outliers = self._start_state_outliers(state, runtime_profile)
                warning = (
                    None
                    if not outliers
                    else "학습 시작 범위 밖: " + ", ".join(outliers)
                )
                with self.lock:
                    self.home_pose = state.copy()
                    self.start_state_warning = warning
                self._add_log(
                    "safety",
                    warning or "시작 자세가 학습 시작 범위 안입니다.",
                )

            if self.inference_stop.is_set():
                if self.return_after_stop and self.home_pose is not None:
                    with self.lock:
                        self.inference_status = "returning"
                    self._add_log("robot", "시작 자세로 복귀")
                    self._return_to_pose(robot, self.home_pose)
                raise InterruptedError("시작 전 중지됨")

            with self.lock:
                self.inference_status = "running"
                self.inference_started_at = time.monotonic()
            self._add_log("control", "실제 모터 추론 시작")

            next_prediction = None
            next_prediction_offset = 0
            last_observation = observation
            while not self.inference_stop.is_set():
                with self.lock:
                    elapsed = time.monotonic() - self.inference_started_at
                    duration = self.duration
                    horizon = self.action_horizon
                    task = self.task
                if elapsed >= duration:
                    normal_completion = True
                    break
                observation = last_observation if last_observation is not None else robot.get_observation()
                last_observation = None
                model_input_state, _, _ = self._update_observation(observation)
                normalized_model_input_state = self._minmax_normalize(
                    model_input_state,
                    checkpoint_stats["state_min"],
                    checkpoint_stats["state_max"],
                )
                measured_before = model_input_state.copy()
                policy_wait_started = time.perf_counter()
                if next_prediction is None:
                    infer_started = time.perf_counter()
                    response = client.get_action(self._policy_observation(observation, task))
                    inference_seconds = time.perf_counter() - infer_started
                    prediction_offset = 0
                    prediction_ready_before_boundary = False
                else:
                    prediction_ready_before_boundary = next_prediction.done()
                    if not prediction_ready_before_boundary:
                        prefetch_misses += 1
                    response, inference_seconds = policy_prefetcher.wait(
                        next_prediction, self.inference_stop
                    )
                    prediction_offset = next_prediction_offset
                    next_prediction = None
                policy_wait_seconds = time.perf_counter() - policy_wait_started
                full_model_chunk, _ = self._action_chunk(
                    response,
                    checkpoint_stats["action_min"],
                    checkpoint_stats["action_max"],
                )
                try:
                    model_raw_chunk = align_prediction(
                        full_model_chunk, prediction_offset, horizon
                    )
                except ValueError as error:
                    raise RuntimeError(str(error)) from error
                raw_chunk, ensemble_overlap = self._temporal_ensemble(
                    model_raw_chunk, previous_prediction_tail
                )
                chunk = np.clip(
                    raw_chunk,
                    checkpoint_stats["action_min"],
                    checkpoint_stats["action_max"],
                )
                with self.lock:
                    self.chunk_count += 1
                    chunk_id = self.chunk_count
                    self.predicted_action = chunk[0].astype(np.float64)
                    self.last_inference_seconds = inference_seconds
                    self.temporal_ensemble_overlap = ensemble_overlap

                # The model predicts 16 steps. Request the next prediction while
                # this chunk runs, then skip actions for the elapsed lead steps.
                lead_steps = prefetch_offset(horizon, len(full_model_chunk))
                prefetch_after_step = horizon - lead_steps - 1

                executed_raw = []
                executed_clipped = []
                executed_sent = []
                chunk_boundary_interval = None
                target_time = time.perf_counter()
                for step_id, (model_raw_values, raw_values, values) in enumerate(
                    zip(
                        model_raw_chunk[:horizon],
                        raw_chunk[:horizon],
                        chunk[:horizon],
                        strict=True,
                    )
                ):
                    if self.inference_stop.is_set():
                        break
                    send_timestamp = time.perf_counter()
                    wall_timestamp = datetime.now().astimezone().isoformat(timespec="microseconds")
                    command_dt = (
                        None
                        if previous_send_timestamp is None
                        else send_timestamp - previous_send_timestamp
                    )
                    if command_dt is not None:
                        command_dts.append(command_dt)
                        if step_id == 0:
                            chunk_boundary_interval = command_dt
                            chunk_boundary_intervals.append(command_dt)
                    limited_values = command_limiter.limit(values, measured_before)
                    sent_action = robot.send_action(self._action_dict(limited_values))
                    sent_values = np.array(
                        [sent_action[key] for key in MOTOR_KEYS], dtype=np.float64
                    )
                    command_limiter.acknowledge(sent_values)
                    previous_send_timestamp = send_timestamp
                    executed_raw.append(np.asarray(raw_values, dtype=np.float64))
                    executed_clipped.append(np.asarray(values, dtype=np.float64))
                    executed_sent.append(sent_values)
                    observation = robot.get_observation()
                    measured_after, front, wrist = self._update_observation(observation)
                    goal_error = np.abs(values - measured_after)
                    command_error = np.abs(sent_values - measured_after)
                    tracking_errors.append(goal_error)
                    tracking_command_errors.append(command_error)
                    tracking_limited_counts += np.abs(values - sent_values) > 1e-4
                    with self.lock:
                        self.command_count += 1
                        elapsed = time.monotonic() - self.inference_started_at
                        self.tracking_feedback = {
                            "goal_error": goal_error.tolist(),
                            "command_error": command_error.tolist(),
                            "max_relative_target": tracking_limits,
                        }
                    lagging = command_error[:5] > command_limiter.lead[:5] * 0.8
                    if lagging.any() and elapsed - tracking_warning_at >= 2.0:
                        tracking_warning_at = elapsed
                        names = [MOTOR_KEYS[i] for i in np.flatnonzero(lagging)]
                        self._add_log("tracking", f"관절 추종 지연: {names} · 명령-실측 오차 {np.round(command_error[:5], 1).tolist()}")
                    action_record = {
                        "record_type": "action_step",
                        "chunk_id": chunk_id,
                        "step_id": step_id,
                        "timestamp": wall_timestamp,
                        "send_timestamp_monotonic": send_timestamp,
                        "inference_latency": inference_seconds,
                        "command_dt": command_dt,
                        "is_chunk_boundary": step_id == 0,
                    }
                    action_record.update(self._log_axis_values("raw", raw_values))
                    action_record.update(
                        self._log_axis_values("model_raw", model_raw_values)
                    )
                    action_record.update(self._log_axis_values("clipped", values))
                    action_record.update(self._log_axis_values("sent", sent_values))
                    action_record.update(self._log_axis_values("tracking_limited", limited_values))
                    write_action_log(action_record)

                    if debug_csv_writer is not None:
                        predicted_normalized = self._minmax_normalize(
                            raw_values,
                            checkpoint_stats["action_min"],
                            checkpoint_stats["action_max"],
                        )
                        for joint_index, joint_name in enumerate(MOTOR_KEYS):
                            debug_csv_writer.writerow(
                                {
                                    "timestamp": wall_timestamp,
                                    "send_timestamp_monotonic": send_timestamp,
                                    "chunk_id": chunk_id,
                                    "step_id": step_id,
                                    "joint_index": joint_index,
                                    "joint_name": joint_name,
                                    "unit": "range_0_100" if joint_index == 5 else "degree",
                                    "control_hz_target": CONTROL_HZ,
                                    "inference_latency_s": inference_seconds,
                                    "command_dt_s": "" if command_dt is None else command_dt,
                                    "is_chunk_boundary": step_id == 0,
                                    "model_input_raw_state": model_input_state[joint_index],
                                    "model_input_normalized_state": normalized_model_input_state[joint_index],
                                    "measured_state_before": measured_before[joint_index],
                                    "model_predicted_denormalized_action": model_raw_values[joint_index],
                                    "predicted_normalized_action": predicted_normalized[joint_index],
                                    "predicted_denormalized_action": raw_values[joint_index],
                                    "safety_clipped_action": values[joint_index],
                                    "tracking_limited_action": limited_values[joint_index],
                                    "final_robot_command": sent_values[joint_index],
                                    "measured_state_after": measured_after[joint_index],
                                    "command_minus_measured_after": sent_values[joint_index]
                                    - measured_after[joint_index],
                                    "target_minus_measured_before": raw_values[joint_index]
                                    - measured_before[joint_index],
                                    "hard_limit_clipped": abs(
                                        raw_values[joint_index] - values[joint_index]
                                    )
                                    > 1e-6,
                                    "relative_safety_clipped": abs(
                                        limited_values[joint_index] - sent_values[joint_index]
                                    )
                                    > 1e-6,
                                    "tracking_limited": abs(values[joint_index] - limited_values[joint_index]) > 1e-6,
                                }
                            )
                    measured_before = measured_after.copy()

                    if (
                        policy_prefetcher is not None
                        and step_id == prefetch_after_step
                        and not self.inference_stop.is_set()
                    ):
                        next_prediction = policy_prefetcher.submit(
                            self._policy_observation(observation, task)
                        )
                        next_prediction_offset = lead_steps

                    target_time += CONTROL_DT
                    remaining = target_time - time.perf_counter()
                    if remaining > 0:
                        time.sleep(remaining)

                if executed_raw:
                    last_observation = observation
                    raw_mean, raw_max = self._delta_stats(executed_raw)
                    clipped_mean, clipped_max = self._delta_stats(executed_clipped)
                    sent_mean, sent_max = self._delta_stats(executed_sent)
                    raw_boundary = (
                        None
                        if previous_chunk_last_raw is None
                        else np.abs(executed_raw[0] - previous_chunk_last_raw)
                    )
                    clipped_boundary = (
                        None
                        if previous_chunk_last_clipped is None
                        else np.abs(executed_clipped[0] - previous_chunk_last_clipped)
                    )
                    sent_boundary = (
                        None
                        if previous_chunk_last_sent is None
                        else np.abs(executed_sent[0] - previous_chunk_last_sent)
                    )
                    write_action_log(
                        {
                            "record_type": "chunk_summary",
                            "chunk_id": chunk_id,
                            "timestamp": datetime.now().astimezone().isoformat(timespec="microseconds"),
                            "inference_latency": inference_seconds,
                            "steps_executed": len(executed_raw),
                            "raw_internal_mean_delta": self._named_axis_values(raw_mean),
                            "raw_internal_max_delta": self._named_axis_values(raw_max),
                            "raw_boundary_delta": None
                            if raw_boundary is None
                            else self._named_axis_values(raw_boundary),
                            "clipped_internal_mean_delta": self._named_axis_values(clipped_mean),
                            "clipped_internal_max_delta": self._named_axis_values(clipped_max),
                            "clipped_boundary_delta": None
                            if clipped_boundary is None
                            else self._named_axis_values(clipped_boundary),
                            "sent_internal_mean_delta": self._named_axis_values(sent_mean),
                            "sent_internal_max_delta": self._named_axis_values(sent_max),
                            "sent_boundary_delta": None
                            if sent_boundary is None
                            else self._named_axis_values(sent_boundary),
                            "chunk_boundary_interval": chunk_boundary_interval,
                            "temporal_ensemble_overlap": ensemble_overlap,
                            "policy_wait_seconds": policy_wait_seconds,
                            "prediction_offset_steps": prediction_offset,
                            "prediction_ready_before_boundary": prediction_ready_before_boundary,
                        }
                    )
                    if action_log_file is not None:
                        action_log_file.flush()
                    if debug_csv_file is not None:
                        debug_csv_file.flush()
                    previous_chunk_last_raw = executed_raw[-1]
                    previous_chunk_last_clipped = executed_clipped[-1]
                    previous_chunk_last_sent = executed_sent[-1]
                previous_prediction_tail = model_raw_chunk[horizon:].copy()

            should_return = normal_completion or self.return_after_stop
            if should_return and self.home_pose is not None:
                with self.lock:
                    self.inference_status = "returning"
                self._add_log("robot", "평가 시작 자세로 자동 복귀")
                self._return_to_pose(robot, self.home_pose)
            with self.lock:
                self.inference_status = "done" if normal_completion else "stopped"
            self._add_log(
                "control",
                f"평가 종료 · chunks={self.chunk_count} · commands={self.command_count}",
            )
        except InterruptedError as error:
            with self.lock:
                self.inference_status = "stopped"
            self._add_log("control", str(error))
        except Exception as error:
            with self.lock:
                self.inference_status = "error"
                self.inference_error = str(error)
            self._add_log("error", f"{type(error).__name__}: {error}")
        finally:
            valid_dts = np.asarray([dt for dt in command_dts if dt > 0], dtype=np.float64)
            boundary_dts = np.asarray(chunk_boundary_intervals, dtype=np.float64)
            write_action_log(
                {
                    "record_type": "session_summary",
                    "timestamp": datetime.now().astimezone().isoformat(timespec="microseconds"),
                    "commands": self.command_count,
                    "chunks": self.chunk_count,
                    "average_hz": None if valid_dts.size == 0 else float(1.0 / valid_dts.mean()),
                    "min_hz": None if valid_dts.size == 0 else float(1.0 / valid_dts.max()),
                    "max_hz": None if valid_dts.size == 0 else float(1.0 / valid_dts.min()),
                    "mean_command_interval": None
                    if valid_dts.size == 0
                    else float(valid_dts.mean()),
                    "chunk_boundary_interval_mean": None
                    if boundary_dts.size == 0
                    else float(boundary_dts.mean()),
                    "chunk_boundary_interval_min": None
                    if boundary_dts.size == 0
                    else float(boundary_dts.min()),
                    "chunk_boundary_interval_max": None
                    if boundary_dts.size == 0
                    else float(boundary_dts.max()),
                    "policy_prefetch_enabled": POLICY_PREFETCH_ENABLED,
                    "temporal_ensemble_enabled": TEMPORAL_ENSEMBLE_ENABLED,
                    "prefetch_misses": prefetch_misses,
                    "tracking_goal_error_p95": None if not tracking_errors else np.percentile(tracking_errors, 95, axis=0).tolist(),
                    "tracking_command_error_p95": None if not tracking_command_errors else np.percentile(tracking_command_errors, 95, axis=0).tolist(),
                    "tracking_limited_fraction": (tracking_limited_counts / max(1, len(tracking_errors))).tolist(),
                }
            )
            if action_log_file is not None:
                action_log_file.close()
                self._add_log("logging", f"action 계측 저장 완료: {action_log_path.name}")
            if debug_csv_file is not None:
                debug_csv_file.close()
                self._add_log("logging", f"joint CSV 저장 완료: {debug_csv_path.name}")
            if robot is not None:
                try:
                    if robot.is_connected:
                        robot.disconnect()
                        self._add_log("robot", "연결 종료·토크 해제")
                except Exception as error:
                    self._add_log("error", f"로봇 해제 오류: {error}")
            if client is not None:
                client.close()
            if policy_prefetcher is not None:
                policy_prefetcher.close()
            with self.lock:
                if self.inference_started_at is not None:
                    self.last_elapsed = max(
                        0.0, time.monotonic() - self.inference_started_at
                    )
                self.inference_thread = None
                self.inference_started_at = None
            time.sleep(0.4)
            self.start_preview()

    def _return_to_pose(self, robot, target, timeout=25.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.inference_stop.is_set() and not self.return_after_stop:
                raise InterruptedError("비상 정지로 원위치 복귀를 중단했습니다.")
            observation = robot.get_observation()
            current, front, wrist = self._update_observation(observation)
            error = target - current
            if np.max(np.abs(error)) < 1.5:
                self._add_log("robot", f"원위치 복귀 완료: {np.round(current, 2)}")
                return
            command = current + np.clip(error, -2.0, 2.0)
            robot.send_action(self._action_dict(command))
            time.sleep(0.08)
        raise RuntimeError("25초 안에 원위치로 복귀하지 못했습니다.")

    def return_home(self):
        with self.lock:
            if self.inference_thread and self.inference_thread.is_alive():
                raise RuntimeError("추론 중에는 별도 원위치 복귀를 실행할 수 없습니다.")
            if self.home_pose is None:
                raise RuntimeError("저장된 평가 시작 자세가 없습니다.")
            self.inference_status = "returning"
            target = self.home_pose.copy()
            self.inference_stop.clear()
            self.return_after_stop = True
            self.inference_thread = threading.Thread(
                target=self._return_home_worker, args=(target,), daemon=True
            )
            self.inference_thread.start()

    def _return_home_worker(self, target):
        robot = None
        try:
            self.stop_preview()
            robot = make_robot_from_config(
                SO101FollowerConfig(
                    port=ROBOT_PORT,
                    id="my_follower",
                    calibration_dir=CALIBRATION_DIR,
                    cameras={},
                    max_relative_target=MAX_RELATIVE_TARGET,
                )
            )
            robot.connect()
            self._return_to_pose_without_cameras(robot, target)
            with self.lock:
                self.inference_status = "done"
        except InterruptedError as error:
            with self.lock:
                self.inference_status = "stopped"
            self._add_log("control", str(error))
        except Exception as error:
            with self.lock:
                self.inference_status = "error"
                self.inference_error = str(error)
            self._add_log("error", f"원위치 복귀 오류: {error}")
        finally:
            if robot is not None:
                try:
                    if robot.is_connected:
                        robot.disconnect()
                        self._add_log("robot", "원위치 복귀 후 토크 해제")
                except Exception as error:
                    self._add_log("error", f"로봇 해제 오류: {error}")
            with self.lock:
                self.inference_thread = None
            time.sleep(0.4)
            self.start_preview()

    def _return_to_pose_without_cameras(self, robot, target, timeout=25.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.inference_stop.is_set() and not self.return_after_stop:
                raise InterruptedError("비상 정지로 원위치 복귀를 중단했습니다.")
            observation = robot.get_observation()
            current = np.array([observation[key] for key in MOTOR_KEYS], dtype=np.float64)
            with self.lock:
                self.current_state = current
            error = target - current
            if np.max(np.abs(error)) < 1.5:
                self._add_log("robot", f"원위치 복귀 완료: {np.round(current, 2)}")
                return
            robot.send_action(self._action_dict(current + np.clip(error, -2.0, 2.0)))
            time.sleep(0.08)
        raise RuntimeError("25초 안에 원위치로 복귀하지 못했습니다.")

    def mark_result(self, result: str, reason: str = ""):
        if result not in {"success", "failure"}:
            raise ValueError("result는 success 또는 failure여야 합니다.")
        with self.lock:
            if self.inference_thread and self.inference_thread.is_alive():
                raise RuntimeError("실행 중인 평가는 종료 후 판정하세요.")
            if self.recording_thread and self.recording_thread.is_alive():
                raise RuntimeError("영상 녹화를 종료한 뒤 평가를 판정하세요.")
            if not self.latest_action_log:
                raise RuntimeError("판정할 추론 action 로그가 없습니다.")
            record = {
                "timestamp": datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),
                "result": result,
                "reason": str(reason).strip(),
                "video": self.latest_video,
                "action_log": self.latest_action_log,
                "checkpoint": str(CHECKPOINT_PATH),
                "target_object": self.target_object,
                "task": self.task,
                "action_horizon": self.action_horizon,
                "duration": self.duration,
            }
            RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
            with (RESULTS_ROOT / "eval_results.jsonl").open(
                "a", encoding="utf-8"
            ) as file:
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.latest_result = record
        self._add_log("evaluation", f"{result} 판정 저장")
        return record

    def list_videos(self):
        RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
        with self.lock:
            active_video = self.recording_video
        videos = []
        paths = sorted(
            RESULTS_ROOT.glob("*.mp4"), key=lambda item: item.stat().st_mtime, reverse=True
        )
        for path in (item for item in paths if item.name != active_video):
            videos.append(
                {
                    "name": path.name,
                    "size_mb": round(path.stat().st_size / 1_048_576, 1),
                    "modified": datetime.fromtimestamp(path.stat().st_mtime).strftime(
                        "%Y-%m-%d %H:%M:%S"
                    ),
                    "url": f"/videos/{path.name}",
                }
            )
            if len(videos) >= 30:
                break
        return videos

    def shutdown(self):
        self.stop_recording()
        thread = self.inference_thread
        self.stop_inference(return_home=False)
        if thread and thread.is_alive():
            # Wait for robot.disconnect() before stopping its model server.
            # A fixed timeout could leave the thread alive and skip model cleanup.
            thread.join()
        self.stop_preview()
        self.stop_model()
