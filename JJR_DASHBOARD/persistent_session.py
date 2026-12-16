import json
import shutil
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path

import cv2

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets import LeRobotDataset, aggregate_pipeline_dataset_features, create_initial_features
from lerobot.processor import make_default_processors
from lerobot.robots import make_robot_from_config
from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
from lerobot.teleoperators import make_teleoperator_from_config
from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame, combine_feature_dicts


class PersistentSession:
    # 하나의 연결에서 텔레옵과 녹화 버퍼를 독립적으로 관리한다.
    def __init__(self, state, dataset_root, staging_root, trash_root, save_state):
        self.state = state
        self.dataset_root = Path(dataset_root)
        self.staging_root = Path(staging_root)
        self.trash_root = Path(trash_root)
        self.save_state = save_state
        self.robot = None
        self.teleop = None
        self.dataset = None
        self.pending_root = None
        self.thread = None
        self.running = False
        self.recording = False
        self.status = "idle"
        self.started_at = None
        self.frames = {}
        self.log = []
        self.lock = threading.RLock()
        self.teleop_action_processor = None
        self.robot_action_processor = None
        self.robot_observation_processor = None
        self.features = None
        self.current_dataset_name = None
        self.current_task = None
        self.current_target_object = None
        self.current_target_position = None

    def teleop_snapshot(self):
        # 텔레옵 연결 상태를 반환한다.
        with self.lock:
            return {"enabled": self.running, "running": self.running}

    def recorder_snapshot(self):
        # 녹화 버퍼 상태와 오류 로그를 반환한다.
        with self.lock:
            return {
                "status": self.status,
                "started_at": self.started_at,
                "pending": self.pending_root is not None,
                "dataset_name": self.current_dataset_name,
                "task": self.current_task,
                "target_object": self.current_target_object,
                "target_position": self.current_target_position,
                "log": self.log[-20:],
            }

    def connect(self):
        # 리더·팔로워·카메라를 한 번 연결하고 제어 루프를 시작한다.
        with self.lock:
            if self.running:
                return
            cameras = {
                "front": OpenCVCameraConfig(
                    index_or_path="/dev/v4l/by-id/usb-046d_HD_Webcam_C525_58B48460-video-index0",
                    width=640, height=480, fps=30,
                ),
                "wrist": OpenCVCameraConfig(
                    index_or_path="/dev/v4l/by-id/usb-Hewlett_Packard_HP_Webcam_HD_4310-video-index0",
                    width=640, height=480, fps=30,
                ),
            }
            robot_config = SO101FollowerConfig(
                port=self.state["robot_port"], id="my_follower",
                calibration_dir=Path("/path/to/VORA/calibration/follower"), cameras=cameras,
            )
            teleop_config = SO101LeaderConfig(
                port=self.state["teleop_port"], id="my_leader",
                calibration_dir=Path("/path/to/VORA/calibration/leader"),
            )
            self.robot = make_robot_from_config(robot_config)
            self.teleop = make_teleoperator_from_config(teleop_config)
            self.teleop_action_processor, self.robot_action_processor, self.robot_observation_processor = make_default_processors()
            action_features = aggregate_pipeline_dataset_features(
                pipeline=self.teleop_action_processor,
                initial_features=create_initial_features(action=self.robot.action_features), use_videos=True,
            )
            observation_features = aggregate_pipeline_dataset_features(
                pipeline=self.robot_observation_processor,
                initial_features=create_initial_features(observation=self.robot.observation_features), use_videos=True,
            )
            self.features = combine_feature_dicts(action_features, observation_features)
        try:
            self.teleop.connect()
            self.robot.connect()
        except Exception:
            self._disconnect_devices()
            raise
        with self.lock:
            self.running = True
            self.status = "idle"
            self.log = []
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def _loop(self):
        # 30FPS 텔레옵을 유지하고 녹화 중일 때만 프레임을 버퍼에 추가한다.
        interval = 1 / 30
        try:
            while self.running:
                started = time.perf_counter()
                raw_obs = self.robot.get_observation()
                obs = self.robot_observation_processor(raw_obs)
                raw_action = self.teleop.get_action()
                action = self.teleop_action_processor((raw_action, raw_obs))
                command = self.robot_action_processor((action, raw_obs))
                self.robot.send_action(command)
                with self.lock:
                    for key, value in obs.items():
                        camera_key = key.rsplit(".", 1)[-1]
                        if camera_key in {"front", "wrist"}:
                            self.frames[camera_key] = value
                    if self.recording and self.dataset is not None:
                        observation_frame = build_dataset_frame(self.dataset.features, obs, prefix=OBS_STR)
                        action_frame = build_dataset_frame(self.dataset.features, action, prefix=ACTION)
                        self.dataset.add_frame({**observation_frame, **action_frame, "task": self.current_task})
                time.sleep(max(0, interval - (time.perf_counter() - started)))
        except Exception as error:
            with self.lock:
                self.log.append(f"{type(error).__name__}: {error}")
                self.status = "error"
                self.running = False
        finally:
            self._disconnect_devices()

    def disconnect(self):
        # 녹화 중이 아닐 때만 지속 텔레옵 연결을 종료한다.
        with self.lock:
            if self.recording:
                raise RuntimeError("녹화를 먼저 중지하세요.")
            self.running = False
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)
        self._disconnect_devices()

    def _disconnect_devices(self):
        # 연결된 로봇과 리더 장치를 각각 한 번만 해제한다.
        try:
            if self.robot:
                for camera in self.robot.cameras.values():
                    if camera.is_connected or camera.thread is not None:
                        camera.disconnect()
        except Exception as error:
            self.log.append(f"camera disconnect: {error}")
        try:
            if self.robot and self.robot.bus.is_connected:
                self.robot.bus.disconnect(self.robot.config.disable_torque_on_disconnect)
        except Exception as error:
            self.log.append(f"robot bus disconnect: {error}")
        try:
            if self.teleop and self.teleop.bus.is_connected:
                self.teleop.bus.disconnect()
        except Exception as error:
            self.log.append(f"teleop bus disconnect: {error}")
        self.robot = None
        self.teleop = None

    def start_recording(self):
        # 연결된 텔레옵 루프에서 새 LeRobot 에피소드 버퍼만 시작한다.
        with self.lock:
            if not self.running:
                raise RuntimeError("먼저 텔레옵을 ON으로 연결하세요.")
            if self.status != "idle" or self.pending_root is not None:
                raise RuntimeError("저장 또는 폐기하지 않은 에피소드가 있습니다.")
            self.current_dataset_name = str(self.state["dataset_name"])
            self.current_task = str(self.state["task"])
            self.current_target_object = str(self.state["target_object"])
            self.current_target_position = str(self.state["target_position"])
            if not all((self.current_dataset_name, self.current_task, self.current_target_object, self.current_target_position)):
                raise RuntimeError("데이터셋·목표 물체·위치·task 설정이 필요합니다.")
            token = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            self.pending_root = self.staging_root / token
            self.dataset = LeRobotDataset.create(
                repo_id="local/pending", fps=30, root=self.pending_root,
                robot_type=self.robot.name, features=self.features, use_videos=True,
                image_writer_processes=0, image_writer_threads=8,
            )
            self.recording = True
            self.status = "recording"
            self.started_at = time.time()

    def stop_recording(self):
        # 텔레옵 연결은 유지하고 데이터 버퍼 기록만 중지한다.
        with self.lock:
            if not self.recording:
                raise RuntimeError("현재 녹화 중이 아닙니다.")
            self.recording = False
            self.status = "pending"
            self.started_at = None

    def save(self, category, category_labels, safe_name):
        # 중지된 에피소드를 인코딩하고 선택한 분류 폴더로 이동한다.
        if category not in category_labels:
            raise ValueError("올바르지 않은 데이터 분류입니다.")
        with self.lock:
            if self.status != "pending" or self.dataset is None:
                raise RuntimeError("저장할 중지된 에피소드가 없습니다.")
            self.status = "saving"
            dataset = self.dataset
            source = self.pending_root
            dataset_name = self.current_dataset_name
            task = self.current_task
            target_object = self.current_target_object
            target_position = self.current_target_position
        dataset.save_episode()
        dataset.finalize()
        target = self.dataset_root / safe_name(dataset_name) / category / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(target))
        target.joinpath("dashboard-label.json").write_text(json.dumps({
            "category": category, "category_label": category_labels[category],
            "task": task,
            "target_object": target_object,
            "target_position": target_position,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        with self.lock:
            self.state["counts"][category] += 1
            self.save_state()
            self.dataset = None
            self.pending_root = None
            self.current_dataset_name = None
            self.current_task = None
            self.current_target_object = None
            self.current_target_position = None
            self.status = "idle"
        return target

    def discard(self):
        # 저장하지 않을 에피소드 버퍼를 휴지통으로 이동한다.
        with self.lock:
            if self.recording or self.pending_root is None:
                raise RuntimeError("녹화를 중지한 에피소드만 폐기할 수 있습니다.")
            if self.dataset is not None:
                self.dataset.clear_episode_buffer()
                self.dataset.finalize()
            self.trash_root.mkdir(parents=True, exist_ok=True)
            if self.pending_root.exists():
                shutil.move(str(self.pending_root), str(self.trash_root / f"discarded-{self.pending_root.name}"))
            self.dataset = None
            self.pending_root = None
            self.current_dataset_name = None
            self.current_task = None
            self.current_target_object = None
            self.current_target_position = None
            self.status = "idle"

    def jpeg(self, key):
        # 지속 제어 루프의 최신 카메라 프레임을 JPEG로 반환한다.
        with self.lock:
            frame = self.frames.get(key)
            frame = None if frame is None else frame.copy()
        if frame is None:
            return None
        if frame.shape[-1] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return encoded.tobytes() if ok else None


# 텔레옵과 데이터 기록을 같은 시간축에서 처리해 재연결 없이 동기화된 학습 데이터를 만든다.
