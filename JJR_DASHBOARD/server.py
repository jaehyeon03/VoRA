import json
import mimetypes
import os
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

DASHBOARD_PYTHON = Path("/path/to/miniconda3/envs/JJR/bin/python")


def ensure_lerobot_runtime():
    """JJR1.5에서 실행해도 LeRobot 호환 런타임으로 자동 전환한다."""
    try:
        from lerobot.cameras.opencv.configuration_opencv import (  # noqa: F401
            OpenCVCameraConfig,
        )
    except (ImportError, ModuleNotFoundError) as error:
        current_python = Path(sys.executable).resolve()
        target_python = DASHBOARD_PYTHON.resolve()
        if current_python == target_python:
            raise RuntimeError(
                f"JJR 환경에서도 LeRobot을 불러오지 못했습니다: {error}"
            ) from error
        if not target_python.is_file():
            raise RuntimeError(
                f"대시보드용 JJR Python을 찾을 수 없습니다: {target_python}"
            ) from error
        print(
            "JJR1.5 환경을 감지했습니다. "
            "LeRobot 호환 JJR 런타임으로 자동 전환합니다.",
            flush=True,
        )
        os.execv(
            str(target_python),
            [str(target_python), str(Path(__file__).resolve()), *sys.argv[1:]],
        )


ensure_lerobot_runtime()

from persistent_session import PersistentSession  # noqa: E402


HOST = "127.0.0.1"
PORT = 8000
PROJECT_ROOT = Path("/path/to/VORA").resolve()
DATASET_ROOT = Path("/path/to/datasets").resolve()
STATIC_ROOT = Path(__file__).parent.joinpath("static").resolve()
STATE_FILE = DATASET_ROOT / ".dashboard-state.json"
STAGING_ROOT = DATASET_ROOT / ".staging"
TRASH_ROOT = DATASET_ROOT / ".trash"
TEXT_EXTENSIONS = {".py", ".json", ".jsonl", ".md", ".txt", ".yaml", ".yml", ".toml", ".csv", ".sh", ".js", ".css", ".html"}
IGNORED_NAMES = {".git", ".trash", ".staging", "__pycache__", "node_modules"}
CATEGORY_LABELS = {"success": "성공", "failure": "실패", "retry": "재시도"}
OBJECTS = {
    "green_grape": {
        "label": "Green grape",
        "task": "Pick up the green grape and place it in the bowl.",
    },
    "red_green_watermelon": {
        "label": "Red and green watermelon",
        "task": "Pick up the red and green watermelon and place it in the bowl.",
    },
    "brown_fish": {
        "label": "Brown fish",
        "task": "Pick up the brown fish and place it in the bowl.",
    },
}
POSITIONS = {"left": "왼쪽", "center": "가운데", "right": "오른쪽"}


def default_state():
    # 대시보드의 초기 설정값을 반환한다.
    return {
        "dataset_name": "pick_named_objects_to_bowl",
        "target_object": "green_grape",
        "target_position": "left",
        "task": OBJECTS["green_grape"]["task"],
        "goals": {"success": 150, "failure": 0, "retry": 0},
        "counts": {"success": 0, "failure": 0, "retry": 0},
        "robot_port": "/dev/serial/by-id/YOUR_FOLLOWER_DEVICE",
        "teleop_port": "/dev/serial/by-id/YOUR_LEADER_DEVICE",
    }


def load_state():
    # NAS에서 목표와 누적 횟수를 불러온다.
    if not STATE_FILE.exists():
        return default_state()
    try:
        loaded = {**default_state(), **json.loads(STATE_FILE.read_text(encoding="utf-8"))}
        if loaded.get("target_object") not in OBJECTS:
            loaded["target_object"] = "green_grape"
        if loaded.get("target_position") not in POSITIONS:
            loaded["target_position"] = "left"
        loaded["task"] = OBJECTS[loaded["target_object"]]["task"]
        if loaded.get("robot_port") == "/dev/ttyACM1":
            loaded["robot_port"] = default_state()["robot_port"]
        if loaded.get("teleop_port") == "/dev/ttyACM0":
            loaded["teleop_port"] = default_state()["teleop_port"]
        return loaded
    except (OSError, json.JSONDecodeError):
        return default_state()


def save_state():
    # 목표와 누적 횟수를 NAS에 저장한다.
    STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


state_lock = threading.Lock()
state = load_state()



class PreviewController:
    # 별도 카메라 미리보기 서버를 녹화 상태에 맞춰 관리한다.
    def __init__(self):
        self.process = None

    def on(self):
        # 로컬 8080 포트에서 카메라 미리보기를 시작한다.
        if self.process is not None and self.process.poll() is None:
            return
        command = ["/path/to/miniconda3/envs/JJR/bin/python", "/path/to/VORA/CAMERA/camera_stream.py", "--port", "8080"]
        self.process = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def off(self):
        # LeRobot이 카메라를 쓰기 전에 미리보기를 종료한다.
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=3)
        self.process = None


preview = PreviewController()


session = PersistentSession(state, DATASET_ROOT, STAGING_ROOT, TRASH_ROOT, save_state)


class PersistentTeleopAdapter:
    # 기존 API 이름을 지속 텔레옵 세션에 연결한다.
    def snapshot(self):
        return session.teleop_snapshot()

    def on(self):
        preview.off()
        try:
            session.connect()
        except Exception:
            preview.on()
            raise

    def off(self, preserve=False):
        session.disconnect()
        preview.on()


class PersistentRecorderAdapter:
    # 기존 녹화 API를 지속 세션의 버퍼 제어에 연결한다.
    def snapshot(self):
        return session.recorder_snapshot()

    def start(self):
        session.start_recording()

    def stop(self):
        session.stop_recording()

    def save(self, category):
        return session.save(category, CATEGORY_LABELS, safe_name)

    def discard(self):
        session.discard()


teleop = PersistentTeleopAdapter()
recorder = PersistentRecorderAdapter()


def safe_name(value):
    # 파일명에 사용할 수 있는 안전한 문자만 허용한다.
    value = str(value).strip()
    if not value or value in {".", ".."} or "/" in value or "\\" in value:
        raise ValueError("올바르지 않은 이름입니다.")
    return value


def resolve_allowed(root_key, relative=""):
    # 허용된 두 루트 밖으로 나가는 경로를 차단한다.
    roots = {"project": PROJECT_ROOT, "datasets": DATASET_ROOT}
    if root_key not in roots:
        raise ValueError("허용되지 않은 루트입니다.")
    root = roots[root_key]
    target = root.joinpath(unquote(relative).lstrip("/")).resolve(strict=False)
    if target != root and root not in target.parents:
        raise PermissionError("허용된 폴더 밖에는 접근할 수 없습니다.")
    return root, target


def tree_entry(path, root, depth=0):
    # VS Code 형태 탐색기에 필요한 파일 트리를 만든다.
    relative = str(path.relative_to(root)) if path != root else ""
    item = {"name": path.name or str(root), "path": relative, "type": "folder" if path.is_dir() else "file"}
    if path.is_dir() and depth < 5:
        children = []
        try:
            paths = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
            for child in paths:
                if child.name in IGNORED_NAMES or child.name.startswith(".dashboard"):
                    continue
                children.append(tree_entry(child, root, depth + 1))
        except OSError:
            item["error"] = "읽기 권한 없음"
        item["children"] = children
    return item


def episode_metadata(episode):
    metadata_path = episode / "dashboard-label.json"
    try:
        if metadata_path.is_file():
            return json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    return {}


def recount_categories(dataset_name):
    dataset = DATASET_ROOT / safe_name(dataset_name)
    return {
        category: sum(1 for path in (dataset / category).iterdir() if path.is_dir())
        if (dataset / category).is_dir() else 0
        for category in CATEGORY_LABELS
    }


def object_counts():
    counts = {
        key: {"total": 0, **{position: 0 for position in POSITIONS}}
        for key in OBJECTS
    }
    success_root = DATASET_ROOT / safe_name(state["dataset_name"]) / "success"
    if not success_root.is_dir():
        return counts
    for episode in success_root.iterdir():
        if not episode.is_dir():
            continue
        metadata = episode_metadata(episode)
        target_object = metadata.get("target_object")
        target_position = metadata.get("target_position")
        if target_object not in counts or target_position not in POSITIONS:
            continue
        counts[target_object]["total"] += 1
        counts[target_object][target_position] += 1
    return counts


def list_episodes():
    # 현재 데이터셋의 분류별 에피소드 목록을 최신순으로 반환한다.
    dataset = DATASET_ROOT / safe_name(state["dataset_name"])
    episodes = []
    for category, label in CATEGORY_LABELS.items():
        category_root = dataset / category
        if not category_root.is_dir():
            continue
        for episode in category_root.iterdir():
            if not episode.is_dir():
                continue
            metadata = episode_metadata(episode)
            episodes.append({
                "name": episode.name,
                "category": category,
                "category_label": label,
                "task": metadata.get("task", state["task"]),
                "target_object": metadata.get("target_object"),
                "target_object_label": OBJECTS.get(metadata.get("target_object"), {}).get("label"),
                "target_position": metadata.get("target_position"),
                "target_position_label": POSITIONS.get(metadata.get("target_position")),
                "saved_at": metadata.get("saved_at", datetime.fromtimestamp(episode.stat().st_mtime).isoformat(timespec="seconds")),
                "mtime": episode.stat().st_mtime,
            })
    return sorted(episodes, key=lambda item: item["mtime"], reverse=True)


class Handler(BaseHTTPRequestHandler):
    # 정적 화면과 JSON API 및 카메라 스트림을 제공한다.
    def send_json(self, payload, status=200):
        # UTF-8 JSON 응답을 전송한다.
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        # 요청 본문의 JSON 데이터를 읽는다.
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        # 브라우저의 조회 요청을 경로별로 처리한다.
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/state":
                with state_lock:
                    payload = {
                        **state,
                        "recorder": recorder.snapshot(),
                        "teleop": teleop.snapshot(),
                        "objects": OBJECTS,
                        "positions": POSITIONS,
                        "object_counts": object_counts(),
                        "per_object_goal": state["goals"]["success"] // len(OBJECTS),
                    }
                return self.send_json(payload)
            if parsed.path == "/api/tree":
                roots = {
                    "project": tree_entry(PROJECT_ROOT, PROJECT_ROOT),
                    "datasets": tree_entry(DATASET_ROOT, DATASET_ROOT),
                }
                return self.send_json(roots)
            if parsed.path == "/api/episodes":
                return self.send_json({"episodes": list_episodes()})
            if parsed.path == "/api/file":
                query = parse_qs(parsed.query)
                root, target = resolve_allowed(query.get("root", [""])[0], query.get("path", [""])[0])
                if target.is_dir() or target.suffix.lower() not in TEXT_EXTENSIONS or target.stat().st_size > 1_000_000:
                    raise ValueError("이 파일은 텍스트 편집기로 열 수 없습니다.")
                return self.send_json({"content": target.read_text(encoding="utf-8"), "path": str(target.relative_to(root))})
            if parsed.path.startswith("/stream/"):
                return self.stream_camera(parsed.path.rsplit("/", 1)[-1])
            return self.serve_static(parsed.path)
        except Exception as error:
            self.send_json({"error": str(error)}, 400)

    def stream_camera(self, key):
        # 지속 텔레옵 세션의 최신 카메라 프레임을 송출한다.
        if key not in {"front", "wrist"}:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                jpeg = session.jpeg(key)
                if jpeg:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_POST(self):
        # 파일 조작과 녹화 제어 요청을 처리한다.
        try:
            data = self.read_json()
            if self.path == "/api/settings":
                protected = {"dataset_name", "target_object", "target_position"}
                if protected.intersection(data) and recorder.snapshot()["status"] != "idle":
                    raise RuntimeError("녹화 중이거나 분류 대기 중에는 데이터 설정을 바꿀 수 없습니다.")
                with state_lock:
                    previous_dataset = state["dataset_name"]
                    if "dataset_name" in data:
                        state["dataset_name"] = safe_name(data["dataset_name"])
                    for key in ("robot_port", "teleop_port"):
                        if key in data:
                            state[key] = str(data[key]).strip()
                    if "target_object" in data:
                        if data["target_object"] not in OBJECTS:
                            raise ValueError("올바르지 않은 목표 물체입니다.")
                        state["target_object"] = data["target_object"]
                    if "target_position" in data:
                        if data["target_position"] not in POSITIONS:
                            raise ValueError("올바르지 않은 목표 위치입니다.")
                        state["target_position"] = data["target_position"]
                    state["task"] = OBJECTS[state["target_object"]]["task"]
                    if state["dataset_name"] != previous_dataset:
                        state["counts"] = recount_categories(state["dataset_name"])
                    if "goals" in data:
                        state["goals"] = {
                            key: max(0, int(data["goals"].get(key, state["goals"][key])))
                            for key in CATEGORY_LABELS
                        }
                    save_state()
                return self.send_json({"ok": True})
            if self.path == "/api/record/start":
                recorder.start()
                return self.send_json({"ok": True})
            if self.path == "/api/teleop/on":
                if recorder.snapshot()["status"] != "idle":
                    raise RuntimeError("녹화 처리 중에는 텔레옵 상태를 바꿀 수 없습니다.")
                teleop.on()
                return self.send_json({"ok": True})
            if self.path == "/api/teleop/off":
                if recorder.snapshot()["status"] in {"recording", "starting", "stopping"}:
                    raise RuntimeError("녹화 중에는 텔레옵을 끌 수 없습니다.")
                teleop.off()
                return self.send_json({"ok": True})
            if self.path == "/api/record/stop":
                recorder.stop()
                return self.send_json({"ok": True})
            if self.path == "/api/record/save":
                target = recorder.save(data.get("category", ""))
                return self.send_json({"ok": True, "path": str(target)})
            if self.path == "/api/record/discard":
                recorder.discard()
                return self.send_json({"ok": True})
            if self.path == "/api/episode/delete":
                category = data.get("category", "")
                if category not in CATEGORY_LABELS:
                    raise ValueError("올바르지 않은 분류입니다.")
                episode_name = safe_name(data.get("name", ""))
                dataset_name = safe_name(state["dataset_name"])
                target = (DATASET_ROOT / dataset_name / category / episode_name).resolve()
                if DATASET_ROOT not in target.parents or not target.is_dir():
                    raise FileNotFoundError("에피소드를 찾을 수 없습니다.")
                TRASH_ROOT.mkdir(parents=True, exist_ok=True)
                trash_target = TRASH_ROOT / f"episode-{datetime.now():%Y%m%d-%H%M%S}-{category}-{episode_name}"
                target.rename(trash_target)
                state["counts"][category] = max(0, state["counts"][category] - 1)
                save_state()
                return self.send_json({"ok": True, "trash_path": str(trash_target)})
            if self.path == "/api/fs/create":
                root, parent = resolve_allowed(data["root"], data.get("parent", ""))
                target = parent / safe_name(data["name"])
                resolve_allowed(data["root"], str(target.relative_to(root)))
                target.mkdir() if data.get("type") == "folder" else target.touch(exist_ok=False)
                return self.send_json({"ok": True})
            if self.path == "/api/fs/write":
                _, target = resolve_allowed(data["root"], data["path"])
                if target.suffix.lower() not in TEXT_EXTENSIONS:
                    raise ValueError("허용된 텍스트 파일만 수정할 수 있습니다.")
                target.write_text(str(data.get("content", "")), encoding="utf-8")
                return self.send_json({"ok": True})
            if self.path == "/api/fs/rename":
                root, target = resolve_allowed(data["root"], data["path"])
                renamed = target.with_name(safe_name(data["name"]))
                resolve_allowed(data["root"], str(renamed.relative_to(root)))
                target.rename(renamed)
                return self.send_json({"ok": True})
            if self.path == "/api/fs/delete":
                root, target = resolve_allowed(data["root"], data["path"])
                if target == root:
                    raise PermissionError("루트 폴더는 삭제할 수 없습니다.")
                trash = (TRASH_ROOT if root == DATASET_ROOT else PROJECT_ROOT / ".trash")
                trash.mkdir(parents=True, exist_ok=True)
                target.rename(trash / f"{datetime.now():%Y%m%d-%H%M%S}-{target.name}")
                return self.send_json({"ok": True})
            self.send_json({"error": "없는 API입니다."}, 404)
        except Exception as error:
            self.send_json({"error": str(error)}, 400)


    def serve_static(self, request_path):
        # 대시보드의 HTML과 CSS 및 JavaScript 파일을 제공한다.
        relative = "index.html" if request_path == "/" else request_path.lstrip("/")
        target = STATIC_ROOT.joinpath(relative).resolve(strict=False)
        if target != STATIC_ROOT and STATIC_ROOT not in target.parents:
            return self.send_error(403)
        if not target.is_file():
            return self.send_error(404)
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        # 반복되는 HTTP 접근 로그를 숨긴다.
        pass


def main():
    # 필요한 NAS 폴더를 준비하고 대시보드 서버를 실행한다.
    DATASET_ROOT.mkdir(parents=True, exist_ok=True)
    STAGING_ROOT.mkdir(parents=True, exist_ok=True)
    TRASH_ROOT.mkdir(parents=True, exist_ok=True)
    preview.on()
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"JJR Dataset Studio: http://127.0.0.1:{PORT}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        teleop.off()
        preview.off()
        server.server_close()


if __name__ == "__main__":
    main()

# 서버가 파일·카메라·녹화를 통합하고 정적 UI를 분리해 장비 제어와 화면 수정을 안전하게 나눴다.
