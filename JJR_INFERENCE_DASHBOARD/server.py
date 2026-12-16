from __future__ import annotations

import json
import mimetypes
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from inference_session import RESULTS_ROOT, InferenceSession


HOST = os.environ.get("DASHBOARD_HOST", "127.0.0.1")
PORT = int(os.environ.get("DASHBOARD_PORT", "8100"))
STATIC_ROOT = Path(__file__).parent.joinpath("static").resolve()
session = InferenceSession()


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "JJRInferenceDashboard/1.0"

    def send_json(self, payload, status=200):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if path == "/api/status":
                return self.send_json(session.snapshot())
            if path == "/api/camera/front":
                image = session.front_snapshot_jpeg()
                if image is None:
                    return self.send_json({"error": "전면 카메라의 최신 사진이 없습니다."}, 503)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(image)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return self.wfile.write(image)
            if path == "/api/videos":
                return self.send_json({"videos": session.list_videos()})
            if path.startswith("/stream/"):
                return self.stream_camera(path.rsplit("/", 1)[-1])
            if path.startswith("/videos/"):
                return self.serve_video(path.rsplit("/", 1)[-1])
            return self.serve_static(path)
        except Exception as error:
            return self.send_json({"error": str(error)}, 400)

    def do_POST(self):
        try:
            data = self.read_json()
            if self.path == "/api/model/start":
                session.start_model()
            elif self.path == "/api/model/stop":
                session.stop_model()
            elif self.path == "/api/preview/start":
                session.start_preview()
            elif self.path == "/api/recording/start":
                session.start_recording()
            elif self.path == "/api/recording/stop":
                session.stop_recording()
            elif self.path == "/api/inference/start":
                session.start_inference(
                    duration=data.get("duration", 20),
                    action_horizon=data.get("action_horizon", 8),
                    target_object=data.get("target_object"),
                )
            elif self.path == "/api/inference/stop-home":
                session.stop_inference(return_home=True)
            elif self.path == "/api/inference/stop":
                session.stop_inference(return_home=False)
            elif self.path == "/api/inference/emergency-stop":
                session.stop_inference(return_home=False)
            elif self.path == "/api/robot/return-home":
                session.return_home()
            elif self.path == "/api/evaluation/result":
                session.mark_result(
                    str(data.get("result", "")), str(data.get("reason", ""))
                )
            else:
                return self.send_json({"error": "없는 API입니다."}, 404)
            return self.send_json({"ok": True})
        except Exception as error:
            session._add_log("error", str(error))
            return self.send_json({"error": str(error)}, 400)

    def stream_camera(self, key):
        if key not in {"front", "wrist"}:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.end_headers()
        try:
            while True:
                jpeg = session.jpeg(key)
                if jpeg:
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                        + jpeg
                        + b"\r\n"
                    )
                    self.wfile.flush()
                time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError):
            return

    def serve_static(self, request_path):
        relative = "index.html" if request_path in {"", "/"} else unquote(request_path).lstrip("/")
        target = STATIC_ROOT.joinpath(relative).resolve()
        if target != STATIC_ROOT and STATIC_ROOT not in target.parents:
            return self.send_error(403)
        if not target.is_file():
            return self.send_error(404)
        body = target.read_bytes()
        self.send_response(200)
        self.send_header(
            "Content-Type",
            mimetypes.guess_type(target.name)[0] or "application/octet-stream",
        )
        self.send_header("Content-Length", str(len(body)))
        self.send_header(
            "Cache-Control", "no-store" if target.name == "index.html" else "max-age=60"
        )
        self.end_headers()
        self.wfile.write(body)

    def serve_video(self, raw_name):
        name = Path(unquote(raw_name)).name
        if name != unquote(raw_name) or not name.endswith(".mp4"):
            return self.send_error(404)
        target = RESULTS_ROOT.joinpath(name)
        if not target.is_file():
            return self.send_error(404)
        size = target.stat().st_size
        range_header = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        if range_header and range_header.startswith("bytes="):
            start_text, end_text = range_header[6:].split("-", 1)
            start = int(start_text or 0)
            end = min(int(end_text) if end_text else size - 1, size - 1)
            status = 206
        length = max(0, end - start + 1)
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        with target.open("rb") as file:
            file.seek(start)
            remaining = length
            while remaining:
                chunk = file.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def log_message(self, _format, *_args):
        return


def main():
    server = ThreadingHTTPServer((HOST, PORT), DashboardHandler)
    session.start_preview()
    stopping = threading.Event()

    def shutdown_handler(_signum, _frame):
        if stopping.is_set():
            return
        stopping.set()
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)
    print(f"JJR 추론 대시보드: http://{HOST}:{PORT}", flush=True)
    print(f"checkpoint: {session.snapshot()['checkpoint_name']}", flush=True)
    try:
        server.serve_forever()
    finally:
        try:
            session.shutdown()
        finally:
            server.server_close()
        print("대시보드 종료 완료", flush=True)


if __name__ == "__main__":
    main()
