import argparse
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2


CAMERAS = {
    "hp": (0, "HP Webcam"),
    "logitech": (2, "Logitech C525"),
}


class Camera:
    def __init__(self, index):
        self.capture = cv2.VideoCapture(index, cv2.CAP_V4L2)
        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.capture.set(cv2.CAP_PROP_FPS, 30)
        self.frame = None
        self.lock = threading.Lock()
        self.running = self.capture.isOpened()
        if self.running:
            threading.Thread(target=self._read_frames, daemon=True).start()

    def _read_frames(self):
        while self.running:
            success, frame = self.capture.read()
            if success:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.05)

    def jpeg(self):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            return None
        success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return encoded.tobytes() if success else None

    def close(self):
        self.running = False
        self.capture.release()


cameras = {}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/":
            cards = "".join(
                f'<section><h2>{label}</h2><img src="/stream/{key}" alt="{label}"></section>'
                for key, (_, label) in CAMERAS.items()
                if cameras[key].running
            )
            body = f"""<!doctype html>
<html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SO-101 카메라</title><style>
body{{margin:0;background:#111;color:#fff;font-family:sans-serif;text-align:center}}
main{{display:flex;flex-wrap:wrap;justify-content:center;gap:12px;padding:12px}}
section{{flex:1 1 520px;max-width:720px}} h1,h2{{margin:10px}}
img{{display:block;width:100%;height:auto;border-radius:10px;background:#222}}
</style></head><body><h1>SO-101 실시간 카메라</h1><main>{cards}</main></body></html>"""
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body.encode())))
            self.end_headers()
            self.wfile.write(body.encode())
            return

        if self.path.startswith("/stream/"):
            key = self.path.rsplit("/", 1)[-1]
            camera = cameras.get(key)
            if camera is None or not camera.running:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    jpeg = camera.jpeg()
                    if jpeg is None:
                        time.sleep(0.03)
                        continue
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    time.sleep(1 / 20)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return

        self.send_error(404)

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description="아이패드용 실시간 카메라 스트림")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    for key, (index, label) in CAMERAS.items():
        cameras[key] = Camera(index)
        status = "정상" if cameras[key].running else "실패"
        print(f"[{status}] {label} (/dev/video{index})", flush=True)

    if not any(camera.running for camera in cameras.values()):
        raise RuntimeError("열 수 있는 카메라가 없습니다.")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    signal.signal(signal.SIGTERM, lambda *_: server.shutdown())
    print(f"카메라 미리보기: http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        for camera in cameras.values():
            camera.close()


if __name__ == "__main__":
    main()
