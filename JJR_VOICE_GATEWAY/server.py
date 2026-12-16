"""HTTPS-only iPad voice gateway. The robot dashboard stays on loopback."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import ssl
import signal
import re
import threading
import time
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from voice_core import OpenAIClient, RobotClient, VoiceError, VoiceService, MAX_AUDIO_BYTES, required_settings
from dashboard_proxy import handle_get as dashboard_get, handle_post as dashboard_post, loopback_address


STATIC = Path(__file__).parent / "static"
SESSION_SECONDS = 24 * 60 * 60
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8"}


class Gateway(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, handler, service: VoiceService, access_code: str, public_origin: str | None = None, dashboard_url: str = "http://127.0.0.1:8100", qr_token: str | None = None):
        self.dashboard_address = loopback_address(dashboard_url)
        super().__init__(address, handler)
        self.service = service
        self.access_code = access_code
        self.public_origin = public_origin
        self.qr_token = qr_token
        self.sessions: dict[str, float] = {}
        self.failed_logins: dict[str, list[float]] = {}
        self.lock = threading.RLock()

    def create_session(self, ip: str, code: str) -> str:
        with self.lock:
            now = time.monotonic()
            failures = [value for value in self.failed_logins.get(ip, []) if now - value < 60]
            if len(failures) >= 5:
                raise VoiceError("로그인을 잠시 후 다시 시도해 주세요.")
            if not hmac.compare_digest(code.encode("utf-8"), self.access_code.encode("utf-8")):
                failures.append(now)
                self.failed_logins[ip] = failures
                raise VoiceError("접속 암호가 올바르지 않습니다.")
            self.failed_logins.pop(ip, None)
            token = secrets.token_urlsafe(32)
            self.sessions[token] = now + SESSION_SECONDS
            return token

    def valid_session(self, token: str) -> bool:
        with self.lock:
            expiry = self.sessions.get(token, 0)
            if expiry <= time.monotonic():
                self.sessions.pop(token, None)
                return False
            self.sessions[token] = time.monotonic() + SESSION_SECONDS
            return True

    def create_qr_session(self, token: str) -> str:
        with self.lock:
            if not self.qr_token or not hmac.compare_digest(token.encode('utf-8'), self.qr_token.encode('utf-8')):
                raise VoiceError("사용할 수 없는 QR입니다. 운영자의 현재 QR을 다시 스캔해 주세요.")
            session = secrets.token_urlsafe(32)
            self.sessions[session] = time.monotonic() + SESSION_SECONDS
            return session


class Handler(BaseHTTPRequestHandler):
    server: Gateway

    def send_json(self, payload: dict, status: int = 200, cookie: str | None = None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; connect-src 'self'; media-src 'self'; object-src 'none'; frame-ancestors 'none'")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(body)

    def read_body(self, max_bytes: int = 1024 * 1024) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "-1"))
        except ValueError as exc:
            raise VoiceError("잘못된 요청 길이입니다.") from exc
        if not 0 <= length <= max_bytes:
            raise VoiceError("요청 크기가 허용 범위를 벗어났습니다.")
        return self.rfile.read(length)

    def read_json(self) -> dict:
        try:
            payload = json.loads(self.read_body())
        except (ValueError, UnicodeDecodeError) as exc:
            raise VoiceError("올바른 JSON 요청이 아닙니다.") from exc
        if not isinstance(payload, dict):
            raise VoiceError("올바른 JSON 요청이 아닙니다.")
        return payload

    def session(self) -> str | None:
        jar = cookies.SimpleCookie()
        try:
            jar.load(self.headers.get("Cookie", ""))
            token = jar["jjr_voice"].value if "jjr_voice" in jar else ""
        except cookies.CookieError:
            token = ""
        return token if self.server.valid_session(token) else None

    def check_origin(self):
        expected = self.server.public_origin or "https://" + self.headers.get("Host", "")
        if self.headers.get("Origin") != expected:
            raise VoiceError("다른 출처에서 보낸 요청은 허용하지 않습니다.")

    def do_GET(self):
        path = urlparse(self.path).path
        try:
            if dashboard_get(self, path):
                return
            if path == "/api/auth":
                return self.send_json({"authenticated": self.session() is not None})
            if path == "/api/voice/status":
                if self.session() is None:
                    return self.send_json({"error": "로그인이 필요합니다."}, 401)
                status = self.server.service.robot.status()
                return self.send_json({"model": status.get("model"), "inference": status.get("inference"),
                                       "checkpoint_ready": status.get("checkpoint_ready")})
            file_name = "index.html" if path == "/" else path.lstrip("/")
            if file_name not in {"index.html", "app.js", "styles.css"}:
                return self.send_error(404)
            file_path = STATIC / file_name
            body = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", CONTENT_TYPES[file_path.suffix])
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; img-src 'self' data:; connect-src 'self'; media-src 'self'; object-src 'none'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)
        except VoiceError as exc:
            self.send_json({"error": str(exc)}, 503)
        except OSError:
            self.send_json({"error": "페이지를 읽지 못했습니다."}, 500)

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            self.check_origin()
            if path == "/api/qr-login":
                qr_token = self.read_json().get("token", "")
                if not isinstance(qr_token, str):
                    raise VoiceError("올바른 QR 접속 정보가 아닙니다.")
                token = self.server.create_qr_session(qr_token)
                cookie = f"jjr_voice={token}; Path=/; Max-Age={SESSION_SECONDS}; Secure; HttpOnly; SameSite=Strict"
                return self.send_json({"ok": True}, cookie=cookie)
            if path == "/api/login":
                code = self.read_json().get("code", "")
                if not isinstance(code, str):
                    raise VoiceError("접속 암호가 올바르지 않습니다.")
                token = self.server.create_session(self.client_address[0], code)
                cookie = f"jjr_voice={token}; Path=/; Max-Age={SESSION_SECONDS}; Secure; HttpOnly; SameSite=Strict"
                return self.send_json({"ok": True}, cookie=cookie)
            session = self.session()
            if session is None:
                return self.send_json({"error": "로그인이 필요합니다."}, 401)
            if dashboard_post(self, path, session):
                return
            if path == "/api/voice/interpret":
                if self.headers.get("Content-Type", "").split(";", 1)[0] != "application/octet-stream":
                    raise VoiceError("녹음 파일 형식이 올바르지 않습니다.")
                audio = self.read_body(MAX_AUDIO_BYTES)
                result = self.server.service.interpret(session, audio, self.headers.get("X-Audio-Mime", ""))
                return self.send_json(result)
            if path == "/api/voice/execute":
                command_id = self.read_json().get("command_id", "")
                if not isinstance(command_id, str):
                    raise VoiceError("명령 ID가 올바르지 않습니다.")
                result = self.server.service.execute(session, command_id)
                return self.send_json(result)
            if path == "/api/voice/stop-home":
                self.read_json()
                return self.send_json(self.server.service.robot.stop(False))
            if path == "/api/voice/emergency-stop":
                self.read_json()
                return self.send_json(self.server.service.robot.stop(True))
            return self.send_json({"error": "없는 API입니다."}, 404)
        except VoiceError as exc:
            self.send_json({"error": str(exc)}, 400)
        except Exception:
            self.send_json({"error": "요청 처리 중 오류가 발생했습니다."}, 500)

    def log_message(self, format, *args):
        if not self.path.startswith(("/api/voice/status", "/api/status", "/stream/")):
            super().log_message(format, *args)


def main():
    transport = os.environ.get("VOICE_TRANSPORT", "tls")
    if transport not in {"tls", "tunnel"}:
        raise RuntimeError("지원하지 않는 VOICE_TRANSPORT입니다.")
    tunnel = transport == "tunnel"
    api_key, access_code, cert, key = required_settings(require_tls=not tunnel)
    host = os.environ.get("VOICE_HOST", "").strip()
    public_origin = os.environ.get("VOICE_PUBLIC_ORIGIN", "").strip() if tunnel else None
    if tunnel:
        if host != "127.0.0.1" or not re.fullmatch(r"https://[a-z0-9-]+\.trycloudflare\.com", public_origin or ""):
            raise RuntimeError("터널 모드는 로컬 주소와 유효한 HTTPS 터널 주소가 필요합니다.")
    elif not host or host in {"0.0.0.0", "127.0.0.1", "localhost"}:
        raise RuntimeError("VOICE_HOST에 인증서와 일치하는 이 컴퓨터의 LAN IP를 지정하세요.")
    port = int(os.environ.get("VOICE_PORT", "8443"))
    robot_url = os.environ.get("INFERENCE_URL", "http://127.0.0.1:8100")
    if not robot_url.startswith("http://127.0.0.1:"):
        raise RuntimeError("INFERENCE_URL은 로컬 추론 서버 주소여야 합니다.")
    server = Gateway((host, port), Handler, VoiceService(OpenAIClient(api_key), RobotClient(robot_url)), access_code, public_origin, robot_url,
                     qr_token=os.environ.get("VOICE_QR_TOKEN") or None)
    if not tunnel:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(cert, key)
        server.socket = context.wrap_socket(server.socket, server_side=True)
    print(f"아이패드 음성 게이트웨이: {public_origin or f'https://{host}:{port}'}", flush=True)
    stopping = threading.Event()
    def stop_server(_signum, _frame):
        if not stopping.is_set():
            stopping.set()
            threading.Thread(target=server.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, stop_server)
    signal.signal(signal.SIGINT, stop_server)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
