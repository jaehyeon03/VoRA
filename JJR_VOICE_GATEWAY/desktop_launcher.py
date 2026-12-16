#!/usr/bin/env python3
"""Desktop launcher; credentials live only in the gateway process environment."""
from __future__ import annotations

import fcntl
import html
import json
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from urllib import request, error
from urllib.parse import urlparse

import psutil
from mobile_qr import create_mobile_qr

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT.parent / "JJR_INFERENCE_DASHBOARD"
PYTHON = Path("/path/to/miniconda3/envs/JJR/bin/python")
DASHBOARD_URL = "http://127.0.0.1:8100"
CLOUDFLARED = Path("/path/to/local/bin/cloudflared")


class Cancelled(Exception):
    pass


def dialog(*args):
    return subprocess.run(["zenity", *args], capture_output=True, text=True)


def credentials():
    while True:
        result = dialog("--forms", "--title=JJR 음성 게이트웨이 시작", "--width=540",
                        "--text=API 키와 사이트 비밀번호를 입력하세요.\n연구실 밖에서도 인터넷에 연결하면 사용할 수 있습니다.\nWi-Fi 이름이나 IP 주소 입력은 필요 없습니다.\n입력값은 파일에 저장하지 않습니다.",
                        "--add-password=OpenAI API 키", "--add-password=사이트 비밀번호 (12자 이상)",
                        "--separator=\x1f", "--ok-label=시작", "--cancel-label=취소")
        if result.returncode != 0:
            raise Cancelled()
        values = result.stdout.rstrip("\n").split("\x1f")
        if len(values) == 2 and values[0].strip() and len(values[1].strip()) >= 12:
            return values[0].strip(), values[1].strip()
        dialog("--error", "--text=API 키와 12자 이상의 사이트 비밀번호를 입력하세요.")


def api(url, body=None, timeout=3):
    data = None if body is None else json.dumps(body).encode()
    req = request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def dashboard_status():
    state = api(DASHBOARD_URL + "/api/status")
    expected = str(ROOT.parent / "gr00t_so101/runs/named_objects_432_b8_ga4_30k/checkpoint-30000")
    if state.get("checkpoint") != expected:
        raise RuntimeError("8100 포트에서 다른 서버가 응답합니다. 기존 서버를 확인하세요.")
    return state


def clean_environment():
    env = os.environ.copy()
    for key in ("OPENAI_API_KEY", "GEMINI_API_KEY", "VOICE_ACCESS_CODE", "VOICE_PUBLIC_ORIGIN",
                "VOICE_TRANSPORT", "VOICE_TLS_CERT", "VOICE_TLS_KEY", "VOICE_HOST", "VOICE_PORT", "VOICE_QR_TOKEN"):
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PATH"] = str(PYTHON.parent) + os.pathsep + env.get("PATH", os.defpath)
    return env


def stop_process(process):
    if process is None or process.poll() is not None:
        return
    # Signal the owned supervisor, allowing its normal robot/model cleanup.
    try:
        process.terminate()
        process.wait(timeout=35)
    except ProcessLookupError:
        pass
    except subprocess.TimeoutExpired:
        # Do not SIGKILL a controller that might still be releasing hardware.
        return "서버 종료가 지연됩니다. 추론 대시보드에서 상태를 확인하세요."
    except OSError:
        return "서버 종료 요청에 실패했습니다. 실행 중인 서버 상태를 확인하세요."


def find_dashboard_process():
    """Identify only this user's dashboard script listening on the configured port."""
    expected_script = (DASHBOARD / "server.py").resolve()
    port = urlparse(DASHBOARD_URL).port
    for process in psutil.process_iter(['uids', 'cmdline', 'cwd']):
        try:
            info = process.info
            if info['uids'].real != os.getuid() or not info['cwd']:
                continue
            scripts = [Path(arg) for arg in (info['cmdline'] or [])[1:] if arg.endswith('.py')]
            if not any((path if path.is_absolute() else Path(info['cwd']) / path).resolve() == expected_script for path in scripts):
                continue
            if any(conn.status == psutil.CONN_LISTEN and conn.laddr.port == port
                   and conn.laddr.ip in {'127.0.0.1', '0.0.0.0'}
                   for conn in process.net_connections(kind='tcp')):
                return process
        except (psutil.Error, OSError):
            continue
    raise RuntimeError("기존 추론 대시보드의 종료 대상을 확인하지 못했습니다. 대시보드를 종료한 뒤 다시 실행하세요.")


def stop_existing_dashboard(process):
    try:
        # psutil checks process identity to avoid signalling a reused PID.
        process.terminate()
        process.wait(timeout=35)
    except psutil.NoSuchProcess:
        pass
    except psutil.TimeoutExpired:
        return "추론 대시보드가 종료 정리 중입니다. 종료가 지연되면 대시보드 상태를 확인하세요."
    except psutil.Error:
        return "추론 대시보드를 종료하지 못했습니다. 대시보드를 실행한 터미널에서 종료하세요."


class Launcher:
    def __init__(self):
        self.dashboard = self.gateway = self.tunnel = self.progress = None
        self.progress_text = ""
        self.reused_dashboard = None
        self.qr_token = secrets.token_urlsafe(32)

    def check(self, message=None):
        if self.progress is not None and self.progress.poll() is not None:
            raise Cancelled()
        if message and self.progress is not None and message != self.progress_text:
            self.progress_text = message
            try:
                self.progress.stdin.write("# " + message + "\n")
                self.progress.stdin.flush()
            except BrokenPipeError:
                raise Cancelled()
        for process, name in [(self.dashboard, "추론 대시보드"), (self.gateway, "음성 게이트웨이"), (self.tunnel, "HTTPS 연결")]:
            if process is not None and process.poll() is not None:
                raise RuntimeError(f"{name} 실행이 중단되었습니다. 장치·인터넷 연결 또는 포트 사용 상태를 확인하세요.")
        if self.reused_dashboard is not None and not self.reused_dashboard.is_running():
            raise RuntimeError("추론 대시보드가 종료되었습니다.")

    def start_dashboard(self, logs):
        try:
            dashboard_status()
            self.reused_dashboard = find_dashboard_process()
            return
        except (error.URLError, TimeoutError, ConnectionError):
            pass
        env = clean_environment()
        env.update(DASHBOARD_HOST="127.0.0.1", DASHBOARD_PORT="8100")
        self.dashboard = subprocess.Popen([str(PYTHON), "-B", "server.py"], cwd=DASHBOARD,
                                         env=env, stdin=subprocess.DEVNULL,
                                         stdout=logs, stderr=subprocess.STDOUT, start_new_session=True)
        for _ in range(80):
            self.check("추론 대시보드를 시작하고 있습니다…")
            try:
                dashboard_status()
                return
            except (error.URLError, TimeoutError, ConnectionError):
                time.sleep(.25)
        raise RuntimeError("추론 대시보드가 응답하지 않습니다.")

    def start_tunnel(self, port):
        self.tunnel = subprocess.Popen(
            [str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--protocol", "http2",
             "--url", f"http://127.0.0.1:{port}"], env=clean_environment(),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, start_new_session=True)
        urls = queue.Queue()

        def read_output():
            for line in self.tunnel.stdout:
                match = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
                if match:
                    urls.put(match.group())

        threading.Thread(target=read_output, daemon=True).start()
        for _ in range(240):
            self.check("인증서 설치가 필요 없는 iPad 접속 주소를 만들고 있습니다…")
            try:
                return urls.get(timeout=.25)
            except queue.Empty:
                pass
        raise RuntimeError("HTTPS 주소를 만들지 못했습니다. 인터넷 연결, Wi-Fi 로그인 완료 여부와 현재 네트워크의 터널 연결 허용 여부를 확인하세요.")

    def start_gateway(self, port, origin, key, code, logs):
        env = clean_environment()
        env.update(OPENAI_API_KEY=key, VOICE_ACCESS_CODE=code, VOICE_TRANSPORT="tunnel",
                   VOICE_HOST="127.0.0.1", VOICE_PORT=str(port), VOICE_PUBLIC_ORIGIN=origin,
                   VOICE_QR_TOKEN=self.qr_token,
                   INFERENCE_URL=DASHBOARD_URL)
        self.gateway = subprocess.Popen([str(PYTHON), "-B", "server.py"], cwd=ROOT, env=env,
                                       stdin=subprocess.DEVNULL, stdout=logs, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        for _ in range(80):
            self.check("음성 게이트웨이를 시작하고 있습니다…")
            try:
                state = api(f"http://127.0.0.1:{port}/api/auth")
                if state.get("authenticated") is False:
                    return
            except (error.URLError, TimeoutError, ConnectionError):
                pass
            time.sleep(.25)
        raise RuntimeError("음성 게이트웨이가 응답하지 않습니다.")

    def run(self):
        key, code = credentials()
        with tempfile.TemporaryDirectory(prefix="jjr-launch-") as folder:
            with open(Path(folder) / "services.log", "wb") as logs:
                self.progress = subprocess.Popen(
                    ["zenity", "--progress", "--pulsate", "--title=JJR 시작 중", "--width=540",
                     "--text=서버를 준비합니다…", "--cancel-label=취소"],
                    stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, text=True)
                self.start_dashboard(logs)
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                origin = self.start_tunnel(port)
                self.start_gateway(port, origin, key, code, logs)
                key = code = None
                # New Quick Tunnel DNS records can take a while to propagate.
                deadline = time.monotonic() + 120
                while time.monotonic() < deadline:
                    self.check("iPad용 HTTPS 주소가 연결되기를 기다리고 있습니다…")
                    try:
                        if api(origin + "/api/auth", timeout=3).get("authenticated") is False:
                            break
                    except (error.URLError, TimeoutError, ConnectionError, ValueError):
                        pass
                    time.sleep(2)
                else:
                    raise RuntimeError("외부 HTTPS 주소에 접속하지 못했습니다. 인터넷 연결을 확인한 뒤 다시 실행하세요.")
                self.check("모델을 준비하고 있습니다. 준비가 끝나면 접속 창이 열립니다…")
                state = dashboard_status()
                if state["model"]["status"] not in {"ready", "loading"}:
                    api(DASHBOARD_URL + "/api/model/start", {})
                for _ in range(600):
                    self.check()
                    state = dashboard_status()
                    if state["model"]["status"] == "ready":
                        break
                    if state["model"]["status"] in {"error", "stopped"}:
                        raise RuntimeError("GR00T 모델 준비에 실패했습니다. 추론 대시보드의 상태를 확인하세요.")
                    time.sleep(.5)
                else:
                    raise RuntimeError("모델 준비 시간이 초과되었습니다.")
                stop_process(self.progress)
                self.progress = None
                qr_page = create_mobile_qr(origin, Path.home() / 'Desktop' / 'JJR_모바일_QR', self.qr_token)
                for url in [DASHBOARD_URL, origin]:
                    subprocess.Popen(["xdg-open", url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                text = ("<b>음성 게이트웨이와 추론 대시보드가 준비됐습니다.</b>\n\n"
                        "휴대폰·iPad에서 아래 주소를 열고 사이트 비밀번호를 입력하세요.\n"
                        f'<a href="{origin}">{origin}</a>\n\n'
                        f'<a href="{qr_page.as_uri()}">전시용 모바일 QR 보기 · 이미지 저장</a>\n'
                        "QR 스캔은 비밀번호 입력 없이 바로 접속합니다.\n"
                        "바탕화면 JJR_모바일_QR 폴더에도 저장됩니다.\n"
                        "서버를 다시 실행하면 QR도 새것으로 교체하세요.\n\n"
                        "맥북·다른 컴퓨터에서 추론 대시보드 열기:\n"
                        f'<a href="{origin}/dashboard/">{origin}/dashboard/</a>\n'
                        "같은 사이트 비밀번호로 로그인합니다.\n\n"
                        "연구실·집·외부 Wi-Fi에서 인터넷이 연결되면 사용할 수 있습니다.\n"
                        "컴퓨터와 iPad가 서로 다른 Wi-Fi에 있어도 접속됩니다.\n\n"
                        "이 창을 열어 두세요. 실행할 때마다 iPad 주소가 바뀝니다.\n"
                        "종료 버튼을 누르거나 이 창을 닫으면 게이트웨이와\n"
                        "추론 대시보드가 함께 종료됩니다.\n"
                        "별도로 켜져 있던 추론 대시보드도 함께 종료됩니다.")
                window = subprocess.Popen(["zenity", "--info", "--title=JJR 게이트웨이 실행 중",
                                           "--width=620", "--text=" + text, "--ok-label=전체 종료"],
                                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                try:
                    while window.poll() is None:
                        self.check()
                        time.sleep(.5)
                finally:
                    stop_process(window)

    def close(self):
        warnings = []
        # Finish every shutdown request before showing any blocking dialog.
        for process in [self.progress, self.tunnel, self.gateway, self.dashboard]:
            warning = stop_process(process)
            if warning:
                warnings.append(warning)
        if self.reused_dashboard is not None:
            warning = stop_existing_dashboard(self.reused_dashboard)
            if warning:
                warnings.append(warning)
            else:
                self.reused_dashboard = None
        return warnings


def main():
    if not shutil.which("zenity") or not PYTHON.is_file() or not CLOUDFLARED.is_file():
        dialog("--error", "--text=실행에 필요한 zenity, JJR Python 또는 cloudflared가 없습니다.")
        return
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    lock_dir = runtime if runtime.is_dir() else Path.home() / ".cache" / "jjr-gateway"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / "jjr-gateway.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            dialog("--info", "--text=게이트웨이 실행 창이 이미 열려 있습니다.")
            return
        launcher = Launcher()
        def cancel(_signum, _frame):
            raise Cancelled()
        signal.signal(signal.SIGTERM, cancel)
        signal.signal(signal.SIGINT, cancel)
        message = None
        try:
            launcher.run()
        except Cancelled:
            pass
        except Exception as exc:
            # Do not include environment values or subprocess output in dialogs.
            message = str(exc) if isinstance(exc, RuntimeError) else "실행 중 오류가 발생했습니다. 네트워크와 장치 상태를 확인하세요."
        finally:
            # Repeated close/interrupt requests must not interrupt cleanup.
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            warnings = launcher.close()
        if message:
            dialog("--error", "--title=JJR 실행 오류", "--text=" + html.escape(message))
        if warnings:
            dialog("--warning", "--title=JJR 종료 확인", "--text=" + html.escape("\n".join(dict.fromkeys(warnings))))


if __name__ == "__main__":
    main()
