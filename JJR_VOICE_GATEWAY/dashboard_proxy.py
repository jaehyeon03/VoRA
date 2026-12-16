"""Authenticated forwarding to the existing loopback inference dashboard."""
from __future__ import annotations

import http.client
import re
from pathlib import Path
from urllib.parse import unquote, urlsplit

DASHBOARD_STATIC = Path(__file__).resolve().parent.parent / "JJR_INFERENCE_DASHBOARD" / "static"
GET_ROUTES = {"/api/status", "/api/videos", "/stream/front", "/stream/wrist"}
POST_ROUTES = {
    "/api/model/start", "/api/model/stop", "/api/preview/start",
    "/api/recording/start", "/api/recording/stop", "/api/inference/start",
    "/api/inference/stop-home", "/api/inference/stop", "/api/inference/emergency-stop",
    "/api/robot/return-home", "/api/evaluation/result",
}
CSP = "default-src 'self'; img-src 'self' data:; connect-src 'self'; media-src 'self'; object-src 'none'; frame-ancestors 'none'"


def loopback_address(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname != "127.0.0.1"
            or not parsed.port or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("추론 대시보드는 127.0.0.1의 HTTP 서버여야 합니다.")
    return parsed.hostname, parsed.port


def headers(handler):
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.send_header("Content-Security-Policy", CSP)


def redirect(handler, path):
    handler.send_response(303)
    handler.send_header("Location", path)
    handler.send_header("Content-Length", "0")
    headers(handler)
    handler.end_headers()


def static_file(handler, path, content_type, dashboard_html=False):
    body = path.read_bytes()
    if dashboard_html:
        # Only the two asset URLs change. The actual dashboard JS and camera URLs stay intact.
        body = body.replace(b'href="/styles.css"', b'href="/dashboard/styles.css"')
        body = body.replace(b'src="/app.js"', b'src="/dashboard/app.js"')
    handler.send_response(200)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    headers(handler)
    handler.end_headers()
    handler.wfile.write(body)


def video_path(path):
    if not path.startswith("/videos/"):
        return False
    name = unquote(path[len("/videos/"):])
    return bool(name and name.endswith(".mp4") and not any(c in name for c in ("/", "\\", "\x00", "\r", "\n")))


def forward(handler, path, token, body=None):
    connection = http.client.HTTPConnection(*handler.server.dashboard_address, timeout=15)
    sent_headers = False
    try:
        request_headers = {}
        if body is not None:
            request_headers["Content-Type"] = "application/json"
        byte_range = handler.headers.get("Range", "")
        if video_path(path) and re.fullmatch(r"bytes=(?:\d+-\d*|-\d+)", byte_range):
            request_headers["Range"] = byte_range
        # No browser cookies, API keys, proxy headers, or upstream redirects are forwarded.
        connection.request("GET" if body is None else "POST", path, body=body, headers=request_headers)
        response = connection.getresponse()
        if 300 <= response.status < 400:
            handler.send_json({"error": "추론 서버의 리디렉션은 허용하지 않습니다."}, 502)
            return
        handler.send_response(response.status)
        for name in ("Content-Type", "Content-Length", "Content-Range", "Accept-Ranges"):
            value = response.getheader(name)
            if value is not None:
                handler.send_header(name, value)
        headers(handler)
        handler.end_headers()
        sent_headers = True
        # read1 forwards each available piece of MJPEG/video without buffering the full stream.
        while handler.server.valid_session(token):
            chunk = response.read1(64 * 1024)
            if not chunk:
                break
            handler.wfile.write(chunk)
            handler.wfile.flush()
    except (OSError, http.client.HTTPException):
        if not sent_headers:
            handler.send_json({"error": "추론 대시보드에 연결하지 못했습니다."}, 502)
    finally:
        connection.close()


def handle_get(handler, path):
    gateway_static = Path(__file__).resolve().parent / "static"
    if path in {"/dashboard/login", "/dashboard/login.js"}:
        if path == "/dashboard/login":
            if handler.session() is not None:
                redirect(handler, "/dashboard/")
            else:
                static_file(handler, gateway_static / "dashboard-login.html", "text/html; charset=utf-8")
        else:
            static_file(handler, gateway_static / "dashboard-login.js", "application/javascript; charset=utf-8")
        return True
    if path not in {"/dashboard", "/dashboard/", "/dashboard/styles.css", "/dashboard/app.js"} and path not in GET_ROUTES and not video_path(path):
        return False
    token = handler.session()
    if token is None:
        if path in {"/dashboard", "/dashboard/"}:
            redirect(handler, "/dashboard/login")
        else:
            handler.send_json({"error": "로그인이 필요합니다."}, 401)
        return True
    if path in {"/dashboard", "/dashboard/"}:
        static_file(handler, DASHBOARD_STATIC / "index.html", "text/html; charset=utf-8", dashboard_html=True)
    elif path == "/dashboard/styles.css":
        static_file(handler, DASHBOARD_STATIC / "styles.css", "text/css; charset=utf-8")
    elif path == "/dashboard/app.js":
        static_file(handler, DASHBOARD_STATIC / "app.js", "application/javascript; charset=utf-8")
    else:
        forward(handler, path, token)
    return True


def handle_post(handler, path, token):
    if path not in POST_ROUTES:
        return False
    if handler.headers.get("Content-Type", "").split(";", 1)[0] != "application/json":
        handler.send_json({"error": "JSON 요청이 필요합니다."}, 400)
        return True
    forward(handler, path, token, handler.read_body())
    return True
