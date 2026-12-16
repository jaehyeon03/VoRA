"""Speech transcription, bounded intent routing, and robot API integration."""

from __future__ import annotations

import base64
from array import array
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import wave
from pathlib import Path
from urllib import error, request


TARGETS = {
    "green_grape": ("Green grape", "Pick up the green grape and place it in the bowl."),
    "red_green_watermelon": (
        "Red and green watermelon",
        "Pick up the red and green watermelon and place it in the bowl.",
    ),
    "brown_fish": ("Brown fish", "Pick up the brown fish and place it in the bowl."),
}
POSITIONS = ("left", "center", "right")
ALIASES = {
    "green_grape": (r"포도", r"\bgrapes?\b"),
    "red_green_watermelon": (r"수박", r"\bwatermelons?\b"),
    "brown_fish": (r"붕어빵", r"물고기", r"\bfish\b"),
}
OPENAI_TRANSCRIPTIONS_URL = "https://api.openai.com/v1/audio/transcriptions"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"
MAX_AUDIO_BYTES = 5_000_000
MAX_AUDIO_SECONDS = 12


class VoiceError(Exception):
    """A safe, user-facing failure that must not start the robot."""


def _response_text(payload: dict) -> str:
    if not isinstance(payload, dict) or payload.get("status") != "completed":
        raise VoiceError("AI 응답이 완료되지 않았습니다. 다시 시도해 주세요.")
    for item in payload.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "refusal":
                raise VoiceError("AI가 명령 해석을 거부했습니다. 다시 말씀해 주세요.")
            if part.get("type") == "output_text" and isinstance(part.get("text"), str) and part["text"].strip():
                return part["text"].strip()
    raise VoiceError("AI 응답에서 텍스트를 찾지 못했습니다.")


def audio_to_wav(audio: bytes, mime_type: str) -> bytes:
    """Convert a short Safari recording to 16 kHz mono WAV without retaining it."""
    if not audio or len(audio) > MAX_AUDIO_BYTES:
        raise VoiceError("녹음 파일 크기가 올바르지 않습니다.")
    mime = mime_type.split(";", 1)[0].strip().lower()
    if mime not in {"audio/mp4", "audio/x-m4a", "audio/m4a", "audio/webm", "audio/ogg", "audio/wav", "video/mp4", "video/webm"}:
        raise VoiceError("지원하지 않는 녹음 형식입니다.")
    # Desktop launchers do not activate Conda or load shell PATH settings.
    env_ffmpeg = Path(sys.executable).parent / "ffmpeg"
    ffmpeg = str(env_ffmpeg) if os.access(env_ffmpeg, os.X_OK) else shutil.which("ffmpeg")
    if not ffmpeg:
        raise VoiceError("오디오 변환 프로그램(ffmpeg)을 찾지 못했습니다. 실행 환경을 확인해 주세요.")
    suffix = {"audio/mp4": ".mp4", "audio/x-m4a": ".m4a", "audio/m4a": ".m4a", "audio/webm": ".webm", "audio/ogg": ".ogg", "audio/wav": ".wav", "video/mp4": ".mp4", "video/webm": ".webm"}[mime]
    with tempfile.TemporaryDirectory(prefix="jjr-voice-") as folder:
        source = Path(folder) / ("input" + suffix)
        target = Path(folder) / "voice.wav"
        source.write_bytes(audio)
        try:
            result = subprocess.run(
                [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source), "-vn", "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(target)],
                capture_output=True,
                timeout=15,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise VoiceError("녹음을 변환하지 못했습니다.") from exc
        if result.returncode != 0 or not target.is_file():
            raise VoiceError("녹음 파일을 읽지 못했습니다. 다시 말해 주세요.")
        with wave.open(str(target), "rb") as wav:
            seconds = wav.getnframes() / wav.getframerate()
            samples = array("h")
            samples.frombytes(wav.readframes(wav.getnframes()))
        if not 0.3 <= seconds <= MAX_AUDIO_SECONDS:
            raise VoiceError("0.3초 이상 12초 이하로 말씀해 주세요.")
        if sys.byteorder != "little":
            samples.byteswap()
        rms = math.sqrt(sum(value * value for value in samples) / max(1, len(samples)))
        if rms < 100:
            raise VoiceError("음성이 너무 작거나 무음입니다. 다시 말씀해 주세요.")
        return target.read_bytes()


class OpenAIClient:
    def __init__(self, api_key: str):
        self.api_key = api_key

    def _call(self, url: str, body: bytes, content_type: str) -> dict:
        req = request.Request(
            url,
            data=body,
            headers={"Content-Type": content_type, "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=60) as response:
                data = json.load(response)
        except error.HTTPError as exc:
            if exc.code in (401, 403):
                raise VoiceError("OpenAI API 키 또는 프로젝트 권한을 확인해 주세요.") from exc
            if exc.code == 429:
                raise VoiceError("OpenAI API 사용 한도에 도달했습니다. 잠시 후 다시 시도해 주세요.") from exc
            raise VoiceError(f"OpenAI 서비스 오류({exc.code})가 발생했습니다.") from exc
        except (error.URLError, TimeoutError, ValueError) as exc:
            raise VoiceError("OpenAI 서비스에 연결하지 못했습니다. 다시 시도해 주세요.") from exc
        if not isinstance(data, dict):
            raise VoiceError("AI 응답 형식이 올바르지 않습니다.")
        return data

    def transcribe(self, wav_bytes: bytes) -> str:
        boundary = "jjr-voice-" + uuid.uuid4().hex
        fields = [
            ("model", os.environ.get("OPENAI_TRANSCRIBE_MODEL", "gpt-transcribe")),
            ("prompt", "Short Korean or English robot command about moving a toy. Transcribe only what is spoken."),
            ("languages[]", "ko"), ("languages[]", "en"),
        ]
        fields += [("keywords[]", word) for word in ("포도", "포도 인형", "수박", "붕어빵", "갈색 물고기", "green grape", "red and green watermelon", "brown fish")]
        body = bytearray()
        for name, value in fields:
            body.extend(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode("utf-8"))
        body.extend(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="voice.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode("ascii"))
        body.extend(wav_bytes)
        body.extend(f"\r\n--{boundary}--\r\n".encode("ascii"))
        response = self._call(OPENAI_TRANSCRIPTIONS_URL, bytes(body), f"multipart/form-data; boundary={boundary}")
        output = response.get("text")
        if not isinstance(output, str):
            raise VoiceError("음성을 알아듣지 못했습니다. 다시 말해 주세요.")
        output = output.strip()
        if not output or len(output) > 500:
            raise VoiceError("음성을 알아듣지 못했습니다. 다시 말해 주세요.")
        return output

    def classify(self, transcript: str, front_jpeg: bytes) -> dict:
        schema = {
            "type": "object",
            "properties": {
                "target_object": {"type": "string", "enum": [*TARGETS, "unknown"]},
                "mentioned_targets": {"type": "array", "items": {"type": "string", "enum": list(TARGETS)}},
                "action": {"type": "string", "enum": ["pick_and_place", "other", "unclear"]},
                "destination": {"type": "string", "enum": ["bowl", "unspecified", "other"]},
                "source_position": {"type": "string", "enum": [*POSITIONS, "none"]},
                "visible_targets_left_to_right": {"type": "array", "items": {"type": "string", "enum": list(TARGETS)}},
            },
            "required": ["target_object", "mentioned_targets", "action", "destination", "source_position", "visible_targets_left_to_right"],
            "additionalProperties": False,
        }
        instruction = (
            "Interpret this spoken Korean or English robot request as a whole sentence. "
            "The only supported behavior is pick up ONE of three toys and place it in the bowl. "
            "Aliases: 포도/포도 인형/grape = green_grape; 수박/watermelon = red_green_watermelon; "
            "붕어빵/갈색 물고기/fish = brown_fish. Infer clear new synonyms too. "
            "A bare target noun such as '포도', '붕어빵', or 'watermelon' means pick_and_place with unspecified destination. "
            "For '붕어빵 옮겨줘' or 'move the fish', destination is unspecified and action is pick_and_place; "
            "the application will default the destination to the bowl. "
            "For '붕어빵 그릇에 옮겨줘', destination is bowl. "
            "A position such as '왼쪽' or 'left one' is a SOURCE position; a request to move something TO the left "
            "has destination other. Include every distinct toy mentioned in mentioned_targets, even in negation. "
            "If the request asks for a different behavior, mark action other. "
            "If it specifies a different destination, mark destination other. "
            "If no single toy is clear from the WORDS, use unknown. Do not infer target_object from position or image. "
            "The attached image is the current FRONT camera view. List only clearly recognizable toys among "
            "green_grape, red_green_watermelon, brown_fish in visible_targets_left_to_right, sorted by their "
            "horizontal center from left to right. Ignore the bowl, robot arm and other objects. "
            "If a toy is occluded, uncertain, duplicated, or its order cannot be determined, omit it; "
            "return an empty list if the scene is unclear. Never invent a toy or a physical scene layout."
        )
        payload = {
            "model": os.environ.get("OPENAI_INTENT_MODEL", "gpt-5.6-luna"),
            "instructions": instruction,
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": transcript},
                {"type": "input_image", "image_url": "data:image/jpeg;base64," + base64.b64encode(front_jpeg).decode("ascii")},
            ]}],
            "text": {"format": {"type": "json_schema", "name": "jjr_voice_intent", "schema": schema, "strict": True}},
            "store": False,
        }
        raw = _response_text(self._call(OPENAI_RESPONSES_URL, json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json"))
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise VoiceError("명령을 해석하지 못했습니다. 다시 말해 주세요.") from exc


def explicit_targets(transcript: str) -> set[str]:
    return {
        target
        for target, patterns in ALIASES.items()
        if any(re.search(pattern, transcript, flags=re.IGNORECASE) for pattern in patterns)
    }


def resolve_intent(transcript: str, result: dict) -> str:
    if not isinstance(result, dict):
        raise VoiceError("명령을 해석하지 못했습니다.")
    target = result.get("target_object")
    mentioned = result.get("mentioned_targets")
    action = result.get("action")
    destination = result.get("destination")
    position = result.get("source_position")
    visible = result.get("visible_targets_left_to_right")
    if (target not in (*TARGETS, "unknown") or not isinstance(mentioned, list)
            or any(not isinstance(item, str) or item not in TARGETS for item in mentioned)
            or action not in ("pick_and_place", "other", "unclear")
            or destination not in ("bowl", "unspecified", "other")
            or position not in (*POSITIONS, "none")
            or not isinstance(visible, list)
            or any(not isinstance(item, str) or item not in TARGETS for item in visible)
            or len(set(visible)) != len(visible)):
        raise VoiceError("AI 결과 형식이 올바르지 않습니다.")
    if action != "pick_and_place" or destination == "other":
        raise VoiceError("그릇에 물체 하나를 옮기는 명령만 실행할 수 있습니다.")
    references = set(mentioned) | explicit_targets(transcript)
    if len(references) > 1:
        raise VoiceError("한 번에 한 물체만 말씀해 주세요.")
    if target != "unknown" and references and target not in references:
        raise VoiceError("말씀하신 물체와 해석 결과가 다릅니다. 다시 말해 주세요.")
    if position != "none":
        if len(visible) != len(TARGETS) or set(visible) != set(TARGETS):
            raise VoiceError("카메라에서 세 물체의 위치를 확실히 구분하지 못했습니다. 배치와 조명을 확인해 주세요.")
        positioned_target = visible[POSITIONS.index(position)]
        if target != "unknown" and target != positioned_target:
            raise VoiceError("말씀하신 물체가 지정한 위치의 물체와 다릅니다.")
        if references and positioned_target not in references:
            raise VoiceError("물체 이름과 지정한 위치가 일치하지 않습니다.")
        target = positioned_target
    if target == "unknown":
        raise VoiceError("세 물체 중 하나를 특정하지 못했습니다. 다시 말해 주세요.")
    return target


class RobotClient:
    def __init__(self, base_url: str = "http://127.0.0.1:8100"):
        self.base_url = base_url.rstrip("/")

    def _request(self, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        req = request.Request(
            self.base_url + path,
            data=data,
            headers={"Content-Type": "application/json"} if data is not None else {},
            method="POST" if data is not None else "GET",
        )
        try:
            with request.urlopen(req, timeout=5) as response:
                payload = json.load(response)
        except error.HTTPError as exc:
            try:
                message = json.load(exc).get("error")
            except (ValueError, OSError):
                message = None
            raise VoiceError(message or f"추론 서버 오류({exc.code})") from exc
        except (error.URLError, TimeoutError, ValueError) as exc:
            raise VoiceError("추론 서버에 연결하지 못했습니다.") from exc
        return payload

    def status(self) -> dict:
        return self._request("/api/status")

    def front_image(self) -> bytes:
        try:
            with request.urlopen(self.base_url + "/api/camera/front", timeout=5) as response:
                image = response.read(2_000_001)
                if response.headers.get_content_type() != "image/jpeg" or not image.startswith(b"\xff\xd8") or len(image) > 2_000_000:
                    raise VoiceError("전면 카메라 사진이 올바르지 않습니다.")
                return image
        except error.HTTPError as exc:
            raise VoiceError("전면 카메라의 최신 사진이 없습니다. 카메라 상태를 확인해 주세요.") from exc
        except (error.URLError, TimeoutError, OSError) as exc:
            raise VoiceError("전면 카메라에 연결하지 못했습니다.") from exc

    def start(self, target: str) -> dict:
        return self._request("/api/inference/start", {"duration": 20, "action_horizon": 8, "target_object": target})

    def stop(self, emergency: bool) -> dict:
        return self._request("/api/inference/emergency-stop" if emergency else "/api/inference/stop-home", {})


class VoiceService:
    def __init__(self, openai: OpenAIClient, robot: RobotClient):
        self.openai = openai
        self.robot = robot
        self.lock = threading.RLock()
        self.pending: dict[str, dict] = {}
        self.execution_lock = threading.Lock()
        self.execution_epoch = 0

    def interpret(self, session: str, audio: bytes, mime_type: str) -> dict:
        with self.lock:
            self.pending.pop(session, None)
            epoch = self.execution_epoch
        robot_status = self.robot.status()
        if not robot_status.get("checkpoint_ready"):
            raise VoiceError("학습 체크포인트가 준비되지 않았습니다.")
        status = robot_status.get("inference", {}).get("status")
        if status in {"preparing", "starting", "running", "stopping", "returning"}:
            raise VoiceError("로봇이 동작 중입니다. 종료 후 다시 말씀해 주세요.")
        wav = audio_to_wav(audio, mime_type)
        transcript = self.openai.transcribe(wav)
        front_jpeg = self.robot.front_image()
        intent = self.openai.classify(transcript, front_jpeg)
        with self.lock:
            if epoch != self.execution_epoch:
                raise VoiceError("다른 명령이 먼저 실행되었습니다. 로봇 동작이 끝난 뒤 다시 말씀해 주세요.")
            target = resolve_intent(transcript, intent)
            command_id = uuid.uuid4().hex
            self.pending[session] = {"id": command_id, "target": target, "at": time.monotonic(), "epoch": epoch}
        label, instruction = TARGETS[target]
        return {"command_id": command_id, "transcript": transcript, "target_object": target,
                "target_label": label, "instruction": instruction, "duration": 20}

    def execute(self, session: str, command_id: str) -> dict:
        with self.lock:
            command = self.pending.pop(session, None)
            if command is None or command.get("id") != command_id or time.monotonic() - command["at"] > 30:
                raise VoiceError("명령이 만료됐습니다. 다시 말씀해 주세요.")
            target = command["target"]
        # Reject contention immediately; never queue a visitor's robot command.
        if not self.execution_lock.acquire(blocking=False):
            raise VoiceError("다른 명령을 실행 중입니다. 종료 후 다시 말씀해 주세요.")
        try:
            status = self.robot.status().get("inference", {}).get("status")
            if status in {"preparing", "starting", "running", "stopping", "returning"}:
                raise VoiceError("로봇이 동작 중입니다. 종료 후 다시 말씀해 주세요.")
            with self.lock:
                if command["epoch"] != self.execution_epoch:
                    raise VoiceError("다른 명령이 먼저 실행되었습니다. 다시 말씀해 주세요.")
                self.execution_epoch += 1
                self.pending.clear()
            return self.robot.start(target)
        finally:
            self.execution_lock.release()


def required_settings(*, require_tls: bool = True) -> tuple[str, str, Path, Path]:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    access_code = os.environ.get("VOICE_ACCESS_CODE", "").strip()
    cert = Path(os.environ.get("VOICE_TLS_CERT", Path(__file__).parent / "certs/server.crt"))
    key = Path(os.environ.get("VOICE_TLS_KEY", Path(__file__).parent / "certs/server.key"))
    if not api_key or len(access_code) < 12:
        raise RuntimeError("OPENAI_API_KEY와 12자 이상 VOICE_ACCESS_CODE가 필요합니다.")
    if require_tls and (not cert.is_file() or not key.is_file()):
        raise RuntimeError("OPENAI_API_KEY, 12자 이상 VOICE_ACCESS_CODE, HTTPS 인증서·키가 필요합니다. README를 확인하세요.")
    return api_key, access_code, cert, key
