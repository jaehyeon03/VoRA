#!/usr/bin/env bash
set -euo pipefail

GATEWAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${VOICE_PYTHON:-/path/to/miniconda3/envs/JJR/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Python을 찾지 못했습니다: $PYTHON" >&2; exit 1; }
[[ -n "${VOICE_HOST:-}" ]] || { echo "VOICE_HOST에 인증서의 LAN IP를 지정하세요." >&2; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || { echo "ffmpeg를 찾지 못했습니다. ffmpeg를 설치하거나 PATH에 추가하세요." >&2; exit 1; }

cd "$GATEWAY_DIR"
exec "$PYTHON" server.py
