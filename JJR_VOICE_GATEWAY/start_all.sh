#!/usr/bin/env bash
set -euo pipefail

GATEWAY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JJR_PYTHON="${JJR_PYTHON:-/path/to/miniconda3/envs/JJR/bin/python}"
DASHBOARD_DIR="$GATEWAY_DIR/../JJR_INFERENCE_DASHBOARD"
DASHBOARD_PID=""
VOICE_CODE_VALUE="${VOICE_ACCESS_CODE:-}"
if [[ -z "${OPENAI_API_KEY:-}" || ${#VOICE_CODE_VALUE} -lt 12 || -z "${VOICE_HOST:-}" ]]; then
  echo "OPENAI_API_KEY, 12자 이상 VOICE_ACCESS_CODE, VOICE_HOST를 먼저 설정하세요." >&2
  exit 1
fi
if [[ ! -f "${VOICE_TLS_CERT:-$GATEWAY_DIR/certs/server.crt}" || ! -f "${VOICE_TLS_KEY:-$GATEWAY_DIR/certs/server.key}" ]]; then
  echo "HTTPS 인증서를 찾지 못했습니다. ./make_cert.sh <LAN IP>를 먼저 실행하세요." >&2
  exit 1
fi

cleanup() {
  if [[ -n "$DASHBOARD_PID" ]]; then
    kill -INT "$DASHBOARD_PID" 2>/dev/null || true
    wait "$DASHBOARD_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if ! curl -fsS --max-time 2 http://127.0.0.1:8100/api/status >/dev/null 2>&1; then
  echo "추론 대시보드를 시작하는 중입니다..."
  (cd "$DASHBOARD_DIR" && DASHBOARD_HOST=127.0.0.1 DASHBOARD_PORT=8100 exec "$JJR_PYTHON" server.py) &
  DASHBOARD_PID=$!
  for _ in {1..30}; do
    if curl -fsS --max-time 1 http://127.0.0.1:8100/api/status >/dev/null 2>&1; then break; fi
    if ! kill -0 "$DASHBOARD_PID" 2>/dev/null; then
      echo "추론 대시보드 시작에 실패했습니다." >&2
      exit 1
    fi
    sleep 1
  done
fi
curl -fsS --max-time 2 http://127.0.0.1:8100/api/status >/dev/null 2>&1 || {
  echo "추론 대시보드에 연결하지 못했습니다." >&2
  exit 1
}
echo "추론 대시보드 준비 완료. 음성 게이트웨이를 시작합니다..."
"$GATEWAY_DIR/start.sh"
