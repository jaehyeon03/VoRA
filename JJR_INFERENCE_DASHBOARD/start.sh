#!/usr/bin/env bash
set -euo pipefail

DASHBOARD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/path/to/miniconda3/envs/JJR/bin/python}"
PORT="${DASHBOARD_PORT:-8100}"

[[ -x "${PYTHON}" ]] || { echo "JJR Python을 찾지 못했습니다: ${PYTHON}" >&2; exit 1; }

echo "JJR 추론 대시보드를 시작합니다."
echo "브라우저 주소: http://127.0.0.1:${PORT}"
cd "${DASHBOARD_DIR}"
exec "${PYTHON}" server.py
