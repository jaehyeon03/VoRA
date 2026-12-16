#!/usr/bin/env bash
set -euo pipefail

OUTPUT="/path/to/VORA/gr00t_so101/runs/baseline_b8_ga4_10k"
TENSORBOARD="${TENSORBOARD:-/path/to/miniconda3/envs/gr00t-so101-n15/bin/tensorboard}"
PORT="${PORT:-6006}"

[[ -x "${TENSORBOARD}" ]] || {
  echo "TensorBoard를 찾지 못했습니다: ${TENSORBOARD}" >&2
  exit 1
}

mkdir -p "${OUTPUT}/runs"
echo "학습 대시보드: http://127.0.0.1:${PORT}"
exec "${TENSORBOARD}" --logdir "${OUTPUT}/runs"   --host 127.0.0.1 --port "${PORT}"
