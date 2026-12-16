#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/path/to/VORA/gr00t_so101"
PYTHON="${GR00T_PYTHON:-/path/to/miniconda3/envs/gr00t-so101-n15/bin/python}"
SOURCE="/path/to/datasets/pick_to_bowl/success"
OUTPUT="/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_clean"
GR00T_DIR="${WORKSPACE}/src/Isaac-GR00T"

[[ -x "${PYTHON}" ]] || {
  echo "GR00T Python을 찾지 못했습니다: ${PYTHON}" >&2
  exit 1
}
[[ ! -e "${OUTPUT}" ]] || {
  echo "출력 데이터셋이 이미 존재합니다: ${OUTPUT}" >&2
  exit 1
}

"${PYTHON}" "${WORKSPACE}/scripts/convert_success100.py"   --source "${SOURCE}"   --output "${OUTPUT}"   --modality "${WORKSPACE}/configs/so101_dualcam__modality.json"

PYTHONPATH="${GR00T_DIR}" "${PYTHON}"   "${WORKSPACE}/scripts/validate_dataset.py" --dataset "${OUTPUT}"
