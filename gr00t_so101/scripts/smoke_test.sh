#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/path/to/VORA/gr00t_so101"
GR00T_DIR="${WORKSPACE}/src/Isaac-GR00T"
DATASET="/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_clean"
PYTHON="${GR00T_PYTHON:-/path/to/miniconda3/envs/gr00t-so101-n15/bin/python}"
SMOKE_ROOT="$(mktemp -d /tmp/gr00t-so101-smoke.XXXXXX)"

cleanup() {
  rm -rf -- "${SMOKE_ROOT}"
}
trap cleanup EXIT

export PYTHONPATH="${GR00T_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

cd "${GR00T_DIR}"
nice -n 10 "${PYTHON}" scripts/gr00t_finetune.py   --dataset-path "${DATASET}"   --output-dir "${SMOKE_ROOT}"   --base-model-path nvidia/GR00T-N1.5-3B   --data-config so100_dualcam   --embodiment-tag new_embodiment   --num-gpus 1   --batch-size 8   --gradient-accumulation-steps 4   --dataloader-num-workers 4   --dataloader-prefetch-factor 2   --max-steps 20   --save-steps 20   --video-backend torchvision_av   --report-to tensorboard   --no-tune-llm   --no-tune-visual   --tune-projector   --tune-diffusion-model

test -d "${SMOKE_ROOT}/checkpoint-20"
echo "20-step smoke test 통과"
