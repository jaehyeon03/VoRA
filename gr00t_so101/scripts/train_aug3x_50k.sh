#!/usr/bin/env bash
set -euo pipefail

WORKSPACE="/path/to/VORA/gr00t_so101"
GR00T_DIR="${WORKSPACE}/src/Isaac-GR00T"
DATASET="/path/to/datasets/so101_toy_to_bowl_gr00t_n15_v2_preopen50_aug3x"
OUTPUT="${WORKSPACE}/runs/preopen50_aug3x_b8_ga4_50k"
PYTHON="${GR00T_PYTHON:-/path/to/miniconda3/envs/gr00t-so101-n15/bin/python}"

[[ -x "${PYTHON}" ]] || {
  echo "GR00T Python을 찾지 못했습니다: ${PYTHON}" >&2
  exit 1
}
[[ -d "${DATASET}" ]] || {
  echo "3배 증강 데이터셋이 없습니다: ${DATASET}" >&2
  exit 1
}
[[ "$(git -C "${GR00T_DIR}" rev-parse HEAD)" == "4af2b622892f7dcb5aae5a3fb70bcb02dc217b96" ]] || {
  echo "Isaac-GR00T 커밋이 n1.5-release와 다릅니다." >&2
  exit 1
}
[[ -z "$(git -C "${GR00T_DIR}" status --porcelain)" ]] || {
  echo "Isaac-GR00T 소스에 수정 사항이 있습니다." >&2
  exit 1
}
if [[ -e "${OUTPUT}/checkpoint-50000" ]]; then
  echo "checkpoint-50000이 이미 존재합니다: ${OUTPUT}" >&2
  exit 1
fi

mkdir -p "${OUTPUT}"
{
  echo "started_at=$(date --iso-8601=seconds)"
  echo "git_commit=$(git -C "${GR00T_DIR}" rev-parse HEAD)"
  echo "dataset=${DATASET}"
  echo "dataset_episodes=150"
  echo "dataset_frames=39924"
  echo "augmentation_factor=3"
  echo "batch_size=8"
  echo "gradient_accumulation_steps=4"
  echo "effective_batch_size=32"
  echo "dataloader_num_workers=4"
  echo "dataloader_prefetch_factor=2"
  echo "cpu_nice=10"
  echo "oom_score_adj=500"
  echo "max_steps=50000"
  echo "save_steps=50000"
} > "${OUTPUT}/run_manifest.txt"

export PYTHONPATH="${GR00T_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export PYTHONWARNINGS="ignore:The video decoding and encoding capabilities of torchvision are deprecated"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
if [[ -w /proc/self/oom_score_adj ]]; then
  echo 500 > /proc/self/oom_score_adj
fi

cd "${GR00T_DIR}"
nice -n 10 "${PYTHON}" scripts/gr00t_finetune.py \
  --dataset-path "${DATASET}" \
  --output-dir "${OUTPUT}" \
  --base-model-path nvidia/GR00T-N1.5-3B \
  --data-config so100_dualcam \
  --embodiment-tag new_embodiment \
  --num-gpus 1 \
  --batch-size 8 \
  --gradient-accumulation-steps 4 \
  --dataloader-num-workers 4 \
  --dataloader-prefetch-factor 2 \
  --max-steps 50000 \
  --save-steps 50000 \
  --video-backend torchvision_av \
  --report-to tensorboard \
  --no-tune-llm \
  --no-tune-visual \
  --tune-projector \
  --tune-diffusion-model \
  2>&1 | tee "${OUTPUT}/train.log"

"${PYTHON}" "${WORKSPACE}/scripts/finalize_run.py" "${OUTPUT}"
echo "완료: ${OUTPUT}/checkpoint-50000"
