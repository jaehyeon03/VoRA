#!/usr/bin/env bash
set -euo pipefail

CONDA="/path/to/miniconda3/bin/conda"
SOURCE_ENV="/path/to/miniconda3/envs/JJR1.5"
TARGET_ENV="/path/to/miniconda3/envs/gr00t-so101-n15"
GR00T_DIR="/path/to/VORA/gr00t_so101/src/Isaac-GR00T"
LOCK="/path/to/VORA/gr00t_so101/configs/environment-lock.txt"

[[ -x "${CONDA}" ]] || {
  echo "conda를 찾지 못했습니다: ${CONDA}" >&2
  exit 1
}
[[ -d "${SOURCE_ENV}" ]] || {
  echo "복제할 JJR1.5 환경이 없습니다: ${SOURCE_ENV}" >&2
  exit 1
}
if [[ ! -d "${TARGET_ENV}" ]]; then
  "${CONDA}" create --yes --clone "${SOURCE_ENV}" --prefix "${TARGET_ENV}"
fi

"${TARGET_ENV}/bin/python" -m pip install --no-deps -e "${GR00T_DIR}"
"${TARGET_ENV}/bin/python" -m pip freeze > "${LOCK}"
sed -i "s|^-e .*#egg=gr00t$|-e file://${GR00T_DIR}|" "${LOCK}"
"${TARGET_ENV}/bin/python" -c   "import gr00t, pathlib; expected=pathlib.Path('${GR00T_DIR}/gr00t/__init__.py').resolve(); actual=pathlib.Path(gr00t.__file__).resolve(); assert actual == expected, (actual, expected); print(actual)"
git -C "${GR00T_DIR}" diff --exit-code
echo "GR00T 환경 준비 완료: ${TARGET_ENV}"
