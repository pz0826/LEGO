#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONDA_BIN="${CONDA_EXE:-$(command -v conda || true)}"
ENV_NAME="${LEGO_ENV_NAME:-lego}"
CLONE_ENV="${LEGO_CLONE_ENV:-}"

cd "${REPO_ROOT}"

if [[ -z "${CONDA_BIN}" ]]; then
    echo "Conda was not found. Activate Conda or set CONDA_EXE." >&2
    exit 1
fi

if [[ -n "${CLONE_ENV}" ]]; then
    echo "Creating ${ENV_NAME} from local environment ${CLONE_ENV}."
    echo "This is a local validation fallback; release installs use environment.yml."
    "${CONDA_BIN}" create --yes --name "${ENV_NAME}" --clone "${CLONE_ENV}"
    "${CONDA_BIN}" run --name "${ENV_NAME}" python -m pip install \
        --requirement "${REPO_ROOT}/requirements.txt"
else
    "${CONDA_BIN}" env create --solver libmamba --name "${ENV_NAME}" --file "${REPO_ROOT}/environment.yml"
fi
"${CONDA_BIN}" run --name "${ENV_NAME}" python -m pip install -e "${REPO_ROOT}/third_party/mast3r/asmk"
pushd "${REPO_ROOT}/third_party/mast3r/dust3r/croco/models/curope" >/dev/null
MAX_JOBS="${MAX_JOBS:-8}" "${CONDA_BIN}" run --name "${ENV_NAME}" \
    python setup.py build_ext --inplace
popd >/dev/null
MAX_JOBS="${MAX_JOBS:-8}" "${CONDA_BIN}" run --name "${ENV_NAME}" python -m pip install --no-build-isolation -e "${REPO_ROOT}/third_party/gsplat"
"${CONDA_BIN}" run --name "${ENV_NAME}" python -m pip install --no-deps -e "${REPO_ROOT}/third_party/segment_anything"
"${CONDA_BIN}" run --name "${ENV_NAME}" python -m pip install --no-build-isolation --no-deps -e "${REPO_ROOT}"
"${CONDA_BIN}" run --name "${ENV_NAME}" python -m pip check
