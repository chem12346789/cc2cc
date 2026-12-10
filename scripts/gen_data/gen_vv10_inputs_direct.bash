#!/bin/bash
#SBATCH --array=0-2%3
#SBATCH --cpus-per-task=24

set -eo pipefail

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${DIRECT_RUN_LOG_METADATA:-}" ]]; then
    SCRIPT_DIR="${SLURM_SUBMIT_DIR:?Submit from the repository root}/scripts"
else
    SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
fi
source "${SCRIPT_DIR}/__lib__/runtime.sh"
cd -- "${REPO_ROOT}"

export DFT2CC_DATA_DIR="${DFT2CC_DATA_DIR:-grids_dft}"
export NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-${NUMBER_OF_THREADS:-1}}"
export OMP_NUM_THREADS="${NUMBER_OF_THREADS}"
export MKL_NUM_THREADS="${NUMBER_OF_THREADS}"
export OPENBLAS_NUM_THREADS="${NUMBER_OF_THREADS}"

mp_number="${SLURM_ARRAY_TASK_ID:-0}"
mp_total="${SLURM_ARRAY_TASK_COUNT:-1}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]] && [[
    "${SLURM_ARRAY_TASK_MIN:-}" != 0 || -z "${SLURM_ARRAY_TASK_MAX:-}" ||
    "$((SLURM_ARRAY_TASK_MAX + 1))" != "${mp_total}"
]]; then
    printf 'Error: use a contiguous, zero-based task array.\n' >&2
    exit 1
fi

selection=(--gen-config "${GEN_CONFIG:-${SPLIT_CONFIG:-mol1_add.json}}")
if (( $# )); then
    selection=("$@")
fi

cmd=(
    "${PYTHON_BIN}" -u -m scripts.gen_vv10_inputs
    --basis "${BASIS_ARGS:-def2-QZVPPD}" --dataset "${DATASET:-gmtkn-def2}"
    --split "${SPLIT:-train}" --rho-input "${RHO_INPUT:-dft_post_vv10}"
    --if-grad "${IF_GRAD:-1}" --if-zmp-response "${IF_ZMP_RESPONSE:-0}"
    --grid-level "${GRID_LEVEL:-4}" --md-number "${MD_NUMBER:-0}"
    --mp-number "${mp_number}" --mp-total "${mp_total}"
    "${selection[@]}"
)

if [[ -n "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    mkdir -p log
    if [[ -n "${DIRECT_RUN_LOG_METADATA:-}" ]]; then
        log_prefix="${REPO_ROOT}/log/gen_vv10_inputs-direct-$$-${mp_number}"
        printf '%s\n%s\n' "${log_prefix}.log" "${log_prefix}.err" \
            >"${DIRECT_RUN_LOG_METADATA}"
        printf '[TASK-LOG] model=%s task=%s log=%s err=%s\n' \
            "${MODEL_INDEX:-0}" "${mp_number}" "${log_prefix}.log" "${log_prefix}.err"
    else
        log_prefix="log/gen_vv10_inputs-${SLURM_ARRAY_JOB_ID}-${mp_number}"
    fi
    exec "${cmd[@]}" >"${log_prefix}.log" 2>"${log_prefix}.err"
fi
exec "${cmd[@]}"
