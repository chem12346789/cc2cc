#!/usr/bin/env bash
#SBATCH --array=0%1
#SBATCH --cpus-per-task=16

set -euo pipefail

host="$(hostname -s)"
if [[ "${host}" != "dgxa100svr01" ]]; then
    printf 'Error: this script is configured for dgxa100svr01 (current host: %s).\n' "${host}" >&2
    exit 1
fi

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

export GEN_CONFIG="gen_mol2.json"
export CONVERGENCE=1
export DATASET="gmtkn-def2"
export basis_args="def2-QZVPPD"
export MD_NUMBER=0
export IF_CONTINUE=0
export IF_EVAL=0

if [[ -v SLURM_ARRAY_TASK_ID || -v SLURM_ARRAY_TASK_COUNT ]]; then
    export MP_NUMBER="${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}"
    export MP_TOTAL="${SLURM_ARRAY_TASK_COUNT:?SLURM_ARRAY_TASK_COUNT is required}"
elif [[ -v MP_NUMBER || -v MP_TOTAL ]]; then
    export MP_NUMBER="${MP_NUMBER:?MP_NUMBER is required}"
    export MP_TOTAL="${MP_TOTAL:?MP_TOTAL is required}"
else
    export MP_NUMBER=0
    export MP_TOTAL=1
fi
if [[ ! "${MP_NUMBER}" =~ ^(0|[1-9][0-9]*)$ || ! "${MP_TOTAL}" =~ ^[1-9][0-9]*$ ]] ||
    (( MP_NUMBER >= MP_TOTAL )); then
    printf 'Error: expected 0 <= MP_NUMBER < MP_TOTAL; got %s and %s.\n' \
        "${MP_NUMBER}" "${MP_TOTAL}" >&2
    exit 1
fi

if [[ -n "${FORCE_CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="${FORCE_CUDA_VISIBLE_DEVICES}"
fi
: "${CUDA_VISIBLE_DEVICES:?Select a GPU with CUDA_VISIBLE_DEVICES or use the direct GPU launcher}"

source "${REPO_ROOT}/scripts/__lib__/test_job.sh"
export GPU_NUMA_NODE_MAP="0:3,1:3,2:1,3:1,4:7,5:7,6:5,7:5"
set_gpu_numa_node
: "${NUMA_NODE:?NUMA binding is required for DGX1 generation}"

export PID_THIS_RUN=$$
export NUMBER_OF_GPU=1
export LD_PRELOAD="${HOME}/.local/lib/libjemalloc.so${LD_PRELOAD:+:${LD_PRELOAD}}"
export PYTHONPATH="${HOME}/python${PYTHONPATH:+:${PYTHONPATH}}"
export LD_LIBRARY_PATH="${HOME}/anaconda3/envs/pyscf-cuda12/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
export DFT2CC_CUBE_USE=3
export PYSCF_TMPDIR="${PYSCF_TMPDIR:-${TMPDIR:-${HOME}/tmp}}"

export NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-${NUMBER_OF_THREADS:-16}}"
export PYSCF_MAX_MEMORY="${PYSCF_MAX_MEMORY:-120000}"
export OMP_NUM_THREADS="${NUMBER_OF_THREADS}"
export MKL_NUM_THREADS="${NUMBER_OF_THREADS}"
export NUMEXPR_NUM_THREADS="${NUMBER_OF_THREADS}"
export OPENBLAS_NUM_THREADS="${NUMBER_OF_THREADS}"
export VECLIB_MAXIMUM_THREADS="${NUMBER_OF_THREADS}"
export BLIS_NUM_THREADS="${NUMBER_OF_THREADS}"
export NUMBA_NUM_THREADS="${NUMBER_OF_THREADS}"
export OMP_WAIT_POLICY=PASSIVE

export DFT2CC_DATA_DIR="grids_dft_response"
mkdir -p log "${DFT2CC_MAIN_PATH:-${REPO_ROOT}}/data/${DFT2CC_DATA_DIR}" "${PYSCF_TMPDIR}"

log_file="log/gen_data-${PID_THIS_RUN}-${MP_NUMBER}.log"
err_file="log/gen_data-${PID_THIS_RUN}-${MP_NUMBER}.err"
printf 'Contractions use CUDA via PyTorch; PySCF integrals and other reference operations remain on CPU.\n' >&2
if [[ "${DIRECT_RUN_LOG_LINKS:-}" == "1" ]]; then
    printf '[TASK-LOG] model=%s task=%s log=%s err=%s\n' \
        "${MODEL_INDEX:-0}" "${MP_NUMBER}" "${PWD}/${log_file}" "${PWD}/${err_file}"
else
    printf 'Generation logs: %s and %s\n' "${PWD}/${log_file}" "${PWD}/${err_file}"
fi
exec numactl --cpunodebind="${NUMA_NODE}" --preferred="${NUMA_NODE}" \
    "${HOME}/anaconda3/envs/pyscf-cuda12/bin/python" -u gen_data.py \
    --basis "${basis_args}" --dataset "${DATASET}" --if_continue "${IF_CONTINUE}" \
    --if_eval "${IF_EVAL}" --name_mol_reverse 0 --md_number "${MD_NUMBER}" --device cuda \
    --mp_number "${MP_NUMBER}" --mp_total "${MP_TOTAL}" --grid_level 4 \
    --zmp_feature_ov false --zmp_observable_response false \
    --zmp_constraint_metadata true \
    --gen_config "${GEN_CONFIG}" \
    --check_convergence "${CONVERGENCE}" \
    --check_post_vv10_gradient true \
    >"${log_file}" \
    2>"${err_file}"
