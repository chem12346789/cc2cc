#!/bin/bash
#SBATCH --array=0-2%3
#SBATCH --cpus-per-task=24

host="$(hostname -s)"
case "${host}" in
    user-MZ73-LM1-000|dgxa100svr01|dgxa100svr02|manage) ;;
    *)
        printf 'Error: unsupported host %s; use user-MZ73-LM1-000, dgxa100svr01, dgxa100svr02, or manage.\n' "${host}" >&2
        exit 1
        ;;
esac

# Archive selection
export GEN_CONFIG="gen_mol1.json"
# export GEN_CONFIG="gen_mol1_error.json"
# export GEN_CONFIG="gen_s66_51_59_60.json"

# export DATASET="dft-fitset-def2_new_ref"
export DATASET="gmtkn-def2"
export basis_args="def2-QZVPPD"

# Slurm array task
export MP_TOTAL="${SLURM_ARRAY_TASK_COUNT:?Submit this script as a Slurm array}"
export MP_NUMBER="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"

# Cluster runtime
SCRIPT_DIR="scripts"
PYTHON_BIN="${PYTHON_BIN:-${HOME}/anaconda3/envs/pyscf/bin/python}"
source "${SCRIPT_DIR}/__lib__/runtime.sh" || exit 1
export PID_THIS_RUN=$$
export LD_PRELOAD=~/.local/lib/libjemalloc.so:$LD_PRELOAD
export PYTHONPATH=~/python:$PYTHONPATH
export LD_LIBRARY_PATH=~/anaconda3/envs/pyscf/lib:$LD_LIBRARY_PATH
export DFT2CC_CUBE_USE=3
export PYSCF_TMPDIR="${PYSCF_TMPDIR:-${HOME}/raid/tmp}"

# Resource limits
export NUMBER_OF_THREADS="${SLURM_CPUS_PER_TASK:-24}"
export PYSCF_MAX_MEMORY=120000
export OMP_NUM_THREADS=${NUMBER_OF_THREADS}
export MKL_NUM_THREADS=${NUMBER_OF_THREADS}
export NUMEXPR_NUM_THREADS=${NUMBER_OF_THREADS}
export OPENBLAS_NUM_THREADS=${NUMBER_OF_THREADS}
export VECLIB_MAXIMUM_THREADS=${NUMBER_OF_THREADS}
export BLIS_NUM_THREADS=${NUMBER_OF_THREADS}
export OMP_WAIT_POLICY=PASSIVE

numa_prefix=()
if [[ "${host}" == "dgxa100svr01" || "${host}" == "dgxa100svr02" ]]; then
    NUMA_NODE="${NUMA_NODE:-+0}"
    numa_prefix=(numactl "--cpunodebind=${NUMA_NODE}" "--preferred=${NUMA_NODE}")
    if ! "${numa_prefix[@]}" true; then
        printf 'Error: NUMA binding to %s is unavailable on %s.\n' "${NUMA_NODE}" "${host}" >&2
        exit 1
    fi
    printf 'CPU NUMA binding: node %s on %s.\n' "${NUMA_NODE}" "${host}"
fi

# Output directories
export DFT2CC_DATA_DIR="grids_dft"
mkdir -p log

# Build compact OV factors and any missing recorded potential-response sidecars.
log_file="log/gen_data-${PID_THIS_RUN}-${MP_NUMBER}.log"
err_file="log/gen_data-${PID_THIS_RUN}-${MP_NUMBER}.err"
if [[ "${DIRECT_RUN_LOG_LINKS:-}" == "1" ]]; then
    printf '[TASK-LOG] model=%s task=%s log=%s err=%s\n' \
        "${MODEL_INDEX:-0}" "${MP_NUMBER}" "${PWD}/${log_file}" "${PWD}/${err_file}"
fi
exec "${numa_prefix[@]}" "${PYTHON_BIN}" -m scripts.gen_zmp_sidecars \
    --basis "${basis_args}" --dataset "${DATASET}" \
    --mp-number "${MP_NUMBER}" --mp-total "${MP_TOTAL}" \
    --compact-feature-ov \
    --gen-config "${GEN_CONFIG}" \
    >"${log_file}" \
    2>"${err_file}"
