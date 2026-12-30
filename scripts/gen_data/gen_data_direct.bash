#!/bin/bash
#SBATCH --array=0-2%3
# CLUSTER-ONLY: This script is configured for this cluster; do not run it elsewhere.

if [[ "$(hostname)" == "user-MZ73-LM1-000" ]]; then
    :
else
    printf 'Error: this script can only run on user-MZ73-LM1-000 (current host: %s).\n' "$(hostname)" >&2
    exit 1
fi

# Generation settings
# export GEN_CONFIG="gen_mol2.json"
# export GEN_CONFIG="gen_mol2_error.json"
export GEN_CONFIG="${GEN_CONFIG:-gen_mol2_4types.json}"
# export GEN_CONFIG="gen_s66_51_59_60.json"
export BASELINE="${BASELINE:-b3lyp}"
export CONVERGENCE="${CONVERGENCE:-0}"

# export DATASET="dft-fitset-def2_new_ref"
export DATASET="${DATASET:-gmtkn-def2}"
export basis_args="${BASIS_ARGS:-${basis_args:-def2-QZVPPD}}"
export MD_NUMBER="${MD_NUMBER:-0}"
export IF_CONTINUE="${IF_CONTINUE:-0}"
export IF_EVAL="${IF_EVAL:-0}"
export ZMP_FEATURE_OV="${ZMP_FEATURE_OV:-false}"
export ZMP_OBSERVABLE_RESPONSE="${ZMP_OBSERVABLE_RESPONSE:-false}"
export ZMP_CONSTRAINT_METADATA="${ZMP_CONSTRAINT_METADATA:-true}"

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
export PYSCF_TMPDIR="${PYSCF_TMPDIR:-${HOME}/raid/tmp}"

# Resource limits
export NUMBER_OF_THREADS="${NUMBER_OF_THREADS:-32}"
export PYSCF_MAX_MEMORY=240000
export OMP_NUM_THREADS=${NUMBER_OF_THREADS}
export MKL_NUM_THREADS=${NUMBER_OF_THREADS}
export NUMEXPR_NUM_THREADS=${NUMBER_OF_THREADS}
export OPENBLAS_NUM_THREADS=${NUMBER_OF_THREADS}
export VECLIB_MAXIMUM_THREADS=${NUMBER_OF_THREADS}
export BLIS_NUM_THREADS=${NUMBER_OF_THREADS}
export OMP_WAIT_POLICY=PASSIVE

# Output directories
export DFT2CC_DATA_DIR="grids_dft"
mkdir -p log "${PYSCF_TMPDIR}"

# Run generation
log_file="log/gen_data-${PID_THIS_RUN}-${MP_NUMBER}.log"
err_file="log/gen_data-${PID_THIS_RUN}-${MP_NUMBER}.err"
if [[ "${DIRECT_RUN_LOG_LINKS:-}" == "1" ]]; then
    printf '[TASK-LOG] model=%s task=%s log=%s err=%s\n' \
        "${MODEL_INDEX:-0}" "${MP_NUMBER}" "${PWD}/${log_file}" "${PWD}/${err_file}"
fi
exec "${PYTHON_BIN}" gen_data.py \
    --baseline "${BASELINE}" \
    --basis "${basis_args}" --dataset "${DATASET}" --if_continue "${IF_CONTINUE}" \
    --if_eval "${IF_EVAL}" --name_mol_reverse 0 --md_number "${MD_NUMBER}" --device cpu \
    --mp_number "${MP_NUMBER}" --mp_total "${MP_TOTAL}" --grid_level 4 \
    --zmp_feature_ov "${ZMP_FEATURE_OV}" --zmp_observable_response "${ZMP_OBSERVABLE_RESPONSE}" \
    --zmp_constraint_metadata "${ZMP_CONSTRAINT_METADATA}" \
    --gen_config "${GEN_CONFIG}" \
    --check_convergence "${CONVERGENCE}" \
    >"${log_file}" \
    2>"${err_file}"
# --zmp_feature_ov true --zmp_observable_response true --zmp_response_vv10 true \
