#!/bin/bash
#slurm options
#SBATCH -p gpu
#SBATCH --nodes 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=2400:00:00
#SBATCH -a 0-7,9-40%3
#SBATCH -J validate-diet100
#SBATCH -o log/detail/test-diet100-%A-%a.log

SCRIPT_DIR="scripts"
source "${SCRIPT_DIR}/__lib__/runtime.sh"
source "${SCRIPT_DIR}/__lib__/test_job.sh"

if [[ -n "${LOAD_MODEL_ARGS_OVERRIDE:-}" ]]; then
    export load_model_args="${LOAD_MODEL_ARGS_OVERRIDE}"
else
    case "${MODEL_INDEX:-0}" in
        (0) export load_model_args="--load atom-2770481 --load_epoch 2395 --baseline b3lyp-vv10" ;;
        # (0) export load_model_args="--load atom-53506 --load_epoch 2395 --baseline b3lyp-vv10" ;;
        # (1) export load_model_args="--load atom-3065728 --load_epoch 2395 --baseline b3lyp-vv10" ;;
        # (0) export load_model_args="--load atom-3011233 --load_epoch 2395 --baseline b3lyp-vv10" ;;
        # (1) export load_model_args="--load atom-3010642 --load_epoch 2395 --baseline b3lyp-vv10" ;;
        # (2) export load_model_args="--load atom-3011040 --load_epoch 2395 --baseline b3lyp-vv10" ;;
        # (3) export load_model_args="--load atom-3012888 --load_epoch 2395 --baseline b3lyp-vv10" ;;
        (*) echo "Unknown MODEL_INDEX: ${MODEL_INDEX}" >&2; exit 1 ;;
    esac
fi

export if_continue_args=1
export IF_GRAD=0
export name_mol_reverse=0
export DATASET="gmtkn-diet100-def2"
export TEST_MODE="${TEST_MODE:-scf}"
export DFT2CC_MAX_GPU_JK_NAO=3500
export DFT2CC_PROFILE_XC=1

export basis_args="${basis_args:-def2-QZVP(D)}"
select_molecule_profile gmtkn55-diet100 || exit $?

setup_gpu_test_job 256000 35000
# Arguments: PySCF memory (MiB); minimum free GPU memory (MiB).
echo "NUMBER_OF_THREADS=${NUMBER_OF_THREADS}"

find "${PYSCF_TMPDIR}" -type f -mtime +4 -exec rm -f {} \;
find "${PYSCF_TMPDIR}" -type d -empty -delete

export MAX_MEMORY_GPU="${MAX_MEMORY_GPU:-15000}"

begin_test_job
test_mode="${TEST_MODE}"
if [[ "${load_model_args:-}" =~ --test_mode[[:space:]=]+([^[:space:]]+) ]]; then
    test_mode="${BASH_REMATCH[1]}"
fi
if [[ "${test_mode}" == "post-b3lyp-d3" ]]; then
    run_test_job --max_cycle 50
else
    run_test_job --max_cycle 50 --s6 1.0 --a1 0.8 --s8 -1.0725 --a2 0.15 --alp 14.0 --s9 1.0
fi
finish_test_job
