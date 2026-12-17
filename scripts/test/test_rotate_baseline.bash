#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --array=0%1
#SBATCH --job-name=validate-rotate-baseline
#SBATCH --output=log/detail/test-rotate-baseline-%A-%a.log

set -e
SCRIPT_DIR="scripts"
source "${SCRIPT_DIR}/__lib__/runtime.sh"
source "${SCRIPT_DIR}/__lib__/test_job.sh"

method="${ROTATION_METHOD:-b3lyp}"
case "${method}" in
    (b3lyp)
        python_bin="${PYTHON_BIN}"
        ;;
    (dm21)
        python_bin="${DM21_PYTHON_BIN:-$HOME/anaconda3/envs/dm21-py3.8/bin/python}"
        export CUDA_VISIBLE_DEVICES=""
        export LD_LIBRARY_PATH="${DM21_LIBRARY_PATH:-$HOME/anaconda3/envs/dm21-py3.8/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;
    (skala)
        python_bin="${SKALA_PYTHON_BIN:-$HOME/anaconda3/envs/skala-py3.11/bin/python}"
        export LD_LIBRARY_PATH="${SKALA_LIBRARY_PATH:-$HOME/anaconda3/envs/skala-py3.11/lib}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;
    (*)
        echo "Unknown ROTATION_METHOD: ${method} (expected b3lyp, dm21, or skala)" >&2
        exit 2
        ;;
esac
if ! command -v "${python_bin}" >/dev/null; then
    echo "Python interpreter for ${method} not found: ${python_bin}" >&2
    exit 1
fi

export DATASET="rotation-def2"
export basis_args="def2-QZVPPD"
export load_model_args="--load ${method}"
if [[ "${method}" == "skala" ]]; then
    setup_gpu_test_job 16000 16000
else
    setup_cpu_test_job 16000
fi
select_molecule_profile rotate

args=(--method "${method}" --output "${ROTATION_CSV:-${REPO_ROOT}/validate/${DATASET}/${method}.csv}")
if [[ -n "${ROTATION_GEOMETRIES:-}" ]]; then
    read -r -a geometries <<< "${ROTATION_GEOMETRIES}"
    args+=(--molecules "${geometries[@]}")
fi
begin_test_job "${method} rotation validation"
run_external_benchmark_job "${python_bin}" scripts/rotation_baseline.py "${args[@]}"
finish_test_job
