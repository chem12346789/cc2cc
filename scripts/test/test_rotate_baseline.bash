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
library_path=""
case "${method}" in
    (b3lyp)
        python_bin="${PYTHON_BIN}"
        ;;
    (dm21)
        python_bin="${DM21_PYTHON_BIN:?Set DM21_PYTHON_BIN in scripts/cluster.local.sh}"
        export CUDA_VISIBLE_DEVICES=""
        library_path="${DM21_LIBRARY_PATH:-}"
        ;;
    (skala)
        python_bin="${SKALA_PYTHON_BIN:?Set SKALA_PYTHON_BIN in scripts/cluster.local.sh}"
        library_path="${SKALA_LIBRARY_PATH:-}"
        ;;
    (*)
        echo "Unknown ROTATION_METHOD: ${method} (expected b3lyp, dm21, or skala)" >&2
        exit 2
        ;;
esac
if [[ -n "${library_path}" ]]; then
    export LD_LIBRARY_PATH="${library_path}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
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
