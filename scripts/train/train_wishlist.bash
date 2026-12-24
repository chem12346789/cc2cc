#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
SCRIPT_DIR=scripts
source scripts/__lib__/runtime.sh
export PYTHON_PATH="$PYTHON_BIN"
export TORCHRUN_PATH="${TORCHRUN_PATH:-${PYTHON_BIN%/*}/torchrun}"
require_training_runtime

queue=log/wishlist
if [[ $# == 1 && $1 == --run ]]; then
    exec 8>>"$queue/dispatcher.pid"
    flock -n 8 || { echo "A wish list dispatcher is already running." >&2; exit 1; }
    echo "$$" >"$queue/dispatcher.pid"
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--run]" >&2
    exit 2
fi

read_tasks() {
    local row id rho split seed epoch extra
    local -A seen=()
    local -a rows
    pending=()
    mapfile -t rows <"$queue/tasks.txt" || return 1
    for row in "${rows[@]}"; do
        read -r id rho split seed epoch extra <<<"${row%%#*}"
        [[ -n $id ]] || continue
        if [[ ! $id =~ ^[a-zA-Z0-9_-]+$ ||
              ! $rho =~ ^(dft|dft_d3bj|dft_d3bj_1|zmp|zmp_vv10|dft_scf_vv10|dft_post_vv10)$ ||
              ! $split =~ ^[a-zA-Z0-9_-]+\.json$ || ! -f configs/$split ||
              ! $seed =~ ^[0-9]+$ || ! $epoch =~ ^[1-9][0-9]*$ || -n $extra ]]; then
            echo "Invalid wish list entry: $row" >&2
            return 1
        fi
        if [[ ${seen[$id]} ]]; then
            echo "Duplicate wish list ID: $id" >&2
            return 1
        fi
        seen[$id]=1
        if [[ ! -e $queue/$id.run ]]; then
            pending+=("$id $rho $split $seed $epoch")
        fi
    done
}

idle_gpus() {
    local devices busy reserved gpu uuid used util lock
    local -A idle=()
    devices=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    busy=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader,nounits)
    # An evaluation dispatcher can briefly have no CUDA workers between tasks.
    reserved=$(ps -u "$UID" -o args= | awk '/[d]irect_run_per_gpu.py/ {
        for (i=1; i<NF; i++) if ($i=="--gpus") print "," $(i+1) ","
    }')
    while IFS=', ' read -r gpu uuid used util; do
        # Allow driver overhead but not a graphics context without a compute PID.
        [[ $util == 0 && $used =~ ^[0-9]+$ && $used -lt 16 ]] || continue
        [[ $busy != *"$uuid"* && $reserved != *",$gpu,"* && $reserved != *",$uuid,"* ]] || continue
        for lock in "log/gpu-$gpu.lock" "log/gpu-$uuid.lock"; do
            if [[ -e $lock ]] && ! flock -n "$lock" true; then
                continue 2
            fi
        done
        idle[$gpu]=1
    done <<<"$devices"
    available=()
    for gpu in 0 6 2 3 4 7 5 1; do
        if [[ ${idle[$gpu]} ]]; then
            available+=("$gpu")
        fi
    done
}

submit() (
    exec 8>&-
    local gpu=$1 task=$2 id path
    read -r id RHO_INPUT SPLIT_CONFIG SEED EPOCH <<<"$task"
    export RHO_INPUT SPLIT_CONFIG SEED EPOCH
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
    export MODEL=transformer+dense_mix_e3nn_4_correct
    export IF_ZMP_RESPONSE=0 IF_ZMP_OV=0 MOL0_NEUTRAL_ONLY=0
    unset LOAD_MODEL_ARGS
    # exec preserves this subshell PID as the direct launcher's run ID.
    local pid=$BASHPID
    for path in "log/train-$pid.log" "log/train-$pid.err" "checkpoints/checkpoint_atom-$pid"; do
        if [[ -e $path || -L $path ]]; then
            echo "Run ID collision: $path" >&2
            exit 1
        fi
    done
    # Claim before launching: after an interruption, inspect rather than replay.
    (set -C; printf 'atom-%s GPU=%s %s\n' "$pid" "$gpu" "$task" >"$queue/$id.run")
    printf '%(%FT%T%z)T %s -> atom-%s GPU=%s\n' -1 "$id" "$pid" "$gpu"
    exec bash scripts/train/train_direct.bash
)

while true; do
    if read_tasks; then
        if [[ $# == 0 ]]; then
            idle_gpus
            echo "Idle GPUs (last kept free): ${available[*]}"
            for task in "${pending[@]}"; do echo "Pending: $task"; done
            exit 0
        fi
        if ((${#pending[@]})); then
            idle_gpus
            if ((${#available[@]} >= 2)); then
                submit "${available[0]}" "${pending[0]}"
            fi
        fi
    elif [[ $# == 0 ]]; then
        exit 1
    fi
    sleep 60 8>&-
done
