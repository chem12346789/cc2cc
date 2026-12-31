#!/usr/bin/env bash
set -eo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
SCRIPT_DIR=scripts
source scripts/__lib__/runtime.sh
export PYTHON_PATH="$PYTHON_BIN"
export TORCHRUN_PATH="${TORCHRUN_PATH:-${PYTHON_BIN%/*}/torchrun}"
require_training_runtime

queue=log/wishlist
wishlist_file="${WISHLIST_FILE:-scripts/wishlist/wishlist.md}"
if [[ $# == 1 && $1 == --run ]]; then
    mkdir -p "$queue"
    exec 8>>"$queue/dispatcher.pid"
    flock -n 8 || { echo "A wish list dispatcher is already running." >&2; exit 1; }
    echo "$$" >"$queue/dispatcher.pid"
elif [[ $# != 0 ]]; then
    echo "Usage: $0 [--run]" >&2
    exit 2
fi

trim() {
    local s=$1
    s="${s#"${s%%[![:space:]]*}"}"
    s="${s%"${s##*[![:space:]]}"}"
    printf '%s' "$s"
}

latest_checkpoint_epoch() {
    local dir="checkpoints/checkpoint_$1" path base epoch best=""
    [[ -d $dir ]] || return 1
    for path in "$dir"/*.pth; do
        [[ -e $path ]] || continue
        base="${path##*/}"
        epoch="${base%.pth}"
        [[ $epoch =~ ^[0-9]+$ ]] || continue
        if [[ -z $best ]] || ((10#$epoch > 10#$best)); then
            best=$epoch
        fi
    done
    [[ -n $best ]] || return 1
    printf '%s' "$best"
}

# Prefer epoch 2395 over 2400 to avoid the cosine warm-restart lr spike at 2400.
post_train_test_epoch() {
    local run_name=$1
    if [[ -f checkpoints/checkpoint_${run_name}/2395.pth ]]; then
        printf '2395'
        return 0
    fi
    latest_checkpoint_epoch "$run_name"
}

run_receipt_path() {
    local id=$1 run_name=$2 candidate r_run
    if [[ -f $queue/$id.run ]]; then
        printf '%s' "$queue/$id.run"
        return 0
    fi
    for candidate in "$queue"/*.run; do
        [[ -f $candidate ]] || continue
        read -r r_run _ <"$candidate" || continue
        if [[ $r_run == "$run_name" ]]; then
            printf '%s' "$candidate"
            return 0
        fi
    done
    return 1
}

run_train_rho() {
    local id=$1 run_name=$2 receipt r_run r_gpu r_id r_rho r_split r_seed r_epoch r_env
    receipt=$(run_receipt_path "$id" "$run_name") || return 1
    read -r r_run r_gpu r_id r_rho r_split r_seed r_epoch r_env <"$receipt" || return 1
    [[ -n $r_rho ]] || return 1
    printf '%s' "$r_rho"
}

calculator_note() {
    local id=$1 run_name=$2 receipt="" r_run r_gpu r_id r_rho r_split r_seed r_epoch r_env
    if receipt=$(run_receipt_path "$id" "$run_name") &&
       read -r r_run r_gpu r_id r_rho r_split r_seed r_epoch r_env <"$receipt" &&
       [[ -n $r_rho && -n $r_split && -n $r_seed ]]; then
        if [[ -n $r_env && $r_env != "-" ]]; then
            printf '%s %s seed %s %s' "$r_rho" "${r_split%.json}" "$r_seed" "$r_env"
        else
            printf '%s %s seed %s' "$r_rho" "${r_split%.json}" "$r_seed"
        fi
        return 0
    fi
    printf '%s' "$id"
}

register_calculator_entry() {
    local script=$1 model_load=$2 load_epoch=$3 energy_column=$4 note=$5
    local prefix="${model_load}:${load_epoch}:${energy_column}:"
    local entry="${prefix}${note}"
    local tmp="${script}.tmp.$$"
    [[ -f $script ]] || return 1
    if awk -v p="$prefix" '
        /^export model_load_epoch_pairs=\(/ { in_arr = 1; next }
        in_arr && /^\)/ { in_arr = 0; next }
        in_arr {
            line = $0
            sub(/^[[:space:]]+/, "", line)
            if (line ~ /^#/) next
            sub(/^"/, "", line)
            if (index(line, p) == 1) found = 1
        }
        END { exit !found }
    ' "$script"; then
        return 0
    fi
    if ! awk -v entry="    \"${entry}\"" '
        /^export model_load_epoch_pairs=\(/ { in_arr = 1; print; next }
        in_arr && /^\)/ {
            print entry
            inserted = 1
            in_arr = 0
            print
            next
        }
        { print }
        END { if (!inserted) exit 1 }
    ' "$script" >"$tmp"; then
        rm -f -- "$tmp"
        return 1
    fi
    if ! chmod --reference="$script" "$tmp" || ! mv -- "$tmp" "$script"; then
        rm -f -- "$tmp"
        return 1
    fi
    printf 'Registered in %s: %s\n' "$script" "$entry"
}

read_tasks() {
    local row inner raw_cell cell id rho split seed epoch test_spec env_raw env_spec
    local table_kind="" run dataset mode_spec
    local in_fence=0 run_name run_rest train_pid train_log load_epoch
    local mode m remaining_csv kv_raw kv env_key
    local -A seen=() seen_modes=() seen_env=()
    local -a rows cells raw_cells raw_modes remaining raw_envs norm_envs
    pending_train=()
    pending_test=()
    waiting_test=()
    mapfile -t rows <"$wishlist_file" || return 1
    for row in "${rows[@]}"; do
        if [[ $row =~ ^[[:space:]]*\`\`\` ]]; then
            ((in_fence = 1 - in_fence))
            continue
        fi
        ((in_fence == 0)) || continue
        [[ $row =~ ^[[:space:]]*\| ]] || continue
        [[ $row =~ ^[[:space:]]*\|[[:space:]:|-]+\|?[[:space:]]*$ ]] && continue
        inner="${row#"${row%%[![:space:]]*}"}"
        inner="${inner#|}"
        inner="${inner%"${inner##*[![:space:]]}"}"
        inner="${inner%|}"
        cells=()
        IFS='|' read -r -a raw_cells <<<"$inner"
        for raw_cell in "${raw_cells[@]}"; do
            cells+=("$(trim "$raw_cell")")
        done
        if ((${#cells[@]} > 0)) && [[ ${cells[0]} == id ]]; then
            if ((${#cells[@]} > 1)) && [[ ${cells[1]} == rho ]]; then
                table_kind=train
                continue
            elif ((${#cells[@]} > 1)) && [[ ${cells[1]} == run ]]; then
                table_kind=test
                continue
            else
                echo "Unknown wish list table header: $row" >&2
                return 1
            fi
        fi
        if [[ -z $table_kind ]]; then
            echo "Wish list row appeared before a valid table header: $row" >&2
            return 1
        fi
        if [[ $table_kind == test ]]; then
            if ((${#cells[@]} != 4 && ${#cells[@]} != 5)); then
                echo "Invalid test wish list entry (expected 4 or 5 columns): $row" >&2
                return 1
            fi
            id="${cells[0]}"
            run="${cells[1]}"
            epoch="${cells[2]}"
            dataset="${cells[3]}"
            mode_spec="scf-vv10"
            if ((${#cells[@]} == 5)) && [[ -n ${cells[4]} ]]; then
                mode_spec="${cells[4]}"
            fi
            if [[ ! $id =~ ^[a-zA-Z0-9_-]+$ ||
                  ! $run =~ ^[a-zA-Z0-9_-]+$ ||
                  ! $epoch =~ ^([0-9]+|latest)$ ||
                  ! $dataset =~ ^(gmtkn55-diet100|gmtkn55)$ ]]; then
                echo "Invalid test wish list entry: $row" >&2
                return 1
            fi
            if [[ ${seen[$id]} ]]; then
                echo "Duplicate wish list ID: $id" >&2
                return 1
            fi
            seen[$id]=1
            if [[ ! $mode_spec =~ ^[[:space:]]*(scf|scf-vv10|post-scf)([[:space:]]*,[[:space:]]*(scf|scf-vv10|post-scf))*[[:space:]]*$ ]]; then
                echo "Invalid wish list test mode '$mode_spec': $row" >&2
                return 1
            fi
            seen_modes=()
            IFS=',' read -r -a raw_modes <<<"$mode_spec"
            remaining=()
            for m in "${raw_modes[@]}"; do
                mode=$(trim "$m")
                if [[ ${seen_modes[$mode]} ]]; then
                    echo "Duplicate test mode '$mode': $row" >&2
                    return 1
                fi
                seen_modes[$mode]=1
                if [[ ! -e $queue/$id.test.$mode ]]; then
                    remaining+=("$mode")
                fi
            done
            ((${#remaining[@]})) || continue
            if [[ $epoch == latest ]]; then
                if ! load_epoch=$(latest_checkpoint_epoch "$run"); then
                    echo "No checkpoint found for test job '$id' ($run): $row" >&2
                    return 1
                fi
            else
                if [[ ! -f checkpoints/checkpoint_${run}/${epoch}.pth ]]; then
                    echo "Checkpoint not found for test job '$id' (checkpoints/checkpoint_${run}/${epoch}.pth): $row" >&2
                    return 1
                fi
                load_epoch=$epoch
            fi
            for mode in "${remaining[@]}"; do
                pending_test+=("$id $run $load_epoch $dataset $mode")
            done
            continue
        fi
        if ((${#cells[@]} < 5 || ${#cells[@]} > 7)); then
            echo "Invalid wish list entry (expected 5 to 7 columns): $row" >&2
            return 1
        fi
        id="${cells[0]}"
        rho="${cells[1]}"
        split="${cells[2]}"
        seed="${cells[3]}"
        epoch="${cells[4]}"
        test_spec="scf-vv10"
        if ((${#cells[@]} >= 6)) && [[ -n ${cells[5]} ]]; then
            test_spec="${cells[5]}"
        fi
        env_raw=""
        if ((${#cells[@]} == 7)); then
            env_raw="${cells[6]}"
        fi
        env_spec="-"
        if [[ -n $env_raw && $env_raw != "-" ]]; then
            seen_env=()
            norm_envs=()
            IFS=',' read -r -a raw_envs <<<"$env_raw"
            for kv_raw in "${raw_envs[@]}"; do
                kv=$(trim "$kv_raw")
                if [[ ! $kv =~ ^([A-Z][A-Z0-9_]*)=([a-zA-Z0-9_.+:/-]+)$ ]]; then
                    echo "Invalid wish list env override '$kv': $row" >&2
                    return 1
                fi
                env_key="${BASH_REMATCH[1]}"
                case "$env_key" in
                    RHO_INPUT|SPLIT_CONFIG|SEED|EPOCH|MODEL|CUDA_VISIBLE_DEVICES|CUDA_DEVICE_ORDER|LOAD_MODEL_ARGS)
                        echo "Forbidden wish list env override '$env_key': $row" >&2
                        return 1
                        ;;
                esac
                if [[ ${seen_env[$env_key]} ]]; then
                    echo "Duplicate wish list env override '$env_key': $row" >&2
                    return 1
                fi
                seen_env[$env_key]=1
                norm_envs+=("$kv")
            done
            env_spec=$(IFS=,; printf '%s' "${norm_envs[*]}")
        fi
        if [[ ! $id =~ ^[a-zA-Z0-9_-]+$ ||
              ! $rho =~ ^(dft|dft_d3bj|dft_d3bj_1|zmp|zmp_vv10|dft_scf_vv10|dft_post_vv10)$ ||
              ! $split =~ ^[a-zA-Z0-9_-]+\.json$ || ! -f configs/$split ||
              ! $seed =~ ^[0-9]+$ || ! $epoch =~ ^[1-9][0-9]*$ ]]; then
            echo "Invalid wish list entry: $row" >&2
            return 1
        fi
        if [[ ${seen[$id]} ]]; then
            echo "Duplicate wish list ID: $id" >&2
            return 1
        fi
        seen[$id]=1
        seen_modes=()
        if [[ $test_spec != none ]]; then
            if [[ ! $test_spec =~ ^[[:space:]]*(scf|scf-vv10|post-scf)([[:space:]]*,[[:space:]]*(scf|scf-vv10|post-scf))*[[:space:]]*$ ]]; then
                echo "Invalid wish list test mode '$test_spec': $row" >&2
                return 1
            fi
            IFS=',' read -r -a raw_modes <<<"$test_spec"
            for m in "${raw_modes[@]}"; do
                mode=$(trim "$m")
                if [[ ${seen_modes[$mode]} ]]; then
                    echo "Duplicate test mode '$mode': $row" >&2
                    return 1
                fi
                seen_modes[$mode]=1
            done
        fi
        if [[ ! -e $queue/$id.run ]]; then
            pending_train+=("$id $rho $split $seed $epoch $env_spec")
            continue
        fi
        [[ $test_spec != none ]] || continue
        remaining=()
        for m in "${raw_modes[@]}"; do
            mode=$(trim "$m")
            if [[ ! -e $queue/$id.test.$mode ]]; then
                remaining+=("$mode")
            fi
        done
        ((${#remaining[@]})) || continue
        read -r run_name run_rest <"$queue/$id.run" || continue
        train_pid="${run_name#atom-}"
        train_log="log/train-${train_pid}.log"
        if [[ -f $train_log ]] && tail -n 5 "$train_log" | grep -qx 'DONE' &&
           load_epoch=$(post_train_test_epoch "$run_name"); then
            for mode in "${remaining[@]}"; do
                pending_test+=("$id $run_name $load_epoch gmtkn55-diet100 $mode")
            done
        else
            remaining_csv=$(IFS=,; printf '%s' "${remaining[*]}")
            waiting_test+=("$id $run_name gmtkn55-diet100 $remaining_csv")
        fi
    done
}

idle_gpus() {
    local devices apps app_uuid app_pid busy="" reserved gpu uuid used util lock locked pid
    local -A idle=() my_pid_set=() my_app_uuids=() my_gpus=()
    devices=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits)
    apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits)
    while read -r pid; do
        [[ $pid =~ ^[0-9]+$ ]] && my_pid_set[$pid]=1
    done < <(ps -u "$UID" -o pid=)
    while IFS=', ' read -r app_uuid app_pid; do
        [[ -n $app_uuid ]] || continue
        busy+="$app_uuid "
        if [[ $app_pid =~ ^[0-9]+$ && ${my_pid_set[$app_pid]} ]]; then
            my_app_uuids[$app_uuid]=1
        fi
    done <<<"$apps"
    # An evaluation dispatcher can briefly have no CUDA workers between tasks.
    reserved=$(ps -u "$UID" -o args= | awk '/[d]irect_run_per_gpu.py/ {
        for (i=1; i<NF; i++) if ($i=="--gpus") print "," $(i+1) ","
    }')
    while IFS=', ' read -r gpu uuid used util; do
        locked=0
        for lock in "log/gpu-$gpu.lock" "log/gpu-$uuid.lock"; do
            if [[ -e $lock ]] && ! flock -n "$lock" true; then
                locked=1
                break
            fi
        done
        if [[ ${my_app_uuids[$uuid]} || $reserved == *",$gpu,"* || $reserved == *",$uuid,"* || $locked == 1 ]]; then
            my_gpus[$gpu]=1
        fi
        # Allow driver/persistence overhead without an active compute PID.
        [[ $util =~ ^[0-9]+$ && $util -le 5 && $used =~ ^[0-9]+$ && $used -lt 512 ]] || continue
        [[ $busy != *"$uuid"* && $reserved != *",$gpu,"* && $reserved != *",$uuid,"* && $locked == 0 ]] || continue
        idle[$gpu]=1
    done <<<"$devices"
    available=()
    for gpu in 0 6 2 3 4 7 5 1; do
        if [[ ${idle[$gpu]} ]]; then
            available+=("$gpu")
        fi
    done
    my_gpu_count=${#my_gpus[@]}
    # Allow taking the last idle GPU when total user GPUs stay at or below 4.
    min_idle=$((my_gpu_count < 4 ? 1 : 2))
}

select_test_gpus() {
    local my_count=$my_gpu_count
    local remaining=${#available[@]}
    local min_needed gpu
    local -a selected=()
    for gpu in "${available[@]}"; do
        ((${#selected[@]} < 3 && my_count < 6)) || break
        min_needed=$((my_count < 4 ? 1 : 2))
        ((remaining >= min_needed)) || break
        selected+=("$gpu")
        ((my_count += 1, remaining -= 1))
    done
    test_gpus_csv=$(IFS=,; printf '%s' "${selected[*]}")
}

submit() (
    exec 8>&-
    local gpu=$1 task=$2 id env_spec kv path
    local -a env_pairs=()
    read -r id RHO_INPUT SPLIT_CONFIG SEED EPOCH env_spec <<<"$task"
    export RHO_INPUT SPLIT_CONFIG SEED EPOCH
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
    export MODEL=transformer+dense_mix_e3nn_4_correct
    export IF_ZMP_RESPONSE=0 IF_ZMP_OV=0 MOL0_NEUTRAL_ONLY=0
    if [[ -n $env_spec && $env_spec != "-" ]]; then
        IFS=',' read -r -a env_pairs <<<"$env_spec"
        for kv in "${env_pairs[@]}"; do
            export "${kv?}"
        done
    fi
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

submit_test() {
    local gpus_csv=$1 task=$2 id run_name load_epoch dataset mode
    local diet_script test_script collect_dataset load_args model_load energy_column
    local diet_calc_script calculator_script note
    local basis_args="def2-QZVP(D)"
    read -r id run_name load_epoch dataset mode <<<"$task"
    case "$mode" in
        scf)
            diet_script=test/test_diet100_scf.bash
            diet_calc_script="scripts/calculator/calculator_diet100_scf.bash"
            load_args="--load ${run_name} --load_epoch ${load_epoch}"
            model_load="${run_name}"
            energy_column="scf_d3bj_ene"
            ;;
        scf-vv10)
            diet_script=test/test_diet100_scf_vv10.bash
            diet_calc_script="scripts/calculator/calculator_diet100_scf_vv10.bash"
            load_args="--load ${run_name} --load_epoch ${load_epoch} --baseline b3lyp-vv10"
            model_load="${run_name}-vv10"
            energy_column="scf_d3bj_ene"
            ;;
        post-scf)
            diet_script=test/test_diet100_post_scf.bash
            diet_calc_script="scripts/calculator/calculator_diet100_post_scf.bash"
            load_args="--load ${run_name} --load_epoch ${load_epoch} --test_mode post-b3lyp"
            model_load="${run_name}-post-b3lyp"
            energy_column="scf_d3bj_ene"
            ;;
        *)
            echo "Unknown test mode: $mode" >&2
            return 1
            ;;
    esac
    case "$dataset" in
        gmtkn55-diet100)
            test_script="$diet_script"
            calculator_script="$diet_calc_script"
            collect_dataset="gmtkn-diet100-def2"
            ;;
        gmtkn55)
            test_script="test/test.bash"
            calculator_script="scripts/calculator/calculator.bash"
            collect_dataset="gmtkn-def2"
            ;;
        *)
            echo "Unknown test dataset: $dataset" >&2
            return 1
            ;;
    esac
    # Claim before launching: after an interruption, inspect rather than replay.
    (set -C; printf '%s %s epoch=%s dataset=%s GPU=%s mode=%s\n' "$id" "$run_name" "$load_epoch" "$dataset" "$gpus_csv" "$mode" >"$queue/$id.test.$mode")
    printf '%(%FT%T%z)T %s test(%s/%s) -> %s@%s GPU=%s\n' -1 "$id" "$dataset" "$mode" "$run_name" "$load_epoch" "$gpus_csv"
    (
        trap '' HUP
        exec 8>&-
        local -a raw_gpus=() sorted_gpus=() locked_gpus=()
        local i g locked_csv
        IFS=',' read -r -a raw_gpus <<<"$gpus_csv"
        readarray -t sorted_gpus < <(printf '%s\n' "${raw_gpus[@]}" | sort -n)
        for i in "${!sorted_gpus[@]}"; do
            g="${sorted_gpus[$i]}"
            [[ -n $g ]] || continue
            case "$i" in
                0) exec 9>"log/gpu-${g}.lock"; if flock -n 9; then locked_gpus+=("$g"); else exec 9>&-; fi ;;
                1) exec 10>"log/gpu-${g}.lock"; if flock -n 10; then locked_gpus+=("$g"); else exec 10>&-; fi ;;
                2) exec 11>"log/gpu-${g}.lock"; if flock -n 11; then locked_gpus+=("$g"); else exec 11>&-; fi ;;
            esac
        done
        if ((${#locked_gpus[@]} == 0)); then
            echo "GPU lock held for all requested GPUs (${gpus_csv})." >&2
            exit 1
        fi
        locked_csv=$(IFS=,; printf '%s' "${locked_gpus[*]}")
        printf '%(%FT%T%z)T Starting %s test(%s/%s) for %s@%s on GPU=%s\n' -1 "$id" "$dataset" "$mode" "$run_name" "$load_epoch" "$locked_csv"
        local test_rc=0 collect_rc=0 src_dir collect_log_dir collect_log
        local -a csvs=()
        exec 7>"$queue/collect.lock"
        flock 7
        note=$(calculator_note "$id" "$run_name")
        register_calculator_entry "$calculator_script" "$model_load" "$load_epoch" "$energy_column" "$note" || true
        exec 7>&-
        if LOAD_MODEL_ARGS_OVERRIDE="$load_args" "$PYTHON_PATH" -u scripts/direct_run_per_gpu.py \
            --script "$test_script" --model-indices 0 --gpus "$locked_csv" --foreground \
            --log-dir "$queue/direct-${id}-${mode}" 9>&- 10>&- 11>&-; then
            test_rc=0
        else
            test_rc=$?
        fi
        exec 9>&- 10>&- 11>&-
        src_dir="validate/${basis_args}_${model_load}/${load_epoch}"
        collect_log_dir="log/basis_${basis_args}/${collect_dataset}"
        collect_log="${collect_log_dir}/collect_info_${model_load}_${load_epoch}_${energy_column}.log"
        exec 7>"$queue/collect.lock"
        flock 7
        shopt -s nullglob
        csvs=("$src_dir"/*.csv)
        shopt -u nullglob
        if ((${#csvs[@]})); then
            mkdir -p "$collect_log_dir" validate
            rm -f validate/*"${basis_args}_${model_load}_gmtkn-def2_molecule_"*.csv
            cp -t validate -- "${csvs[@]}"
            if "$PYTHON_PATH" collect_info.py \
                --model_load "$model_load" --epoch "$load_epoch" \
                --energy_column "$energy_column" --basis "$basis_args" \
                --verbose 0 --frequency 30m --max_checks 0 \
                --data_set "$collect_dataset" >"$collect_log" 2>&1; then
                collect_rc=0
            else
                collect_rc=$?
            fi
            rm -f validate/*"${basis_args}_${model_load}_gmtkn-def2_molecule_"*.csv
            printf 'Collect log: %s (rc=%s)\n' "$collect_log" "$collect_rc"
            grep -E 'summary|^Converged tests: ' "$collect_log" || true
        else
            printf 'No CSVs found in %s; skipping collect_info.py\n' "$src_dir"
        fi
        exec 7>&-
        ((test_rc == 0)) || exit "$test_rc"
        exit "$collect_rc"
    ) >>"$queue/test-${id}-${mode}.log" 2>&1 </dev/null &
}

while true; do
    if read_tasks; then
        if [[ $# == 0 ]]; then
            idle_gpus
            echo "Idle GPUs (my GPUs=${my_gpu_count}; min_idle=${min_idle}): ${available[*]}"
            for task in "${pending_train[@]}"; do
                read -r p_id p_rho p_split p_seed p_epoch p_env <<<"$task"
                if [[ -n $p_env && $p_env != "-" ]]; then
                    echo "Pending train: $p_id train=$p_rho split=$p_split seed=$p_seed epoch=$p_epoch env=$p_env"
                else
                    echo "Pending train: $p_id train=$p_rho split=$p_split seed=$p_seed epoch=$p_epoch"
                fi
            done
            for task in "${pending_test[@]}"; do
                read -r p_id p_run p_epoch p_dataset p_mode <<<"$task"
                p_rho=$(run_train_rho "$p_id" "$p_run" || printf 'unknown')
                echo "Pending test: $p_id $p_run@$p_epoch train=$p_rho test=$p_dataset/$p_mode"
            done
            for task in "${waiting_test[@]}"; do
                read -r p_id p_run p_dataset p_modes <<<"$task"
                p_rho=$(run_train_rho "$p_id" "$p_run" || printf 'unknown')
                echo "Waiting for train completion: $p_id $p_run train=$p_rho test=$p_dataset/$p_modes"
            done
            exit 0
        fi
        if ((${#pending_test[@]} || ${#pending_train[@]})); then
            idle_gpus
            if ((${#available[@]} >= min_idle)); then
                if ((${#pending_test[@]})); then
                    select_test_gpus
                    submit_test "$test_gpus_csv" "${pending_test[0]}"
                else
                    submit "${available[0]}" "${pending_train[0]}"
                fi
            fi
        fi
    elif [[ $# == 0 ]]; then
        exit 1
    fi
    sleep 60 8>&-
done
