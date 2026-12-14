#!/usr/bin/env bash
workspace=/home/chenzihao/workspace/cc2cc_test5
backup=~/workspace/2025.1
checkpoint_options=(-Pauv --exclude 'trash' --exclude 'backup' --exclude 'saved')
grids_options=(-Pauv --exclude '/zmp_sidecars/')
train_log_options=(-Pauv --exclude '*/' --include '/train*.log' --exclude '*')
omitted_servers=()

usage() {
    echo "Usage: $0 [--omit SERVER[,SERVER...]]..."
    echo "Environment: OMIT_SERVERS='server1,server2' (comma- or space-separated)"
}

is_omitted_server() {
    local target="$1"
    local server
    (( ${#omitted_servers[@]} == 0 )) && return 1
    for server in "${omitted_servers[@]}"; do
        if [[ ${server} == "${target}" ]]; then
            return 0
        fi
    done
    return 1
}

add_omitted_servers() {
    local spec="${1//,/ }"
    local server
    local parts=()
    read -r -a parts <<< "${spec//$'\n'/ }"
    for server in "${parts[@]}"; do
        if [[ -n ${server} ]] && ! is_omitted_server "${server}"; then
            omitted_servers+=("${server}")
        fi
    done
}

if [[ -n ${OMIT_SERVERS:-} ]]; then
    add_omitted_servers "${OMIT_SERVERS}"
fi

while (( $# > 0 )); do
    case "$1" in
    --omit)
        if (( $# < 2 )) || [[ -z ${2//[,[:space:]]/} || $2 == -* ]]; then
            echo "Error: --omit requires a server name." >&2
            usage >&2
            exit 2
        fi
        add_omitted_servers "$2"
        shift 2
        ;;
    --omit=*)
        omit_value="${1#--omit=}"
        if [[ -z ${omit_value//[,[:space:]]/} || ${omit_value} == -* ]]; then
            echo "Error: --omit requires a server name." >&2
            usage >&2
            exit 2
        fi
        add_omitted_servers "${omit_value}"
        shift
        ;;
    -h|--help)
        usage
        exit 0
        ;;
    *)
        echo "Error: unknown argument: $1" >&2
        usage >&2
        exit 2
        ;;
    esac
done

if (( ${#omitted_servers[@]} > 0 )); then
    echo "Omitting servers: ${omitted_servers[*]}"
fi

run_rsync() {
    local args=("$@")
    local count=${#args[@]}
    local endpoint server
    if (( count >= 2 )); then
        for endpoint in "${args[count-2]}" "${args[count-1]}"; do
            if [[ ${endpoint} == *:* && ${endpoint} != /* && ${endpoint} != ./* && ${endpoint} != ../* ]]; then
                server="${endpoint%%:*}"
                server="${server#*@}"
                if is_omitted_server "${server}"; then
                    echo "Skipping sync with omitted server: ${server}"
                    return 0
                fi
            fi
        done
    fi
    rsync "$@"
}

if [[ -n $SSH_CONNECTION ]]; then
    current_host="$(hostname)"
    case "${current_host}" in
    "manage.hkcorp.internal"|"manage")
        echo "Syncing files from manage.hkqai"
        servers=(dgx1 dgx2 data_generation)
        for directory in validate validate_hkqai validate_hkqai_done; do
            for server in "${servers[@]}"; do
                echo "Syncing ${directory} from ${server} to manage.hkqai"
                run_rsync -Pauv "${server}:${workspace}/${directory}/" "${workspace}/${directory}/"
            done
            for server in "${servers[@]}"; do
                echo "Syncing ${directory} from manage.hkqai to ${server}"
                run_rsync -Pauv "${workspace}/${directory}/" "${server}:${workspace}/${directory}/"
            done
        done

        for server in dgx1 dgx2; do
            run_rsync "${checkpoint_options[@]}" "${server}:${workspace}/checkpoints/" "${workspace}/checkpoints"
        done
        for server in dgx1 dgx2; do
            run_rsync "${checkpoint_options[@]}" "${workspace}/checkpoints/" "${server}:${workspace}/checkpoints"
        done

        for server in dgx1 dgx2; do
            echo "Syncing training logs from ${server} to manage.hkqai"
            run_rsync "${train_log_options[@]}" "${server}:${workspace}/log/" "${workspace}/log/"
        done
        for server in dgx1 dgx2; do
            echo "Syncing training logs from manage.hkqai to ${server}"
            run_rsync "${train_log_options[@]}" "${workspace}/log/" "${server}:${workspace}/log/"
        done

        echo "copy grids_dft from dgx1 to manage.hkqai"
        run_rsync "${grids_options[@]}" "dgx1:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from data_generation to manage.hkqai.hpc"
        run_rsync "${grids_options[@]}" "data_generation:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from dgx2 to manage.hkqai.hpc"
        run_rsync "${grids_options[@]}" "dgx2:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from manage.hkqai.hpc to dgx1"
        run_rsync "${grids_options[@]}" "${workspace}/data/grids_dft/" "dgx1:${workspace}/data/grids_dft/"
        echo "copy grids_dft from manage.hkqai.hpc to data_generation"
        run_rsync "${grids_options[@]}" "${workspace}/data/grids_dft/" "data_generation:${workspace}/data/grids_dft/"
        echo "copy grids_dft from manage.hkqai.hpc to dgx2"
        run_rsync "${grids_options[@]}" "${workspace}/data/grids_dft/" "dgx2:${workspace}/data/grids_dft/"
        ;;
    "dgxa100svr01"|"dgxa100svr01".*)
        echo "Syncing files from dgxa100svr01"
        for directory in validate validate_hkqai; do
            echo "Syncing ${directory} from hkqai to dgx1"
            run_rsync -Pauv "hkqai:${workspace}/${directory}/" "${workspace}/${directory}/"
            echo "Syncing ${directory} from dgx1 to hkqai"
            run_rsync -Pauv "${workspace}/${directory}/" "hkqai:${workspace}/${directory}/"
        done

        echo "copy grids_dft from hkqai to dgxa100svr01"
        run_rsync "${grids_options[@]}" "hkqai:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from data_generation to dgxa100svr01"
        run_rsync "${grids_options[@]}" "data_generation:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from dgxa100svr01 to hkqai"
        run_rsync "${grids_options[@]}" "${workspace}/data/grids_dft/" "hkqai:${workspace}/data/grids_dft"
        echo "copy grids_dft from dgxa100svr01 to data_generation"
        run_rsync "${grids_options[@]}" "${workspace}/data/grids_dft/" "data_generation:${workspace}/data/grids_dft"

        run_rsync "${checkpoint_options[@]}" "hkqai:${workspace}/checkpoints/" "${workspace}/checkpoints"
        run_rsync "${checkpoint_options[@]}" "${workspace}/checkpoints/" "hkqai:${workspace}/checkpoints"

        echo "Syncing training logs from hkqai to dgx1"
        run_rsync "${train_log_options[@]}" "hkqai:${workspace}/log/" "${workspace}/log/"
        echo "Syncing training logs from dgx1 to hkqai"
        run_rsync "${train_log_options[@]}" "${workspace}/log/" "hkqai:${workspace}/log/"
        ;;
    "user-MZ73-LM1-000"|"user-MZ73-LM1-000".*)
        echo "Syncing files from user-MZ73-LM1-000"
        echo "copy grids_dft from hkqai to user-MZ73-LM1-000"
        run_rsync "${grids_options[@]}" "hkqai:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from data_generation to user-MZ73-LM1-000"
        run_rsync "${grids_options[@]}" "dgx1:${workspace}/data/grids_dft/" "${workspace}/data/grids_dft/"
        echo "copy grids_dft from user-MZ73-LM1-000 to hkqai"
        run_rsync "${grids_options[@]}" "${workspace}/data/grids_dft/" "dgx1:${workspace}/data/grids_dft"
        echo "copy grids_dft from user-MZ73-LM1-000 to data_generation"
        run_rsync "${grids_options[@]}" "${workspace}/data/grids_dft/" "hkqai:${workspace}/data/grids_dft"
        ;;
    *)
        echo "Error: unrecognized hostname: ${current_host}" >&2
        exit 1
        ;;
    esac
else
    echo backup grids_dft
    echo "Directory ~/workspace/2025.1/data/grids_dft exists. Proceeding with rsync."
    run_rsync "${grids_options[@]}" "dgx1:${workspace}/data/grids_dft/" "${backup}/data/grids_dft"
    run_rsync "${grids_options[@]}" "hkqai:${workspace}/data/grids_dft/" "${backup}/data/grids_dft"
fi
