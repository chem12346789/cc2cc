#!/usr/bin/env bash
workspace=/home/chenzihao/workspace/cc2cc_test5
backup=~/workspace/2025.1
checkpoint_options=(-Pauv --exclude 'trash' --exclude 'backup' --exclude 'saved')
data_directories=(grids_dft test)
grids_options=(-Pauv)
train_log_options=(-Pauv --exclude '*/' --include '/train*.log' --include '/train*.err' --exclude '*')
all_servers=(hkqai dgx1 dgx2 h200 data_generation)
training_servers=(hkqai dgx1 dgx2 h200)
omitted_servers=()
connection_error_servers=()

usage() {
    echo "Usage: $0 [--omit SERVER[,SERVER...]]..."
    echo "Environment: OMIT_SERVERS='server1,server2' (comma- or space-separated)"
}

is_omitted_server() {
    local target="$1"
    local server
    ((${#omitted_servers[@]} == 0)) && return 1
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
    read -r -a parts <<<"${spec//$'\n'/ }"
    for server in "${parts[@]}"; do
        if [[ -n ${server} ]] && ! is_omitted_server "${server}"; then
            omitted_servers+=("${server}")
        fi
    done
}

if [[ -n ${OMIT_SERVERS:-} ]]; then
    add_omitted_servers "${OMIT_SERVERS}"
fi

while (($# > 0)); do
    case "$1" in
    --omit)
        if (($# < 2)) || [[ -z ${2//[,[:space:]]/} || $2 == -* ]]; then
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
    -h | --help)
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

if ((${#omitted_servers[@]} > 0)); then
    echo "Omitting servers: ${omitted_servers[*]}"
fi

record_connection_error() {
    local target="$1"
    local server
    if ((${#connection_error_servers[@]} > 0)); then
        for server in "${connection_error_servers[@]}"; do
            [[ ${server} == "${target}" ]] && return 0
        done
    fi
    connection_error_servers+=("${target}")
}

run_rsync() {
    local args=("$@")
    local count=${#args[@]}
    local endpoint server remote_server=""
    if ((count >= 2)); then
        for endpoint in "${args[count - 2]}" "${args[count - 1]}"; do
            if [[ ${endpoint} == *:* && ${endpoint} != /* && ${endpoint} != ./* && ${endpoint} != ../* ]]; then
                server="${endpoint%%:*}"
                server="${server#*@}"
                remote_server="${server}"
                if is_omitted_server "${server}"; then
                    echo "Skipping sync with omitted server: ${server}"
                    return 0
                fi
            fi
        done
    fi

    local status=0
    rsync "$@" || status=$?
    if ((status != 0)); then
        case "${status}" in
        10 | 12 | 30 | 35 | 255)
            echo "Error: connection failed with ${remote_server:-remote} (rsync exit ${status})." >&2
            if [[ -n ${remote_server} ]]; then
                record_connection_error "${remote_server}"
            fi
            ;;
        *)
            echo "Warning: rsync exited with status ${status} for ${remote_server:-local}." >&2
            ;;
        esac
    fi
    return "${status}"
}

sync_directory() {
    local label="$1"
    local rel_path="$2"
    local self_server="$3"
    shift 3

    local options=()
    while (($# > 0)) && [[ $1 != "--" ]]; do
        options+=("$1")
        shift
    done
    shift

    local peers=()
    local server
    for server in "$@"; do
        [[ ${server} == "${self_server}" ]] && continue
        if [[ ${rel_path%%/*} == data && ((${self_server} == h200 && ${server} != data_generation) || (${server} == h200 && ${self_server} != data_generation)) ]]; then
            continue
        fi
        peers+=("${server}")
    done
    ((${#peers[@]} == 0)) && return 0

    for server in "${peers[@]}"; do
        if is_omitted_server "${server}"; then
            echo "Skipping ${label} sync with omitted server: ${server}"
            continue
        fi
        echo "Syncing ${label} from ${server} to ${self_server}"
        run_rsync "${options[@]}" "${server}:${workspace}/${rel_path}/" "${workspace}/${rel_path}/"
    done
    for server in "${peers[@]}"; do
        if is_omitted_server "${server}"; then
            continue
        fi
        echo "Syncing ${label} from ${self_server} to ${server}"
        run_rsync "${options[@]}" "${workspace}/${rel_path}/" "${server}:${workspace}/${rel_path}/"
    done
}

if [[ -n $SSH_CONNECTION ]]; then
    current_host="$(hostname)"
    case "${current_host}" in
    "manage.hkcorp.internal" | "manage")
        self_server="hkqai"
        ;;
    "dgxa100svr01" | "dgxa100svr01".*)
        self_server="dgx1"
        ;;
    "dgxa100svr02" | "dgxa100svr02".*)
        self_server="dgx2"
        ;;
    "h200" | "h200".* | "sz-h200" | "sz-h200".*)
        self_server="h200"
        ;;
    "user-MZ73-LM1-000" | "user-MZ73-LM1-000".*)
        self_server="data_generation"
        ;;
    *)
        echo "Error: unrecognized hostname: ${current_host}" >&2
        exit 1
        ;;
    esac

    echo "Syncing files from ${self_server} (${current_host})"

    for directory in validate validate_hkqai validate_hkqai_done; do
        sync_directory "${directory}" "${directory}" "${self_server}" -Pauv -- "${all_servers[@]}"
    done

    if [[ ${self_server} != "data_generation" ]]; then
        sync_directory "training logs" "log" "${self_server}" "${train_log_options[@]}" -- "${training_servers[@]}"
        sync_directory "checkpoints" "checkpoints" "${self_server}" "${checkpoint_options[@]}" -- "${training_servers[@]}"
    fi

    for directory in "${data_directories[@]}"; do
        sync_directory "${directory}" "data/${directory}" "${self_server}" "${grids_options[@]}" -- "${all_servers[@]}"
    done
else
    for directory in "${data_directories[@]}"; do
        echo "Backing up data/${directory} to ${backup}/data/${directory}"
        for server in dgx1 hkqai data_generation; do
            run_rsync "${grids_options[@]}" "${server}:${workspace}/data/${directory}/" "${backup}/data/${directory}"
        done
    done
fi

if ((${#connection_error_servers[@]} > 0)); then
    echo "Error: connection failed for server(s): ${connection_error_servers[*]}" >&2
    exit 1
fi
