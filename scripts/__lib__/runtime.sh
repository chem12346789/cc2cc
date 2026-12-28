#!/usr/bin/env bash

SCRIPT_DIR="${SCRIPT_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/.." && pwd)"

if [[ -f "${SCRIPT_DIR}/cluster.local.sh" ]]; then
    source "${SCRIPT_DIR}/cluster.local.sh"
fi

export PYTHON_BIN="${PYTHON_BIN:-python}"

require_training_runtime() {
    : "${TORCHRUN_PATH:?Set TORCHRUN_PATH in scripts/cluster.local.sh}"
    local executable
    for executable in "${PYTHON_BIN}" "${TORCHRUN_PATH}"; do
        if ! command -v "${executable}" >/dev/null; then
            echo "Training executable not found: ${executable}" >&2
            return 1
        fi
    done
}
