#!/bin/bash

# =========================
# Run selection
# =========================
export TRAIN_NOLOCK=0
if [[ $# -eq 1 && $1 == --nolock ]]; then
	export TRAIN_NOLOCK=1
elif [[ $# -ne 0 ]]; then
	echo "Usage: $0 [--nolock]" >&2
	exit 2
fi

export SEED="${SEED:-1}"
export SPLIT_CONFIG="${SPLIT_CONFIG:-mol1_add.json}"
export EPOCH="${EPOCH:-10250}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-7}"
# export SPLIT_CONFIG="mol2_ex_add.json"
# export SPLIT_CONFIG="test.json"
# export SPLIT_CONFIG="mini.json"

# =========================
# Model and checkpoint
# =========================
export MODEL="${MODEL:-transformer+dense_mix_e3nn_4_correct}"
if [ "${MODEL}" = "vv10" ]; then
	export MODEL="transformer+dense_mix_e3nn_4_vv10"
elif [ "${MODEL}" = "gate" ]; then
	export MODEL="transformer+dense_mix_e3nn_4_gate"
fi
# export MODEL="transformer+dense_mix_e3nn_4_correct_cube5"

# =========================
# Data and targets
# =========================
export DATASET="gmtkn-def2"
export BASIS_ARGS="def2-QZVPPD"
export BASELINE="${BASELINE:-b3lyp}"

# export RHO_INPUT="dft"
# export RHO_INPUT="dft_scf_vv10"
# Post-DFT VV10 was previously named dft_vv10.
export RHO_INPUT="${RHO_INPUT:-dft_post_vv10}"
# export RHO_INPUT="zmp"
# export RHO_INPUT="zmp_vv10"

export MOL0_WEIGHTING="${MOL0_WEIGHTING:-4}"
export APPEND_MOL0="${APPEND_MOL0:-9}"
export MOL0_NEUTRAL_ONLY="${MOL0_NEUTRAL_ONLY:-0}"
export IF_NATM_WEIGHT="${IF_NATM_WEIGHT:-1}"
export RELATIVE_WEIGHT_EPSILON="${RELATIVE_WEIGHT_EPSILON:-1e-10}"

export OUTPUT_ARG="--output_target tol_delta_grids"
# export OUTPUT_ARG="--output_target b3lyp"

# =========================
# Loss terms
# =========================
export IF_ATOMIC="${IF_ATOMIC:-1}"
export IF_GRAD="${IF_GRAD:-1}"
export IF_ABS="${IF_ABS:-1}"
export IF_ZMP_RESPONSE="${IF_ZMP_RESPONSE:-0}"
export LOSS_MULTIPLIER_ZMP_RESPONSE="${LOSS_MULTIPLIER_ZMP_RESPONSE:-1}"
export IF_ZMP_OV="${IF_ZMP_OV:-0}"
export LOSS_MULTIPLIER_ZMP_OV="${LOSS_MULTIPLIER_ZMP_OV:-1}"
export ZMP_OV_BLOCK_SIZE="${ZMP_OV_BLOCK_SIZE:-256}"
export ZMP_OV_AO_BACKEND="${ZMP_OV_AO_BACKEND:-pyscf}"

export ENE_ARG="--loss_multiplier_ene 1 --if_relative_weight_ene 1"
export ATOMIC_ARG="--loss_multiplier_atomic 1 --if_relative_weight_atomic 1 --if_atomic ${IF_ATOMIC}"
export GRAD_ARG="--loss_multiplier_grad 1 --if_relative_weight_grad 0 --if_grad ${IF_GRAD}"
export ABS_ARG="--loss_multiplier_abs 0.01 --if_relative_weight_abs 0 --if_abs ${IF_ABS}"
export LOSS_ARGS="--normal_type L1Loss"
# export LOSS_ARGS="--loss_type L1Loss --normal_type L1Loss"

# =========================
# Optimizer and scheduler
# =========================
export LEARNING_RATE="${LEARNING_RATE:-3e-4}"
export COSINE_ETA_MIN_EFFECTIVE="${COSINE_ETA_MIN_EFFECTIVE:-1e-8}"
# export COSINE_ETA_MIN_RATIO="1e-3"
# export COSINE_ETA_MIN_EFFECTIVE=$(awk -v lr="${LEARNING_RATE}" -v ratio="${COSINE_ETA_MIN_RATIO}" 'BEGIN { printf "%.12g", lr * ratio }')

export WEIGHT_DECAY="${WEIGHT_DECAY:-1e-12}"
export MAX_NORM="${MAX_NORM:-1}"
# export SCHEDULER="--optimizer AdamW --scheduler constant"
# export SCHEDULER="--optimizer AdamW --scheduler cosine_warm --cosine_eta_min ${COSINE_ETA_MIN_EFFECTIVE} --cosine_T 1500 --cosine_T_mult 1"
# export SCHEDULER="--optimizer Muon --muon_lr 2e-2 --scheduler cosine_warm --cosine_eta_min ${COSINE_ETA_MIN_EFFECTIVE} --cosine_T 160 --cosine_T_mult 2"
export SCHEDULER="--optimizer AdamW --scheduler cosine_warm --cosine_eta_min ${COSINE_ETA_MIN_EFFECTIVE} --cosine_T 160 --cosine_T_mult 2"

# =========================
# Hardware and environment
# =========================
SCRIPT_DIR="scripts"
source "${SCRIPT_DIR}/__lib__/runtime.sh" || exit 1
source "${SCRIPT_DIR}/__lib__/test_job.sh" || exit 1
require_training_runtime || exit 1

export NUMBER_OF_GPU=1

if [ ${NUMBER_OF_GPU} -gt 1 ]; then
	export DISTRIBUTED="--distributed 1"
else
	export DISTRIBUTED="--distributed 0"
fi

set_gpu_numa_node || exit 1

export THREADS_PER_GPU=4
export NUMBER_OF_THREADS=$((NUMBER_OF_GPU * THREADS_PER_GPU))
export TORCHINDUCTOR_COMPILE_THREADS=${NUMBER_OF_THREADS}

export OMP_NUM_THREADS=${NUMBER_OF_THREADS}
export MKL_NUM_THREADS=${NUMBER_OF_THREADS}
export NUMEXPR_NUM_THREADS=${NUMBER_OF_THREADS}
export OPENBLAS_NUM_THREADS=${NUMBER_OF_THREADS}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

export LOG_DIR="log"
mkdir -p "${LOG_DIR}"

train_run() {
	set -e

	local train_args=(
		${DISTRIBUTED}
		--model "${MODEL}"
		${LOAD_MODEL_ARGS}
		--save_dir "atom-${PID_THIS_RUN}"
		--seed "${SEED}"
		--epoch "${EPOCH}"
		--eval_step 5
		--max_norm "${MAX_NORM}"
		--baseline "${BASELINE}"
		--rho_input "${RHO_INPUT}"
		${OUTPUT_ARG}
		--precision float64
		--lr "${LEARNING_RATE}"
		--weight_decay "${WEIGHT_DECAY}"
		${SCHEDULER}
		--dataset "${DATASET}"
		--basis "${BASIS_ARGS}"
		--split_config "${SPLIT_CONFIG}"
		--mol0_weighting "${MOL0_WEIGHTING}"
		--append_mol0 "${APPEND_MOL0}"
		--mol0_neutral_only "${MOL0_NEUTRAL_ONLY}"
		--if_natm_weight "${IF_NATM_WEIGHT}"
		--relative_weight_epsilon "${RELATIVE_WEIGHT_EPSILON}"
		${LOSS_ARGS}
		${ENE_ARG}
		${GRAD_ARG}
		${ATOMIC_ARG}
		${ABS_ARG}
		--if_zmp_response "${IF_ZMP_RESPONSE}"
		--loss_multiplier_zmp_response "${LOSS_MULTIPLIER_ZMP_RESPONSE}"
		--if_zmp_ov "${IF_ZMP_OV}"
		--loss_multiplier_zmp_ov "${LOSS_MULTIPLIER_ZMP_OV}"
		--zmp_ov_block_size "${ZMP_OV_BLOCK_SIZE}"
		--zmp_ov_ao_backend "${ZMP_OV_AO_BACKEND}"
	)

	echo "Training run ${PID_THIS_RUN}"
	echo "Model: ${MODEL}"
	echo "Baseline: ${BASELINE}"
	echo "Rho input: ${RHO_INPUT}"
	echo "ZMP response loss: ${IF_ZMP_RESPONSE}, multiplier: ${LOSS_MULTIPLIER_ZMP_RESPONSE}"
	echo "ZMP OV loss: ${IF_ZMP_OV}, multiplier: ${LOSS_MULTIPLIER_ZMP_OV}, tile size: ${ZMP_OV_BLOCK_SIZE}"
	echo "ZMP AO backend: ${ZMP_OV_AO_BACKEND}"
	echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES}"
	echo "LR: ${LEARNING_RATE}"
	echo "Cosine eta_min ratio (--cosine_eta_min): ${COSINE_ETA_MIN_RATIO}"
	echo "Cosine eta_min effective absolute LR (after parser scaling): ${COSINE_ETA_MIN_EFFECTIVE}"
	echo "Weight decay: ${WEIGHT_DECAY}"
	echo "Scheduler: ${SCHEDULER}"
	echo "Seed: ${SEED}"
	echo "Epoch limit: ${EPOCH}"
	echo "Split config: ${SPLIT_CONFIG}"
	echo "Mol0 neutral only: ${MOL0_NEUTRAL_ONLY}"
	echo "Natm data weighting: ${IF_NATM_WEIGHT}"

	if [[ ${TRAIN_NOLOCK} == 1 ]]; then
		echo "Skipping launcher lock and GPU idle check (--nolock)."
	else
		# Serialize runs sharing this log directory so their CUDA markers cannot deadlock.
		echo "Waiting for launcher lock on GPU ${CUDA_VISIBLE_DEVICES}..."
		exec 9>"${LOG_DIR}/gpu-${CUDA_VISIBLE_DEVICES}.lock"
		flock 9

		"${PYTHON_BIN}" -u - <<'PY'
import os
import subprocess
import time

import torch

gpu = os.environ["CUDA_VISIBLE_DEVICES"]
pid = os.getpid()
# Keep a tiny CUDA allocation alive so the pending run is visible in nvidia-smi.
marker = torch.ones(1, dtype=torch.float64, device="cuda:0")
marker.add_(1)
torch.cuda.synchronize(device="cuda:0")
print(f"GPU {gpu}: waiting with CUDA marker PID {pid} (not an exclusive reservation).")

while True:
    result = subprocess.run(
        [
            "nvidia-smi",
            f"--id={gpu}",
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    other_pids = {
        int(line.strip()) for line in result.stdout.splitlines() if line.strip()
    } - {pid}
    if not other_pids:
        print(f"GPU {gpu}: no other compute processes; releasing marker and starting training.")
        break
    print(f"GPU {gpu}: occupied by PIDs {sorted(other_pids)}; checking again in 60 seconds.")
    time.sleep(60)
PY
	fi

	local -a numa_prefix=()
	if [[ -n "${NUMA_NODE:-}" ]]; then
		numa_prefix=(numactl "--cpunodebind=${NUMA_NODE}" "--preferred=${NUMA_NODE}")
	fi
	OMP_WAIT_POLICY=PASSIVE "${numa_prefix[@]}" "${TORCHRUN_PATH}" \
		--standalone --nnodes=1 --nproc_per_node="${NUMBER_OF_GPU}" --master_port=61235 \
		train.py "${train_args[@]}"
	echo DONE
}
export -f train_run

export PID_THIS_RUN=$$
echo "Starting train script with PID ${PID_THIS_RUN}..."
nohup bash -c "train_run" >"${LOG_DIR}/train-${PID_THIS_RUN}.log" 2>"${LOG_DIR}/train-${PID_THIS_RUN}.err" &
echo $! >>"${LOG_DIR}/save_pid.txt"
