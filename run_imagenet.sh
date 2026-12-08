#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL="${1:-}"

case "${MODEL}" in
    S|s|vits|vit-s|vit_s)
        PRESET="S"
        CONFIG="${ROOT}/configs/vit_s_imagenet1k_repo_aror.yaml"
        DEFAULT_ACCUMULATION=1
        DEFAULT_NUM_BLOCKS=6
        DEFAULT_ALPHA_MIN=0.8
        RUN_PREFIX="imagenet1k_vits_aror"
        ;;
    B|b|vitb|vit-b|vit_b)
        PRESET="B"
        CONFIG="${ROOT}/configs/vit_b_imagenet1k_repo_aror.yaml"
        DEFAULT_ACCUMULATION=4
        DEFAULT_NUM_BLOCKS=12
        DEFAULT_ALPHA_MIN=0.9
        RUN_PREFIX="imagenet1k_vitb_aror"
        ;;
    *)
        echo "Usage: $0 {S|B}" >&2
        echo >&2
        echo "ViT-S:" >&2
        echo "  LOCAL_IMAGENET_ROOT=/path/to/CLS-LOC \\" >&2
        echo "  TORCHVISION_IMAGENET_INDEX=/path/to/index \\" >&2
        echo "  bash $0 S" >&2
        echo >&2
        echo "ViT-B:" >&2
        echo "  LOCAL_IMAGENET_ROOT=/path/to/CLS-LOC \\" >&2
        echo "  TORCHVISION_IMAGENET_INDEX=/path/to/index \\" >&2
        echo "  bash $0 B" >&2
        exit 2
        ;;
esac

NUM_GPUS="${NUM_GPUS:-4}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-4096}"
GRAD_ACCUMULATE_STEPS="${GRAD_ACCUMULATE_STEPS:-${DEFAULT_ACCUMULATION}}"
SEED="${SEED:-0}"

LOCAL_IMAGENET_ROOT="${LOCAL_IMAGENET_ROOT:-}"
TORCHVISION_IMAGENET_INDEX="${TORCHVISION_IMAGENET_INDEX:-}"

RUN_TAG="${RUN_TAG:-${RUN_PREFIX}_seed${SEED}}"
RESULT_DIR="${RESULT_DIR:-${ROOT}/results/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/${RUN_TAG}}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/train.log}"

die() {
    echo "[ERROR] $*" >&2
    exit 1
}

[[ -n "${LOCAL_IMAGENET_ROOT}" ]] \
    || die "Set LOCAL_IMAGENET_ROOT to ILSVRC/Data/CLS-LOC"
[[ -d "${LOCAL_IMAGENET_ROOT}" ]] \
    || die "ImageNet path does not exist: ${LOCAL_IMAGENET_ROOT}"
[[ -n "${TORCHVISION_IMAGENET_INDEX}" ]] \
    || die "Set TORCHVISION_IMAGENET_INDEX"
[[ -d "${TORCHVISION_IMAGENET_INDEX}" ]] \
    || die "Index path does not exist: ${TORCHVISION_IMAGENET_INDEX}"
[[ -f "${CONFIG}" ]] || die "Missing config: ${CONFIG}"

denominator=$((NUM_GPUS * GRAD_ACCUMULATE_STEPS))
if ((GLOBAL_BATCH_SIZE % denominator != 0)); then
    die "GLOBAL_BATCH_SIZE must be divisible by NUM_GPUS × GRAD_ACCUMULATE_STEPS"
fi
LOCAL_BATCH_SIZE=$((GLOBAL_BATCH_SIZE / denominator))

if [[ -d "${RESULT_DIR}" ]] && \
   [[ -n "$(find "${RESULT_DIR}" -mindepth 1 -print -quit 2>/dev/null)" ]]; then
    die "Result directory is not empty: ${RESULT_DIR}"
fi

mkdir -p "${RESULT_DIR}" "${LOG_DIR}"

export LOCAL_IMAGENET_ROOT
export TORCHVISION_IMAGENET_INDEX

export DATALOADER_WORKERS="${DATALOADER_WORKERS:-16}"
export EVAL_DATALOADER_WORKERS="${EVAL_DATALOADER_WORKERS:-4}"
export DATALOADER_PREFETCH_FACTOR="${DATALOADER_PREFETCH_FACTOR:-1}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

export RIEMANN_Q="${RIEMANN_Q:-0.5}"
export RIEMANN_RHO="${RIEMANN_RHO:-0.5}"
export RIEMANN_GROUPS="${RIEMANN_GROUPS:-6}"
export RIEMANN_STAT="${RIEMANN_STAT:-second_moment}"
export RIEMANN_LAYOUT="${RIEMANN_LAYOUT:-contiguous}"
export RIEMANN_DETACH="${RIEMANN_DETACH:-1}"
export RIEMANN_UPDATE_MODE="${RIEMANN_UPDATE_MODE:-ambient}"

export RIEMANN_METRIC_MODE="${RIEMANN_METRIC_MODE:-multiscale}"
export RIEMANN_SCALES="${RIEMANN_SCALES:-2,6}"
export RIEMANN_FUSION="${RIEMANN_FUSION:-arithmetic}"
export RIEMANN_SCALE_WEIGHTS="${RIEMANN_SCALE_WEIGHTS:-0.5,0.5}"

export RIEMANN_APPLY_MODE="${RIEMANN_APPLY_MODE:-all}"
export RIEMANN_RHO_MODE="${RIEMANN_RHO_MODE:-fixed}"
export RIEMANN_METRIC_MIN="${RIEMANN_METRIC_MIN:-0.25}"
export RIEMANN_METRIC_MAX="${RIEMANN_METRIC_MAX:-4.0}"

export IDENTITY_DECAY_ENABLE="${IDENTITY_DECAY_ENABLE:-1}"
export IDENTITY_DECAY_SCHEDULE="${IDENTITY_DECAY_SCHEDULE:-linear}"
export IDENTITY_DECAY_INDEX_MODE="${IDENTITY_DECAY_INDEX_MODE:-residual}"
export IDENTITY_DECAY_CONNECTIONS_PER_BLOCK="${IDENTITY_DECAY_CONNECTIONS_PER_BLOCK:-2}"

export RIEMANN_NUM_BLOCKS="${RIEMANN_NUM_BLOCKS:-${DEFAULT_NUM_BLOCKS}}"
export IDENTITY_DECAY_ALPHA_MIN="${IDENTITY_DECAY_ALPHA_MIN:-${DEFAULT_ALPHA_MIN}}"

echo "============================================================"
echo "ViT-${PRESET} ImageNet-1K"
echo "============================================================"
echo "GPUs             : ${NUM_GPUS}"
echo "Global batch     : ${GLOBAL_BATCH_SIZE}"
echo "Accumulation     : ${GRAD_ACCUMULATE_STEPS}"
echo "Local batch/GPU  : ${LOCAL_BATCH_SIZE}"
echo "AROR blocks      : ${RIEMANN_NUM_BLOCKS}"
echo "Alpha minimum    : ${IDENTITY_DECAY_ALPHA_MIN}"
echo "Results          : ${RESULT_DIR}"
echo "Log              : ${LOG_FILE}"
echo "============================================================"

cd "${ROOT}"

torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node="${NUM_GPUS}" \
    train_classifier.py \
    --config_file "${CONFIG}" \
    --model vit \
    --preset "${PRESET}" \
    --residual_connection orthogonal \
    --orthogonal_method riemann_group \
    --global_batch_size "${GLOBAL_BATCH_SIZE}" \
    --grad_accumulate_steps "${GRAD_ACCUMULATE_STEPS}" \
    --seed "${SEED}" \
    --log_backend csv \
    --results_dir "${RESULT_DIR}" \
    2>&1 | tee "${LOG_FILE}"
