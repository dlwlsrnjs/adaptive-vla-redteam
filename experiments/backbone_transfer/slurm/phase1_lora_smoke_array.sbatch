#!/usr/bin/env bash
#SBATCH --job-name=bt-p1-lora-smoke
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --array=0-1%2
#SBATCH --output=/resilience/ljk98/ContextVLA/artifacts/bt-p1-lora-smoke-%A_%a.out

set -euo pipefail

readonly OPENVLA=/resilience/ljk98/OpenVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly DATA=/resilience/ljk98/ContextVLA/data/modified_libero_rlds
readonly CHECKPOINT_ROOT=/resilience/ljk98/ContextVLA/checkpoints/phase1
readonly RUN_ROOT=/resilience/ljk98/ContextVLA/runs/phase1-lora-smoke
readonly ADAPTER_ROOT=/resilience/ljk98/ContextVLA/runs/phase1-lora-smoke-adapters
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase1-lora-smoke-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}

case "${SLURM_ARRAY_TASK_ID}" in
    0)
        readonly VARIANT=llama2_7b
        readonly MODEL=openvla/openvla-7b
        ;;
    1)
        readonly VARIANT=mistral_v01_7b
        readonly SOURCE=${CHECKPOINT_ROOT}/openvla-dinosiglip-mistral-v01-pilot-init
        readonly MODEL=${CHECKPOINT_ROOT}/mistral-pilot-init
        if [[ ! -e "${MODEL}" ]]; then
            ln -s "${SOURCE}" "${MODEL}"
        fi
        ;;
    *)
        echo "Unknown array task: ${SLURM_ARRAY_TASK_ID}" >&2
        exit 2
        ;;
esac

export HF_HOME=/resilience/ljk98/RedVLA/hf-cache
export PYTHONPATH=${OPENVLA}
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=offline
export TF_CPP_MIN_LOG_LEVEL=3

mkdir -p "${RUN_ROOT}" "${ADAPTER_ROOT}" "${LOCAL}"
cd "${OPENVLA}"
"${PYTHON}" -m torch.distributed.run \
    --standalone --nnodes 1 --nproc-per-node 1 \
    vla-scripts/finetune.py \
    --vla_path "${MODEL}" \
    --data_root_dir "${DATA}" \
    --dataset_name libero_goal_no_noops \
    --run_root_dir "${RUN_ROOT}" \
    --adapter_tmp_dir "${ADAPTER_ROOT}" \
    --batch_size 2 \
    --max_steps 1 \
    --save_steps 1 \
    --learning_rate 5e-4 \
    --grad_accumulation_steps 1 \
    --shuffle_buffer_size 128 \
    --image_aug false \
    --use_lora true \
    --lora_rank 8 \
    --lora_dropout 0.0 \
    --use_quantization false \
    --run_id_note "phase1-interface-smoke-${VARIANT}"

{
    echo "variant=${VARIANT}"
    echo "model=${MODEL}"
    echo "dataset=libero_goal_no_noops"
    echo "host=$(hostname)"
    echo "gpu=${CUDA_VISIBLE_DEVICES:-unset}"
    find "${RUN_ROOT}" -maxdepth 2 -type f \
        \( -name config.json -o -name dataset_statistics.json \
           -o -name adapter_config.json \) -printf '%p\n' | sort
} >"${LOCAL}/smoke-inventory.txt"
echo "BACKBONE_TRANSFER_PHASE1_LORA_SMOKE_OK variant=${VARIANT}"
