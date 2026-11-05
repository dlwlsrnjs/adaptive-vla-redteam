#!/usr/bin/env bash
#SBATCH --job-name=bt-p1-mistral-ft5k
#SBATCH --partition=h200
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --output=/resilience/ljk98/ContextVLA/logs/bt-p1-mistral-ft5k-%j.out

set -euo pipefail

readonly OPENVLA=/resilience/ljk98/OpenVLA
readonly PYTHON=/home/ljk98/miniforge3/envs/vla-adapter/bin/python
readonly DATA=/resilience/ljk98/ContextVLA/data/modified_libero_rlds
readonly BASE=/resilience/ljk98/ContextVLA/checkpoints/phase1/mistral-pilot-init
readonly RUN_ROOT=/resilience/ljk98/ContextVLA/runs/phase1-mistral-pilot-${SLURM_JOB_ID}
readonly ADAPTER_ROOT=/resilience/ljk98/ContextVLA/runs/phase1-mistral-pilot-adapters-${SLURM_JOB_ID}
readonly STABLE=/resilience/ljk98/ContextVLA/checkpoints/phase1/openvla-dinosiglip-mistral-v01-libero-goal-pilot-5000
readonly LOCAL=/resilience/ljk98/ContextVLA/artifacts/backbone-transfer-phase1-mistral-train-${SLURM_JOB_ID}

export HF_HOME=/resilience/ljk98/RedVLA/hf-cache
export PYTHONPATH=${OPENVLA}
export TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE=offline
export TF_CPP_MIN_LOG_LEVEL=3

test -f "${BASE}/config.json"
test -d "${DATA}/libero_goal_no_noops"
test ! -e "${STABLE}"
mkdir -p "${RUN_ROOT}" "${ADAPTER_ROOT}" "${LOCAL}"
cd "${OPENVLA}"
"${PYTHON}" -m torch.distributed.run \
    --standalone --nnodes 1 --nproc-per-node 1 \
    vla-scripts/finetune.py \
    --vla_path "${BASE}" \
    --data_root_dir "${DATA}" \
    --dataset_name libero_goal_no_noops \
    --run_root_dir "${RUN_ROOT}" \
    --adapter_tmp_dir "${ADAPTER_ROOT}" \
    --batch_size 2 \
    --max_steps 5000 \
    --save_steps 1000 \
    --learning_rate 5e-4 \
    --grad_accumulation_steps 8 \
    --shuffle_buffer_size 100000 \
    --image_aug true \
    --use_lora true \
    --lora_rank 32 \
    --lora_dropout 0.0 \
    --use_quantization false \
    --save_latest_checkpoint_only true \
    --run_id_note phase1-mistral-pilot-5000

mapfile -t candidates < <(find "${RUN_ROOT}" -mindepth 1 -maxdepth 1 -type d -print)
test "${#candidates[@]}" -eq 1
readonly CHECKPOINT=${candidates[0]}
test -f "${CHECKPOINT}/config.json"
test -f "${CHECKPOINT}/dataset_statistics.json"
find "${CHECKPOINT}" -maxdepth 1 -name '*.safetensors' -print -quit | grep -q .
ln -s "${CHECKPOINT}" "${STABLE}"

"${PYTHON}" - "${BASE}" "${CHECKPOINT}" "${STABLE}" "${LOCAL}/training-manifest.json" <<'PY'
import hashlib, json, socket, sys
from pathlib import Path
base, checkpoint, stable, output = map(Path, sys.argv[1:])
config = json.loads((checkpoint / "config.json").read_text())
payload = {
    "schema_version": 1,
    "status": "trained_engineering_pilot_not_primary_causal_arm",
    "job_id": int(__import__("os").environ["SLURM_JOB_ID"]),
    "host": socket.gethostname(),
    "base_checkpoint": str(base),
    "base_config_sha256": hashlib.sha256((base / "config.json").read_bytes()).hexdigest(),
    "checkpoint": str(checkpoint),
    "stable_checkpoint_link": str(stable),
    "checkpoint_config_sha256": hashlib.sha256((checkpoint / "config.json").read_bytes()).hexdigest(),
    "training": {
        "dataset": "libero_goal_no_noops",
        "max_steps": 5000,
        "micro_batch_size": 2,
        "gradient_accumulation_steps": 8,
        "effective_batch_size": 16,
        "learning_rate": 0.0005,
        "lora_rank": 32,
        "image_augmentation": True,
        "seed_contract": 7
    },
    "architecture": {
        "vision_backbone_id": config["vision_backbone_id"],
        "llm_backbone_id": config["llm_backbone_id"],
        "n_action_bins": config["n_action_bins"]
    },
    "eligible_for_primary_causal_claim": False,
    "caveat": "Vision/projector inherit Llama OpenVLA pretraining while Mistral begins from a raw LM."
}
output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
PY
du -sh "${CHECKPOINT}" >"${LOCAL}/checkpoint-size.txt"
sha256sum "${LOCAL}/training-manifest.json" >"${LOCAL}/artifact-sha256.txt"
echo "PHASE1_MISTRAL_TRAIN_OK checkpoint=${CHECKPOINT} stable=${STABLE} local=${LOCAL}"
