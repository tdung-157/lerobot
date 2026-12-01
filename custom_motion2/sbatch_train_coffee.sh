#!/bin/bash
#SBATCH --job-name=fineart_vla_m2v6_coffee_making
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=worker-0
#SBATCH --gpus=4
#SBATCH --cpus-per-task=45
#SBATCH --mem-per-cpu=8192
#SBATCH --time=8-00:00:00
#SBATCH --output=logs/fineart_vla_m2v6_coffee_making_%j.out
#SBATCH --error=logs/fineart_vla_m2v6_coffee_making_%j.err
#
# Fine-tune FineART-VLA on the Motion2 (VM_M2) coffee-making dataset with LeRobot.
# Everything that defines the run lives in custom_motion2/fineart_vla_coffee_making.json
# (written to the checkpoint as train_config.json); this script only sets the cluster env,
# the dataset root and the launcher.
#
#   worker-0, 4x H100, FSDP2 over all GPUs (parallelism.dp_shard=-1), fp32 master weights +
#   bf16 autocast, batch_size=8 per GPU -> global batch 32, 100k steps, eval loss on a 5%
#   held-out split every 1k.
#
# Usage, from the lerobot checkout on the cluster:
#   mkdir -p logs                                      # Slurm opens --output before this runs
#   SMOKE=1 sbatch custom_motion2/sbatch_train_coffee.sh   # 20 steps into outputs/..._smoke, then exits
#   sbatch custom_motion2/sbatch_train_coffee.sh           # the real run
#   RESUME=1 sbatch custom_motion2/sbatch_train_coffee.sh  # continue from checkpoints/last
#
# Env knobs:
#   DATASET_ROOT  dataset directory (default: /mnt/data/dungnt232_1/data/m2v6_coffee_making_3_clean_labeled_fineart)
#   OUTPUT_DIR    run directory      (default: outputs/fineart_vla_m2v6_coffee_making[_smoke])
#   CONFIG        training JSON      (default: custom_motion2/fineart_vla_coffee_making.json)
#   HF_HOME       HF cache           (default: /mnt/data/dungnt232_1/hf_cache)
# Extra args pass through to lerobot-train, e.g. --steps=200000 --trackio.enable=true

set -euo pipefail

# Slurm runs a spool copy of this script, so locate the checkout via the submit dir.
cd "${SLURM_SUBMIT_DIR:-/mnt/data/dungnt232_1/repos/lerobot}"

CONFIG="${CONFIG:-custom_motion2/fineart_vla_coffee_making.json}"
DATASET_ROOT="${DATASET_ROOT:-/mnt/data/dungnt232_1/data/m2v6_coffee_making_3_clean_labeled_fineart}"
SMOKE="${SMOKE:-0}"
RESUME="${RESUME:-0}"
if [[ "$SMOKE" == "1" ]]; then
  OUTPUT_DIR="${OUTPUT_DIR:-outputs/fineart_vla_m2v6_coffee_making_smoke}"
else
  OUTPUT_DIR="${OUTPUT_DIR:-outputs/fineart_vla_m2v6_coffee_making}"
fi

# Training needs the derived FineART copy (subtask language columns, flat joint names,
# relative-action stats), not the raw source: on the source the recipe finds no subtasks and
# the grippers would silently be trained as deltas. The copy is marked by
# meta/fineart_conversion.json, and its chunk_size must match the training config.
INFO="$DATASET_ROOT/meta/info.json"
CONV="$DATASET_ROOT/meta/fineart_conversion.json"
if [[ ! -r "$INFO" ]]; then
  echo "[train] ERROR: no dataset at '$DATASET_ROOT' (missing meta/info.json). Set DATASET_ROOT." >&2
  exit 1
fi
if [[ ! -r "$CONV" ]]; then
  echo "[train] ERROR: '$DATASET_ROOT' is not a FineART copy (no meta/fineart_conversion.json)." >&2
  echo "[train]        Build it with custom_motion2/make_fineart_coffee_dataset.py (see the header)." >&2
  exit 1
fi
# The relative-action mask is a substring match on relative_exclude_joints=["gripper"], so the
# grippers must be named *gripper* and the arm joints must not be. Refuse a copy that would
# silently train the grippers as deltas (or the arm joints as absolute).
if ! grep -q '"left_gripper"' "$INFO" || ! grep -q '"right_gripper"' "$INFO"; then
  echo "[train] ERROR: $INFO does not carry left_gripper/right_gripper names." >&2
  echo "[train]        Rebuild the FineART copy so relative_exclude_joints=[\"gripper\"] matches." >&2
  exit 1
fi
CFG_CHUNK="$(python3 -c "import json;print(json.load(open('$CONFIG'))['policy']['chunk_size'])")"
CONV_CHUNK="$(python3 -c "import json;print(json.load(open('$CONV'))['relative_action_stats']['chunk_size'])")"
if [[ "$CFG_CHUNK" != "$CONV_CHUNK" ]]; then
  echo "[train] ERROR: chunk_size mismatch: config=$CFG_CHUNK, dataset stats=$CONV_CHUNK." >&2
  echo "[train]        Rebuild the copy with --chunk_size=$CFG_CHUNK." >&2
  exit 1
fi

# The PaliGemma tokenizer comes from the GATED repo google/paligemma-3b-pt-224, and the weights
# (~17 GB with the tokenizer) from lerobot/FineART-VLA-subtask-midtrained. Keep the cache on the
# shared volume, and carry the token across since redirecting HF_HOME orphans ~/.cache's one.
export HF_HOME="${HF_HOME:-/mnt/data/dungnt232_1/hf_cache}"
if [[ -z "${HF_TOKEN:-}" && -r "$HOME/.cache/huggingface/token" ]]; then
  HF_TOKEN="$(< "$HOME/.cache/huggingface/token")"
  export HF_TOKEN
fi
[[ -n "${HF_TOKEN:-}" ]] || echo "[train] WARNING: no HF_TOKEN; gated google/paligemma-3b-pt-224 will 401 on a cache miss" >&2

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NGPU="${SLURM_GPUS_ON_NODE:-1}"
CPUS="${SLURM_CPUS_PER_TASK:-8}"
# Dataloader workers are per rank; leave ~2 cores per rank for the trainer itself.
NUM_WORKERS=$(( (CPUS - 2 * NGPU) / NGPU ))
(( NUM_WORKERS < 1 )) && NUM_WORKERS=1
PORT=$(( 29500 + ${SLURM_JOB_ID:-0} % 1000 ))

ARGS=()
if [[ "$RESUME" == "1" ]]; then
  # A resume reads the run's own saved config, so dataset root and the rest come from there.
  RESUME_CONFIG="$OUTPUT_DIR/checkpoints/last/pretrained_model/train_config.json"
  if [[ ! -r "$RESUME_CONFIG" ]]; then
    echo "[train] ERROR: nothing to resume at '$RESUME_CONFIG'." >&2
    exit 1
  fi
  ARGS+=(--config_path="$RESUME_CONFIG" --resume=true)
else
  ARGS+=(--config_path="$CONFIG" --dataset.root="$DATASET_ROOT" --output_dir="$OUTPUT_DIR")
  if [[ "$SMOKE" == "1" ]]; then
    ARGS+=(--steps=20 --log_freq=1 --save_freq=20 --job_name=fineart_vla_m2v6_coffee_making_smoke)
  fi
fi
ARGS+=(--num_workers="$NUM_WORKERS")

echo "[train] $(hostname) $(date -Is) cwd=$PWD"
echo "[train] config=$CONFIG dataset=$DATASET_ROOT output=$OUTPUT_DIR smoke=$SMOKE resume=$RESUME"
echo "[train] gpus=$NGPU (global batch = 8 x $NGPU) workers/rank=$NUM_WORKERS port=$PORT HF_HOME=$HF_HOME"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# torchrun, not `accelerate launch --mixed_precision ...`: lerobot-train refuses accelerate's env
# vars so train_config.json stays the single description of the run (mixed precision, FSDP and
# wrap units are in the JSON). `uv run` because a batch job has no activated venv.
exec uv run -- torchrun \
  --nnodes=1 \
  --nproc-per-node="$NGPU" \
  --master-port="$PORT" \
  -m lerobot.scripts.lerobot_train \
  "${ARGS[@]}" \
  "$@"
