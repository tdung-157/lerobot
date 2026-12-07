#!/bin/bash
#SBATCH --job-name=dit_gen_astri_serving
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --nodelist=worker-4
#SBATCH --gpus=2
#SBATCH --cpus-per-task=30
#SBATCH --mem-per-cpu=8192
#SBATCH --time=7-00:00:00
#SBATCH --output=logs/dit_gen_astri_serving_%j.out
#SBATCH --error=logs/dit_gen_astri_serving_%j.err
#
# Multitask DiT on the simulated Astribot serving-coffee dataset (Kronze157/Gen_Astri_serving), one
# language prompt per subtask (task_index = subtask_index, see relabel_tasks_from_subtasks.py).
#
#   worker-4, 2x H100, 15 CPUs and 8 GB per CPU per GPU (cluster rule). DDP via torchrun, bf16 autocast,
#   80 per GPU x 2 GPUs x 2 accumulated micro-batches -> 320 samples per optimizer update (160 per GPU
#   in one pass runs out of memory in CLIP: 160 x 6 images). Absolute joint actions; chunk steps past the
#   current subtask's end hold its last action (--policy.hold_after_subtask_end). Images squashed to
#   240x240, random 224 crop, colour augmentation on the GPU (real-robot target).
#
#   lerobot-train counts `steps` (and save/eval/log frequencies and the LR schedule, warmup included) in
#   MICRO-batches, so with GRAD_ACCUM=2 every count below is doubled: 200k steps = 100k optimizer updates,
#   warmup 2k = 1k updates, a checkpoint every 10k = 5k updates (newest 3 kept), held-out eval on the last
#   5% of episodes every 4k = 2k updates.
#
# Every file the job writes lands under $DATA_HOME=/mnt/data/dungnt232_1, never in $HOME.
#
# Usage, from the lerobot checkout on the cluster (/mnt/data/dungnt232_1/repos/lerobot):
#   mkdir -p logs
#   SMOKE=1 sbatch custom_astribot/sbatch_train_dit_gen_astri.sh   # 30 steps into ..._smoke, then exits
#   sbatch custom_astribot/sbatch_train_dit_gen_astri.sh           # the real run
#   RESUME=1 sbatch custom_astribot/sbatch_train_dit_gen_astri.sh  # continue from checkpoints/last
#
# Env knobs: DATASET_ROOT, OUTPUT_DIR, BATCH_PER_GPU (default 80), GRAD_ACCUM (default 2).
# Extra args pass through to lerobot-train.

set -euo pipefail

DATA_HOME=/mnt/data/dungnt232_1
cd "${SLURM_SUBMIT_DIR:-$DATA_HOME/repos/lerobot}"

DATASET_ROOT="${DATASET_ROOT:-$DATA_HOME/data/gen_astri_serv_data}"
BATCH_PER_GPU="${BATCH_PER_GPU:-80}"
GRAD_ACCUM="${GRAD_ACCUM:-2}"
SMOKE="${SMOKE:-0}"
RESUME="${RESUME:-0}"
RUN_NAME=dit_gen_astri_serving
[[ "$SMOKE" == "1" ]] && RUN_NAME="${RUN_NAME}_smoke"
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_HOME/outputs/lerobot/$RUN_NAME}"

# The prompts must be the subtasks, not the single episode task.
NTASKS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['total_tasks'])" "$DATASET_ROOT/meta/info.json")
if [[ "$NTASKS" -lt 2 ]]; then
  echo "[train] ERROR: $DATASET_ROOT has $NTASKS task(s); run relabel_tasks_from_subtasks.py first." >&2
  exit 1
fi

# --- keep every generated file under $DATA_HOME ---------------------------------------------
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$DATA_HOME/temp/uv_cache"
export UV_PYTHON_INSTALL_DIR="$DATA_HOME/tools/uv_python"
export HF_HOME="$DATA_HOME/hf_cache"                     # CLIP weights are pre-downloaded here
export HF_LEROBOT_HOME="$HF_HOME/lerobot"
export HF_HUB_OFFLINE=1                                   # local dataset + cached CLIP: no network needed
export XDG_CACHE_HOME="$DATA_HOME/cache"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/torchinductor"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export TRITON_HOME="$XDG_CACHE_HOME/triton_home"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nv_compute"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TMPDIR="$DATA_HOME/temp/lerobot_job_${SLURM_JOB_ID:-local}"
mkdir -p "$XDG_CACHE_HOME" "$TMPDIR" "$(dirname "$OUTPUT_DIR")"
trap 'rm -rf "$TMPDIR"' EXIT

export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

NGPU="${SLURM_GPUS_ON_NODE:-1}"
CPUS="${SLURM_CPUS_PER_TASK:-8}"
NUM_WORKERS=$(( (CPUS - 2 * NGPU) / NGPU ))   # per rank; ~2 cores per rank left for the trainer
(( NUM_WORKERS < 1 )) && NUM_WORKERS=1
PORT=$(( 29500 + ${SLURM_JOB_ID:-0} % 1000 ))

# Smoke: a few steps, every save/eval path exercised once.
if [[ "$SMOKE" == "1" ]]; then
  STEPS=40; LOG_FREQ=2; SAVE_FREQ=40; EVAL_STEPS=20; MAX_EVAL=640; WARMUP=10
else
  # Micro-batch counts (see header): x GRAD_ACCUM of the optimizer-update counts.
  STEPS=$((100000 * GRAD_ACCUM)); LOG_FREQ=$((100 * GRAD_ACCUM)); SAVE_FREQ=$((5000 * GRAD_ACCUM))
  EVAL_STEPS=$((2000 * GRAD_ACCUM)); MAX_EVAL=3200; WARMUP=$((1000 * GRAD_ACCUM))
fi

ARGS=()
if [[ "$RESUME" == "1" ]]; then
  RESUME_CONFIG="$OUTPUT_DIR/checkpoints/last/pretrained_model/train_config.json"
  [[ -r "$RESUME_CONFIG" ]] || { echo "[train] ERROR: nothing to resume at '$RESUME_CONFIG'." >&2; exit 1; }
  ARGS+=(--config_path="$RESUME_CONFIG" --resume=true)
else
  ARGS+=(
    --dataset.repo_id=Kronze157/Gen_Astri_serving
    --dataset.root="$DATASET_ROOT"
    --dataset.eval_split=0.05
    --dataset.image_transforms.enable=true
    --dataset.image_transforms.backend=gpu
    --policy.type=multi_task_dit
    --policy.device=cuda
    --policy.push_to_hub=false
    --policy.horizon=32
    --policy.n_action_steps=24
    --policy.n_obs_steps=2
    --policy.objective=diffusion
    --policy.noise_scheduler_type=DDPM
    --policy.num_train_timesteps=100
    --policy.image_resize_shape="[240,240]"
    --policy.image_crop_shape="[224,224]"
    --policy.hold_after_subtask_end=true
    --policy.scheduler_warmup_steps="$WARMUP"
    --accelerator.mixed_precision=bf16
    --accelerator.gradient_accumulation.steps="$GRAD_ACCUM"
    --batch_size="$BATCH_PER_GPU"
    --steps="$STEPS"
    --log_freq="$LOG_FREQ"
    --save_freq="$SAVE_FREQ"
    --keep_last_n_checkpoints=3
    --eval_steps="$EVAL_STEPS"
    --max_eval_samples="$MAX_EVAL"
    --env_eval_freq=0
    --output_dir="$OUTPUT_DIR"
    --job_name="$RUN_NAME"
  )
fi
ARGS+=(--num_workers="$NUM_WORKERS")

echo "[train] $(hostname) $(date -Is) cwd=$PWD commit=$(git rev-parse --short HEAD)"
echo "[train] dataset=$DATASET_ROOT ($NTASKS tasks) output=$OUTPUT_DIR smoke=$SMOKE resume=$RESUME"
echo "[train] gpus=$NGPU batch/gpu=$BATCH_PER_GPU accum=$GRAD_ACCUM (per update $((BATCH_PER_GPU * NGPU * GRAD_ACCUM))) steps=$STEPS workers/rank=$NUM_WORKERS port=$PORT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader || true

uv run --no-sync -- torchrun \
  --nnodes=1 \
  --nproc-per-node="$NGPU" \
  --master-port="$PORT" \
  -m lerobot.scripts.lerobot_train \
  "${ARGS[@]}" \
  "$@"
