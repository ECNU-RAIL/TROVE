#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PROJECT_ROOT="$PWD"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_PATH="${MODEL_PATH:-$PWD/../Models/Qwen3.5-9B}"
export DATASET_DIR="${DATASET_DIR:-$PWD/../Vision-OPD-6K}"
export TASK_TRAIN_FILE="${TASK_TRAIN_FILE:-$DATASET_DIR/train_trove.parquet}"
export PYTHONUNBUFFERED=1
ulimit -c 0

if [[ ! -f "$TASK_TRAIN_FILE" ]]; then
    python scripts/prepare_data.py --data-dir "$DATASET_DIR" --image-field original_images --skip-download --output-file "$TASK_TRAIN_FILE"
fi
patch_size=$(python -c 'import json,sys;print(json.load(open(sys.argv[1]))["vision_config"]["patch_size"])' "$MODEL_PATH/config.json")

exec python -m verl.trainer.main_ppo --config-name trove \
    data.image_patch_size="$patch_size" \
    actor_rollout_ref.actor.optim.lr="${LR:-3e-5}" \
    actor_rollout_ref.actor.self_distillation.teacher_update_rate="${TEACHER_UPDATE_RATE:-0.05}" \
    trainer.save_freq="${TRAINER_SAVE_FREQ:-10}" \
    trainer.max_actor_ckpt_to_keep="${TRAINER_MAX_ACTOR_CKPT_TO_KEEP:-3}" \
    "$@"
