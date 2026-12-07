#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
stage=${1:-help}
export MODEL_ID=${MODEL_ID:-TROVE}
export RESULTS_DIR=${RESULTS_DIR:-"$PWD/eval/results/$MODEL_ID"}
export MAX_TOKENS=4096
base_model=${BASE_MODEL:-"$PWD/../Models/Qwen3.5-9B"}
student=${STUDENT_EXPORT:-"$PWD/exports/$MODEL_ID"}
case "$stage" in
    merge) python scripts/merge_mate_lora.py --checkpoint "${2:?Usage: bash eval.sh merge CHECKPOINT}" --base-model "$base_model" --output "$student" ;;
    model) MODEL_PATH="$student" SERVED_MODEL_NAME="$MODEL_ID" bash scripts/serve_eval_vllm.sh model ;;
    judge-server) MODEL_PATH="${JUDGE_PATH:-$PWD/../Models/openai/gpt-oss-120b}" SERVED_MODEL_NAME=gpt-oss-120b-judge bash scripts/serve_eval_vllm.sh judge ;;
    check|infer|judge) bash scripts/evaluate_all.sh "$stage" --scoring-protocol visionopd --max-tokens 4096 ;;
    summary) cat "$RESULTS_DIR/summary.tsv" ;;
    *) echo "Usage: bash eval.sh {check|merge CHECKPOINT|model|infer|judge-server|judge|summary}" ;;
esac
