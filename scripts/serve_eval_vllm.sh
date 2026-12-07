#!/usr/bin/env bash
# Start the exported student (default) or the local gpt-oss-120b judge.
# Run one service at a time when both use all eight GPUs.
set -euo pipefail
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-model}"
if [[ $# -gt 0 ]]; then shift; fi
case "$MODE" in
  model)
    MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/exports/TROVE}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-TROVE}"
    PORT="${PORT:-8000}"
    ;;
  judge)
    MODEL_PATH="${MODEL_PATH:-$PROJECT_ROOT/../Models/openai/gpt-oss-120b}"
    SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-gpt-oss-120b-judge}"
    PORT="${PORT:-8001}"
    ;;
  *) echo "Usage: bash scripts/serve_eval_vllm.sh [model|judge] [extra vLLM options]" >&2; exit 2 ;;
esac
PYTHON_BIN="${PYTHON_BIN:-python3}"
HOST="${HOST:-127.0.0.1}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-8}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.8}"
GENERATION_CONFIG="${GENERATION_CONFIG:-vllm}"
LOG_DIR="${LOG_DIR:-${PROJECT_ROOT}/eval/results/server_logs}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-${MODEL_PATH}/chat_template.jinja}"
cd "$PROJECT_ROOT"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
unset VLLM_USE_V1 || true

ARGS=("$PYTHON_BIN" -m vllm.entrypoints.openai.api_server
  --model "$MODEL_PATH" --served-model-name "$SERVED_MODEL_NAME"
  --host "$HOST" --port "$PORT"
  --tensor-parallel-size "$TENSOR_PARALLEL_SIZE" --dtype auto
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION"
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS"
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
  --enable-chunked-prefill --enforce-eager
  --no-enable-prefix-caching
  --generation-config "$GENERATION_CONFIG")
if [[ "$MODE" == model ]]; then
  ARGS+=(--gdn-prefill-backend triton)
  [[ -f "$CHAT_TEMPLATE" ]] && ARGS+=(--chat-template "$CHAT_TEMPLATE")
else
  # GPT-OSS uses its native Harmony template, not the Qwen vision template.
  # The parser exposes the final channel as message.content for Yes/No grading.
  ARGS+=(--reasoning-parser openai_gptoss)
fi
ARGS+=("$@")
if [[ "$MODE" == judge ]]; then
  # Configure + test the local Harmony vocabulary before allocating 120B weights.
  # The helper runs vLLM in the same Python process after validating Harmony.
  ARGS=("$PYTHON_BIN" "${PROJECT_ROOT}/scripts/serve_gptoss_offline.py"
    --vocab-dir "${HARMONY_VOCAB_DIR:-${PROJECT_ROOT}/eval/harmony_vocab}"
    -- "${ARGS[@]:3}")
fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then
  printf '%q ' "${ARGS[@]}"; printf '\n'
  exit 0
fi

# Print the actual interpreter/dependencies and validate local files before
# vLLM starts workers. No package upgrades or model downloads are performed.
"$PYTHON_BIN" - "$MODEL_PATH" "$MODE" <<'PY'
import json
from pathlib import Path
import sys
from importlib.metadata import version
import transformers
from transformers import AutoConfig, AutoProcessor, AutoTokenizer
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
p = Path(sys.argv[1])
print('Python:', sys.executable)
print('Transformers:', transformers.__version__)
print('vLLM:', version('vllm'))
expected = ('qwen3_5', 'qwen3_5_moe') if sys.argv[2] == 'model' else ('gpt_oss',)
if not any(name in CONFIG_MAPPING for name in expected):
    raise SystemExit(f'This Python environment does not support {expected}; use the compatible serving environment.')
if not p.is_dir():
    raise SystemExit(f'Model directory not found: {p}')
config = AutoConfig.from_pretrained(p, local_files_only=True)
if config.model_type not in expected:
    raise SystemExit(f'Unexpected model_type: {config.model_type}')
weights = list(p.glob('*.safetensors')) + list(p.glob('pytorch_model*.bin'))
if not weights or any(x.stat().st_size == 0 for x in weights):
    raise SystemExit('Missing/empty exported model weights')
for index in p.glob('*.index.json'):
    for name in set(json.loads(index.read_text()).get('weight_map', {}).values()):
        shard = p / name
        if not shard.is_file() or shard.stat().st_size == 0:
            raise SystemExit(f'Missing exported shard: {name}')
loader = AutoProcessor if sys.argv[2] == 'model' else AutoTokenizer
processor = loader.from_pretrained(p, local_files_only=True)
print('Model:', p)
print('Processor/tokenizer:', type(processor).__name__)
print('Quantization config:', getattr(config, 'quantization_config', None))
for filename in ('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory/memory.limit_in_bytes'):
    limit = Path(filename)
    if limit.is_file():
        print('Container memory limit (bytes):', limit.read_text().strip())
        break
PY
mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${MODE}-$(date +%Y%m%d-%H%M%S).log"
printf 'Starting %s at http://%s:%s/v1; log=%s\n' "$SERVED_MODEL_NAME" "$HOST" "$PORT" "$LOG_FILE"
printf '%q ' "${ARGS[@]}"; printf '\n'
"${ARGS[@]}" 2>&1 | tee "$LOG_FILE"
