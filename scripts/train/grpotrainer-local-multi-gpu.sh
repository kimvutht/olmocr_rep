#!/bin/bash

set -euo pipefail

# Local (non-Beaker) multi-GPU runner.
# Runs:
#   1) VLLM server on the last GPU
#   2) DeepSpeed GRPO training on the other GPUs via `accelerate launch`
#
# This script intentionally avoids `beaker` and `jq`.

NUM_GPUS=4
EXP_NAME=""
SKIP_VLLM_SERVER=false
SKIP_INSTALL=false
VLLM_PORT=8000
VLLM_GPU_MEMORY_UTILIZATION=0.5
DEEPSPEED_ZERO_STAGE=3
MODEL_CACHE_DIR="./models"

PYTHON_ARGS=()

usage() {
  cat <<'EOF'
Usage: ./grpotrainer-local-multi-gpu.sh [local-options] [grpo-training-options]

Local options:
  --num-gpus N                   Number of GPUs to use (2-8, default: 4)
  --name NAME                    Experiment name (used for default --output_dir)
  --skip-vllm-server            Do not start vllm-serve (expects you to set --vllm_mode yourself)
  --skip-install                Skip pip installs (assumes env is already correct)
  --vllm-port PORT             VLLM server port (default: 8000)
  --model-cache-dir DIR         Where to cache S3 models locally (default: ./models)
  --help|-h

All remaining arguments are forwarded to:
  python -m olmocr.train.grpo_train

Notes:
  - If --skip-vllm-server is NOT set, this script forces --vllm_mode server.
  - If --output_dir is not provided, this script sets a default under ./olmocr-grpo-checkpoints/
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num-gpus)
      NUM_GPUS="${2:-}"
      if [ -z "$NUM_GPUS" ] || ! [[ "$NUM_GPUS" =~ ^[0-9]+$ ]]; then
        echo "Error: --num-gpus must be a number (got: '$NUM_GPUS')"
        exit 1
      fi
      if [ "$NUM_GPUS" -lt 2 ] || [ "$NUM_GPUS" -gt 8 ]; then
        echo "Error: --num-gpus must be between 2 and 8 (got: $NUM_GPUS)"
        exit 1
      fi
      shift 2
      ;;
    --name)
      EXP_NAME="${2:-}"
      shift 2
      ;;
    --skip-vllm-server)
      SKIP_VLLM_SERVER=true
      shift
      ;;
    --skip-install)
      SKIP_INSTALL=true
      shift
      ;;
    --vllm-port)
      VLLM_PORT="${2:-}"
      shift 2
      ;;
    --model-cache-dir)
      MODEL_CACHE_DIR="${2:-}"
      shift 2
      ;;
    --help|-h)
      usage
      exit 0
      ;;
    *)
      PYTHON_ARGS+=("$1")
      shift
      ;;
  esac
done

echo "Number of GPUs: $NUM_GPUS"
echo "Experiment name: ${EXP_NAME:-<none>}"
echo "Skip vllm server: $SKIP_VLLM_SERVER"
echo "Skip install: $SKIP_INSTALL"
echo "VLLM port: $VLLM_PORT"
echo "Model cache dir: $MODEL_CACHE_DIR"
echo "Forwarded args count: ${#PYTHON_ARGS[@]}"

# Use conda environment Python if available, otherwise fall back to system python.
if [ -n "${CONDA_PREFIX:-}" ]; then
  PYTHON="${CONDA_PREFIX}/bin/python"
  echo "Using conda Python from: $CONDA_PREFIX"
else
  if command -v python >/dev/null 2>&1; then
    PYTHON="python"
  elif command -v python3 >/dev/null 2>&1; then
    PYTHON="python3"
  else
    echo "Error: could not find 'python' or 'python3' on PATH. Activate your conda env and retry."
    exit 1
  fi
  echo "Warning: No conda environment detected, using system Python ($PYTHON)"
fi

VERSION=$("$PYTHON" -c 'import olmocr.version; print(olmocr.version.VERSION)')
GIT_HASH=$(git rev-parse HEAD | cut -c1-10)
GIT_BRANCH=$(git rev-parse --abbrev-ref HEAD)
echo "OlmOCR version: $VERSION"
echo "Git: $GIT_BRANCH ($GIT_HASH)"

# Ensure CUDA 12.x toolkit is on PATH for flash-attn compilation.
# flash-attn uses nvcc during pip install; if PATH points to an old CUDA (e.g. 11.5),
# the build will fail or produce ABI-incompatible binaries.
setup_cuda_path() {
  # Prefer CUDA 12.8, then 12.4, then generic cuda-12 symlink
  for cuda_dir in /usr/local/cuda-12.8 /usr/local/cuda-12.4 /usr/local/cuda-12 /usr/local/cuda; do
    if [ -x "${cuda_dir}/bin/nvcc" ]; then
      export PATH="${cuda_dir}/bin:$PATH"
      export CUDA_HOME="${cuda_dir}"
      echo "Set CUDA_HOME=$CUDA_HOME (nvcc: $("${cuda_dir}/bin/nvcc" --version | grep release | awk '{print $6}'))"
      return 0
    fi
  done
  echo "Warning: Could not find CUDA 12.x toolkit in /usr/local/cuda*. flash-attn may fail to build."
  return 1
}

# If requested port is busy, pick the next free one.
pick_free_port() {
  local port="$1"
  while ss -ltn "( sport = :${port} )" | awk 'NR>1 {exit 0} END {exit 1}'; do
    port=$((port + 1))
  done
  echo "$port"
}

if [ "$SKIP_INSTALL" = false ]; then
  echo "Installing dependencies (matching beaker-multi-gpu-augusta setup)..."

  # Set up CUDA path for flash-attn build
  setup_cuda_path || true

  # trl 0.29.0 has multimodal GRPO support (passes images to model.generate)
  # vllm 0.12.0 is the latest version supported by trl 0.29.0
  "$PYTHON" -m pip install -U ".[train]"
  "$PYTHON" -m pip install -U "trl==0.29.0" wandb
  "$PYTHON" -m pip install -U "vllm==0.12.0"
  "$PYTHON" -m pip install -U "flash-attn==2.8.0.post2" --no-build-isolation
  "$PYTHON" -m pip install -U lxml
  "$PYTHON" -m pip install -U s5cmd
  "$PYTHON" -m pip install -U accelerate deepspeed
fi

num_training_gpus=$((NUM_GPUS - 1))
training_gpu_str=$(seq -s, 0 $((NUM_GPUS - 2)) | tr -d ' ')
vllm_gpu=$((NUM_GPUS - 1))

# Extract some values from forwarded args.
vllm_model_arg=""
grad_acc_steps=""
num_generations_arg=""
per_device_train_batch_size_arg=""
output_dir_present=false
model_name_index=-1

for i in "${!PYTHON_ARGS[@]}"; do
  arg="${PYTHON_ARGS[$i]}"
  if [ "$arg" = "--model_name" ] || [ "$arg" = "--model" ]; then
    j=$((i + 1))
    if [ $j -lt ${#PYTHON_ARGS[@]} ]; then
      vllm_model_arg="${PYTHON_ARGS[$j]}"
      model_name_index="$j"
    fi
  fi
  if [ "$arg" = "--gradient_accumulation_steps" ]; then
    j=$((i + 1))
    if [ $j -lt ${#PYTHON_ARGS[@]} ]; then
      grad_acc_steps="${PYTHON_ARGS[$j]}"
    fi
  fi
  if [ "$arg" = "--per_device_train_batch_size" ]; then
    j=$((i + 1))
    if [ $j -lt ${#PYTHON_ARGS[@]} ]; then
      per_device_train_batch_size_arg="${PYTHON_ARGS[$j]}"
    fi
  fi
  if [ "$arg" = "--num_generations" ]; then
    j=$((i + 1))
    if [ $j -lt ${#PYTHON_ARGS[@]} ]; then
      num_generations_arg="${PYTHON_ARGS[$j]}"
    fi
  fi
  if [ "$arg" = "--output_dir" ]; then
    output_dir_present=true
  fi
done

stage_s3_model_if_needed() {
  local model_path="$1"
  if [[ "$model_path" != s3://* ]]; then
    echo "$model_path"
    return 0
  fi

  if ! command -v s5cmd >/dev/null 2>&1; then
    echo "Error: model path is S3 ($model_path) but 's5cmd' is not installed." >&2
    echo "Install it:  pip install s5cmd" >&2
    return 1
  fi

  mkdir -p "$MODEL_CACHE_DIR"
  local checkpoint_name
  checkpoint_name="$(basename "$model_path")"
  local local_model_path="${MODEL_CACHE_DIR}/${checkpoint_name}"
  mkdir -p "$local_model_path"

  echo "Syncing model from S3 to local cache..." >&2
  echo "  from: $model_path" >&2
  echo "  to:   $local_model_path" >&2
  s5cmd sync "${model_path%/}/*" "${local_model_path%/}/"

  echo "$local_model_path"
}

if [ "$SKIP_VLLM_SERVER" = false ]; then
  if [ -z "$vllm_model_arg" ]; then
    echo "Error: --model_name (or --model) must be provided when not using --skip-vllm-server"
    exit 1
  fi
fi

# If model is on S3, try to stage it locally.  If s5cmd is not available,
# keep the S3 path as-is and let vLLM load via runai-model-streamer.
if [ "$model_name_index" -ge 0 ] && [ -n "$vllm_model_arg" ]; then
  if [[ "$vllm_model_arg" == s3://* ]]; then
    if local_model_path="$(stage_s3_model_if_needed "$vllm_model_arg")"; then
      PYTHON_ARGS[$model_name_index]="$local_model_path"
      vllm_model_arg="$local_model_path"
      echo "Rewrote --model_name to local path: $local_model_path"
    else
      echo "s5cmd not available; keeping S3 path for vLLM (requires runai-model-streamer)."
    fi
  fi
fi

if [ -z "$grad_acc_steps" ]; then
  grad_acc_steps=8
  echo "Warning: --gradient_accumulation_steps not found; using default $grad_acc_steps for accelerate."
fi

# Keep a safer default for GRPO sampling fanout when not explicitly set.
# Newer stacks (trl/transformers/torch) can otherwise OOM at optimizer state init.
if [ -z "$num_generations_arg" ]; then
  if [ -z "$per_device_train_batch_size_arg" ]; then
    per_device_train_batch_size_arg=1
  fi

  # generation_batch_size = per_device_train_batch_size * world_size * steps_per_generation
  generation_batch_size=$((per_device_train_batch_size_arg * num_training_gpus * grad_acc_steps))

  # Prefer lower-memory values first, but they must divide generation_batch_size.
  chosen_num_generations=""
  for cand in 12 7 6 4 3 2 1; do
    if [ $((generation_batch_size % cand)) -eq 0 ]; then
      chosen_num_generations="$cand"
      break
    fi
  done
  if [ -z "$chosen_num_generations" ]; then
    # Fallback shouldn't happen because 1 always divides.
    chosen_num_generations=1
  fi

  PYTHON_ARGS+=("--num_generations" "$chosen_num_generations")
  echo "Warning: --num_generations not found; using safe auto value ${chosen_num_generations} (generation_batch_size=${generation_batch_size})."
fi

# Provide a default output_dir if not passed.
DEFAULT_OUTPUT_BASE="./olmocr-grpo-checkpoints"
timestamp="$(date +%Y%m%d-%H%M%S)"
if [ "$output_dir_present" = false ]; then
  if [ -n "$EXP_NAME" ]; then
    output_dir="${DEFAULT_OUTPUT_BASE}/${EXP_NAME}-multigpu-${timestamp}"
  else
    output_dir="${DEFAULT_OUTPUT_BASE}/multigpu-${timestamp}"
  fi
  PYTHON_ARGS+=("--output_dir" "$output_dir")
else
  echo "Using user-provided --output_dir"
fi

# If we started vllm, we must force vllm_mode=server.
GRPO_ARGS=()
skip_next=false
for i in "${!PYTHON_ARGS[@]}"; do
  arg="${PYTHON_ARGS[$i]}"
  if [ "$skip_next" = true ]; then
    skip_next=false
    continue
  fi
  if [ "$arg" = "--vllm_mode" ]; then
    skip_next=true
    continue
  fi
  GRPO_ARGS+=("$arg")
done

if [ "$SKIP_VLLM_SERVER" = false ]; then
  GRPO_ARGS+=("--vllm_mode" "server")
  # Keep trainer aligned with the actual vLLM server port.
  GRPO_ARGS+=("--vllm_server_host" "localhost" "--vllm_server_port" "$VLLM_PORT")
fi

cleanup() {
  # Kill vllm server if it started.
  if [ "${VLLM_PID:-}" != "" ]; then
    kill "$VLLM_PID" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

if [ "$SKIP_VLLM_SERVER" = false ]; then
  selected_port="$(pick_free_port "$VLLM_PORT")"
  if [ "$selected_port" != "$VLLM_PORT" ]; then
    echo "Requested VLLM port $VLLM_PORT is busy; using free port $selected_port instead."
    VLLM_PORT="$selected_port"
    # Update trainer args to match selected port.
    for i in "${!GRPO_ARGS[@]}"; do
      if [ "${GRPO_ARGS[$i]}" = "--vllm_server_port" ]; then
        GRPO_ARGS[$((i + 1))]="$VLLM_PORT"
      fi
    done
  fi

  echo "Starting vllm-serve on GPU $vllm_gpu..."
  # The vllm server runs alone on the last GPU.
  CUDA_VISIBLE_DEVICES="$vllm_gpu" trl vllm-serve \
    --model "$vllm_model_arg" \
    --port "$VLLM_PORT" \
    --gpu-memory-utilization "$VLLM_GPU_MEMORY_UTILIZATION" \
    --max-model-len 6000 &
  VLLM_PID=$!
  echo "vllm-serve PID: $VLLM_PID"

  echo "Waiting for vllm server to become healthy..."
  for _ in $(seq 1 60); do
    if curl -fsS "http://localhost:${VLLM_PORT}/health" >/dev/null 2>&1; then
      echo "vllm server is ready."
      break
    fi
    sleep 5
  done
fi

echo "Starting GRPO training on GPUs [0..$((NUM_GPUS - 2))] (num_processes=${num_training_gpus})..."
echo "Training command will be: CUDA_VISIBLE_DEVICES=${training_gpu_str} accelerate launch ... -m olmocr.train.grpo_train"

CUDA_VISIBLE_DEVICES="$training_gpu_str" \
  PYTORCH_ALLOC_CONF=expandable_segments:True \
  accelerate launch \
    --use_deepspeed \
    --zero_stage "$DEEPSPEED_ZERO_STAGE" \
    --num_processes "$num_training_gpus" \
    --gradient_accumulation_steps "$grad_acc_steps" \
    -m olmocr.train.grpo_train \
    "${GRPO_ARGS[@]}"

echo "Training finished."

