#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
BENCHMARK_CONFIG="${BENCHMARK_CONFIG:-$PROJECT_ROOT/configs/benchmark/coco_fsod_protocol.yaml}"
MODEL_CONFIG="${MODEL_CONFIG:-$PROJECT_ROOT/third_party/SpikeYOLO/ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml}"
DATA_CONFIG="${DATA_CONFIG:-$PROJECT_ROOT/configs/spike_fsod/coco_spike_fsod_data.template.yaml}"
DATASET_ROOT="${DATASET_ROOT:-$PROJECT_ROOT/datasets}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/spike_fsod}"
CHECKPOINT_ROOT="${CHECKPOINT_ROOT:-$PROJECT_ROOT/checkpoints}"
STAGE="${STAGE:-few-shot-finetune}"
SHOT="${SHOT:-30}"
SEED="${SEED:-0}"
DEVICE="${DEVICE:-0}"
EPOCHS="${EPOCHS:-100}"
BATCH="${BATCH:-16}"
IMGSZ="${IMGSZ:-640}"
WORKERS="${WORKERS:-8}"
PLOTS="${PLOTS:-true}"
WEIGHTS="${WEIGHTS:-}"

PYTHONPATH="$PROJECT_ROOT" python3 -m src.spike_fsod.cloud_entry \
  --action train \
  --project-root "$PROJECT_ROOT" \
  --benchmark-config "$BENCHMARK_CONFIG" \
  --model-config "$MODEL_CONFIG" \
  --data-config "$DATA_CONFIG" \
  --stage "$STAGE" \
  --shot "$SHOT" \
  --seed "$SEED" \
  --dataset-root "$DATASET_ROOT" \
  --output-root "$OUTPUT_ROOT" \
  --checkpoint-root "$CHECKPOINT_ROOT" \
  ${WEIGHTS:+--weights "$WEIGHTS"} \
  --device "$DEVICE" \
  --epochs "$EPOCHS" \
  --batch "$BATCH" \
  --imgsz "$IMGSZ" \
  --workers "$WORKERS" \
  --plots "$PLOTS"
