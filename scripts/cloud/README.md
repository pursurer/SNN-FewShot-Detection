# Cloud Scripts

本目录用于云端训练机脚本。

## Expected Responsibilities

- 加载 `third_party/SpikeYOLO` 的 few-shot config
- 执行模型构建 smoke test
- 执行 base training / few-shot fine-tune
- 输出日志、checkpoint、指标到统一目录

## Important Rule

不要默认直接调用第三方仓硬编码的 `train.py` 作为唯一入口。

优先改为你们自己的包装脚本，显式指定：

- model config
- benchmark config
- data path
- output path
- checkpoint path

## Current Wrappers

- `plan_spike_fsod_coco.sh`
  - 只解析 benchmark 协议和模型配置，输出云端训练计划 JSON
- `smoke_spike_fsod_coco.sh`
  - 在兼容训练机上做最小模型构建 smoke test
- `train_spike_fsod_coco.sh`
  - 在兼容训练机上执行训练入口

## Required Inputs

这些 wrapper 会显式读取：

- `configs/benchmark/coco_fsod_protocol.yaml`
- `third_party/SpikeYOLO/ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml`
- `configs/spike_fsod/coco_spike_fsod_data.template.yaml` 或其云端实化版本

## Environment Variables

可以通过环境变量覆盖默认值：

- `PROJECT_ROOT`
- `BENCHMARK_CONFIG`
- `MODEL_CONFIG`
- `DATA_CONFIG`
- `DATASET_ROOT`
- `OUTPUT_ROOT`
- `CHECKPOINT_ROOT`
- `STAGE`
- `SHOT`
- `SEED`
- `DEVICE`
- `EPOCHS`
- `BATCH`
- `IMGSZ`
- `WORKERS`
- `WEIGHTS`

## Default Flow

1. 先运行 `plan_spike_fsod_coco.sh`
2. 再运行 `smoke_spike_fsod_coco.sh`
3. smoke 通过后再运行 `train_spike_fsod_coco.sh`
