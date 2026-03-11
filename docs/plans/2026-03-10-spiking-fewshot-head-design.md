# SpikeYOLO Few-Shot Head Design

## Goal

在不改动 `SpikeYOLO` 原始 baseline 路径的前提下，预留一条“脉冲神经网络少样本目标识别”的代码骨架：

- `bbox` 回归沿用原始检测路径
- `cls/objectness` 增加时间维辅助监督挂点
- `few-shot` 先做 `FEAT` 风格 prototype adaptation
- `RENet` 只保留轻量 relation 接口，不做全量相关性模块

## Chosen Approach

采用 `方案 A：检测头侧解耦接入`。

核心原因：

- `SpikeDetect` 已经天然分开 `cv2` bbox 分支和 `cv3` 分类分支
- 这与“先稳住 bbox，再对 cls/objectness 做 few-shot 和 TET 增强”的路线完全一致
- 侵入范围最小，最适合后续在训练机上逐步验证

## Code Skeleton

### New components

- `ultralytics/nn/modules/few_shot.py`
  - `FeatPrototypeAdapter`
  - `LightRelationCrossAttention`
  - `FewShotMetricHead`
- `SpikeFewShotDetect`
  - 位于 `ultralytics/nn/modules/yolo_spikformer.py`
  - 继承 `SpikeDetect`
  - 保持默认检测输出不变
  - 额外缓存：
    - `query_tokens`
    - `temporal_cls_logits`
    - `temporal_obj_logits`

### Loss skeleton

- `ultralytics/utils/loss.py`
  - 新增 `v8FewShotDetectionLoss`
  - 保留原始 `box + cls + dfl`
  - 仅增加占位的：
    - `temp_cls_loss`
    - `temp_obj_loss`

### Config

- `ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml`
  - 仅把最后一层从 `SpikeDetect` 替换为 `SpikeFewShotDetect`

## Data Flow

```text
SpikeYOLO multiscale features
  -> SpikeFewShotDetect
    -> bbox branch (unchanged)
    -> cls branch (unchanged main path)
    -> temporal cls/objectness cache
    -> dense multiscale query token cache

support embeddings (provided later by training-side sampler / ROI builder)
  -> FeatPrototypeAdapter
  -> optional LightRelationCrossAttention
  -> FewShotMetricHead
  -> few-shot classification logits
```

## Current Machine Responsibility

当前机器只负责：

- 模块接口设计
- 代码骨架接入
- 配置与文件组织

当前机器不负责：

- 正式训练
- 指标验证
- 损失权重调优
- few-shot protocol 真实跑数

## What Remote Training Needs To Finish

- 训练机准备 `Linux/CUDA + Python 3.9` 兼容环境
- 确定 support/query 构造方式
- 决定 support embeddings 来自：
  - ROI/anchor 正样本聚合
  - 或 image-level class token 聚合
- 决定 `temporal_cls` / `temporal_obj` 的权重
- 选择先做 `base classes` baseline 还是先做 few-shot head smoke test

## Important Limitations

- 当前 few-shot head 只是骨架，不代表已经完成训练闭环
- `RENet` 只有轻量接口，没有迁移 4D correlation/CCA 主体
- `TET` 只在 loss 层预留 `cls/objectness` 挂点，没有改 `bbox/dfl`
- `train.py` 仍然是仓库作者的硬编码脚本，训练机应使用新的 config 和更可控的入口
