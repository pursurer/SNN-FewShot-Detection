# COCO FSOD Protocol

## Overview

本文件把 `FsDet` 的 COCO few-shot object detection benchmark 规则整理成项目自有协议说明。

它的作用不是替代模型配置，而是固定：

- 用什么数据划分
- 哪些是 `base` 类，哪些是 `novel` 类
- few-shot 使用哪些 `shot`
- 训练和评测各自用什么 dataset 名字
- COCO few-shot 两阶段/三阶段训练在协议上是怎么定义的

机器可读版本见：

- `configs/benchmark/coco_fsod_protocol.yaml`

## Source Of Truth

协议参考来自这些文件：

- `third_party/FsDet/datasets/README.md`
- `third_party/FsDet/docs/TRAIN_INST.md`
- `third_party/FsDet/fsdet/data/builtin.py`
- `third_party/FsDet/fsdet/data/builtin_meta.py`

## Dataset Layout

### Raw COCO layout

FsDet 文档层要求的原始 COCO 布局是：

```text
datasets/coco/
├── annotations/
│   ├── instances_train2014.json
│   └── instances_val2014.json
├── train2014/
└── val2014/
```

### FsDet runtime layout

FsDet 注册 few-shot COCO 数据集时，实际使用的图片根目录是：

- `datasets/coco/trainval2014`
- `datasets/coco/val2014`

并使用 split 文件：

- `datasets/cocosplit/datasplit/trainvalno5k.json`
- `datasets/cocosplit/datasplit/5k.json`

因此训练机上需要特别注意：

- 如果只保留 `train2014/` 和 `val2014/`，需要额外构造一个 `trainval2014/`
- 否则按 FsDet 的 dataset 注册名称可能找不到训练图片

## Base / Novel Classes

### Novel classes

FsDet 的 COCO few-shot 协议使用 20 个 novel 类，它们与 VOC 的目标类重合：

- person
- bicycle
- car
- motorcycle
- airplane
- bus
- train
- boat
- bird
- cat
- dog
- horse
- sheep
- cow
- bottle
- chair
- couch
- potted plant
- dining table
- tv

### Base classes

其余 60 个 COCO thing classes 作为 base 类。  
完整列表已经写入 `configs/benchmark/coco_fsod_protocol.yaml`。

## Shot Settings

支持的 few-shot 设置：

- `1-shot`
- `2-shot`
- `3-shot`
- `5-shot`
- `10-shot`
- `30-shot`

当前项目默认建议优先对齐：

- `30-shot`

因为：

- 你准备的 `FPD` 在 COCO 上明确报告了 `30-shot`
- `SMILe-FSOD` 也在 COCO few-shot 上使用标准 FsDet 路线
- 对你们当前的 SNN few-shot 初版来说，`30-shot` 比 `1-shot/2-shot` 更稳

## Seed Policy

COCO few-shot 在 FsDet 中使用 10 组样本：

- 默认组：无 seed 后缀
- 额外组：`_seed1` 到 `_seed9`

对应 few-shot dataset 名称形如：

- `coco_trainval_all_30shot`
- `coco_trainval_all_30shot_seed1`
- `coco_trainval_novel_30shot`
- `coco_trainval_novel_30shot_seed1`

建议项目默认先用：

- `shot = 30`
- `seed = 0`

## Dataset Registry Names

项目后续云端训练脚本应直接引用这些协议名：

### Base training

- train: `coco_trainval_base`
- test: `coco_test_base`

### Novel-weight stage

- train: `coco_trainval_novel_{shot}shot{seed_suffix}`
- test: `coco_test_novel`

### Few-shot fine-tuning

- train: `coco_trainval_all_{shot}shot{seed_suffix}`
- test: `coco_test_all`

## Standard Training Stages

按照 `FsDet` 的 COCO few-shot 标准流程，可以拆成 3 步：

### Stage 1: Base training

- 只在 `base` 类上训练 detector
- 对应 dataset：
  - train: `coco_trainval_base`
  - test: `coco_test_base`

### Stage 2: Novel-weight training / initialization

- COCO 上通常要单独处理 novel 类权重
- 对应 dataset：
  - train: `coco_trainval_novel_{shot}shot{seed_suffix}`
  - test: `coco_test_novel`
- 通常伴随 checkpoint surgery

### Stage 3: Few-shot fine-tuning

- 在平衡的 all-class few-shot 子集上微调
- 对应 dataset：
  - train: `coco_trainval_all_{shot}shot{seed_suffix}`
  - test: `coco_test_all`

## How This Maps To This Project

对于你们这个项目，当前建议是：

- `FPD`、`SMILe-FSOD` 作为 ANN few-shot baselines，直接参考这个协议
- `SpikeYOLO` 作为 SNN 主干，也应尽量对齐这套 `base/novel/shot/seed` 协议
- `Gen1` 用于 SNN detector sanity check，不替代 COCO few-shot benchmark

## Immediate Use

这个协议文件接下来主要服务两件事：

1. 给 `scripts/cloud/` 中的云端训练包装脚本提供统一输入
2. 给 `configs/spike_fsod/` 中你们自己的 SNN few-shot 训练配置提供 benchmark source of truth
