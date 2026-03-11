# Benchmark Configs

本目录用于存放 few-shot detection benchmark 协议层配置，而不是具体模型实现配置。

## Planned Contents

- `coco_fsod_protocol.yaml`: machine-readable source of truth
- `coco_fsod_protocol.md`: human-readable protocol guide
- base/novel class definitions
- shot settings
- evaluation metric conventions
- seed policy

## Source Of Truth

- benchmark reference: `third_party/FsDet`
- current target dataset: `COCO`

## Purpose

把“评测协议”与“模型配置”分开，避免后续把 benchmark 规则散落在 `SpikeYOLO` 或第三方 baseline 仓库里。

## Current Files

- `coco_fsod_protocol.yaml`
- `coco_fsod_protocol.md`
