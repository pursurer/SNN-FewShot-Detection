# COCO FSOD Baselines And Benchmark Notes

## Roles

- `third_party/FsDet`
  - benchmark and protocol reference
  - source of truth for COCO few-shot base/novel style evaluation
- `third_party/FPD`
  - ANN few-shot object detection baseline
  - prototype/distillation-oriented comparison target
- `third_party/SMILe-FSOD`
  - ANN few-shot object detection baseline
  - mutual-information-oriented comparison target
- `third_party/SpikeYOLO`
  - SNN detector backbone and primary codebase for the target method

## Dataset Direction

- target benchmark dataset: `COCO`
- benchmark protocol source: `FsDet`

## Local/Cloud Split

- local machine:
  - code structure
  - config design
  - adapter integration
  - benchmark notes
- cloud machine:
  - environment setup
  - model smoke tests
  - base training
  - few-shot fine-tuning
  - metrics and checkpoint generation

## Immediate Follow-Up

1. turn `FsDet` COCO protocol into project-owned files under `configs/benchmark/`
2. add cloud entry scripts under `scripts/cloud/`
3. route SNN method configs through `configs/spike_fsod/`
