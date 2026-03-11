# SNN-FewShot-Detection

An open-source research framework for **Spiking Neural Network (SNN) based Few-Shot Object Detection**, bridging energy-efficient SNN detectors with few-shot learning on standard COCO benchmarks.

> **Note:** Due to personal reasons, this project is no longer actively developed. If it can be of any help to others working in this direction, please feel free to use, extend, or build upon it in any way you find useful.

---

## Motivation

Spiking Neural Networks offer compelling energy efficiency advantages over conventional ANNs, but their application to complex tasks like object detection — especially under few-shot constraints — remains largely unexplored. This project attempts to bridge that gap by:

1. Starting from a proven SNN detector baseline ([SpikeYOLO](https://github.com/BICLab/SpikeYOLO))
2. Integrating few-shot learning concepts inspired by [FEAT](https://github.com/Sha-Lab/FEAT) and [RENet](https://github.com/dahyun-kang/renet)
3. Adding temporal supervision hooks inspired by [TET](https://github.com/brain-intelligence-lab/temporal_efficient_training)
4. Evaluating on the standard COCO few-shot object detection benchmark following the [FsDet](https://github.com/ucbdrive/few-shot-object-detection) protocol

## Architecture Overview

The core design follows a **head-side decoupled integration** approach. Rather than modifying the SNN detector backbone, we preserve the original SpikeYOLO detection path and add few-shot / temporal supervision modules only at the detection head level.

```
SpikeYOLO Backbone (frozen during few-shot fine-tuning)
    |
    v
Multi-scale SNN Features
    |
    +---> cv2 branches (bbox regression) --- unchanged
    |
    +---> cv3 branches (classification) --- unchanged main path
    |         |
    |         +---> Temporal cls/objectness cache (TET-style hooks)
    |         +---> Dense multi-scale query token projection
    |
    +---> SpikeFewShotDetect head
              |
              +---> FeatPrototypeAdapter (FEAT-inspired support-set adaptation)
              +---> LightRelationCrossAttention (RENet-inspired query-support relation)
              +---> FewShotMetricHead (Euclidean/cosine distance scoring)
```

### Key Design Decisions

1. **Bbox regression stays untouched.** The SpikeDetect head naturally separates `cv2` (bbox) from `cv3` (classification), so few-shot and temporal supervision only touch `cls/objectness`.

2. **TET-style supervision is additive, not replacement.** The `v8FewShotDetectionLoss` extends the standard detection loss with optional `temporal_cls` and `temporal_obj` auxiliary terms, controlled by gain hyperparameters that default to 0.0.

3. **Few-shot modules are skeleton-first.** `FeatPrototypeAdapter`, `LightRelationCrossAttention`, and `FewShotMetricHead` are implemented and wired into the head, but the full support/query training loop is not yet connected. This is intentional — the skeleton is ready for someone to plug in a support-set sampler and complete the training loop.

4. **Three-stage benchmark pipeline.** Following the FsDet COCO protocol:
   - Stage 1: Base training (60 classes)
   - Stage 2: Novel weight initialization (checkpoint surgery)
   - Stage 3: Few-shot fine-tuning (80 classes, 30-shot)

## Current Status and Honest Assessment

The end-to-end pipeline has been validated: the project can train an SNN detector on COCO, perform class-aware checkpoint surgery from 60 to 80 classes, run few-shot fine-tuning, and aggregate benchmark metrics (`AP`, `bAP`, `nAP`, `AP50`, `bAP50`, `nAP50`).

However, **there is still a significant gap compared to established CNN-based few-shot detection methods**. For reference, methods like TFA achieve ~13.7 AP, DeFRCN achieves ~22.6 AP, and FPD achieves 20.1 nAP on the COCO 30-shot benchmark. The current SNN baseline is well below these numbers.

This gap is expected for a first-generation SNN few-shot detector and likely stems from several factors outlined in the [Improvement Directions](#improvement-directions) section below.

## Project Structure

```
SNN-FewShot-Detection/
├── README.md                          # This file
├── .gitignore
│
├── src/spike_fsod/                    # Project-owned Python modules
│   ├── cloud_entry.py                 # Cloud training orchestrator (plan/smoke/train)
│   ├── fsod_to_yolo.py                # COCO/FsDet JSON -> YOLO label converter
│   ├── checkpoint_surgery.py          # Class-aware 60->80 checkpoint handoff tool
│   └── metric_aggregation.py          # AP/bAP/nAP/nAP50 benchmark aggregator
│
├── configs/
│   ├── benchmark/
│   │   ├── coco_fsod_protocol.yaml    # Machine-readable COCO FSOD protocol
│   │   └── coco_fsod_protocol.md      # Human-readable protocol documentation
│   └── spike_fsod/
│       ├── coco_spike_fsod_data.template.yaml
│       └── first_benchmark_stage3_30shot_seed0.yaml  # Frozen first-run budget
│
├── scripts/cloud/                     # Shell wrappers for cloud training
│   ├── plan_spike_fsod_coco.sh        # Generate training plan JSON
│   ├── smoke_spike_fsod_coco.sh       # Smoke test model construction
│   └── train_spike_fsod_coco.sh       # Launch training run
│
├── tests/                             # Unit and regression tests
│   ├── test_cloud_entry.py
│   ├── test_fsod_to_yolo.py
│   ├── test_checkpoint_surgery.py
│   ├── test_fsod_metric_aggregation.py
│   ├── test_spikeyolo_checkpoint_safety.py
│   └── test_spikeyolo_metrics_numpy_compat.py
│
├── docs/
│   ├── plans/
│   │   └── 2026-03-10-spiking-fewshot-head-design.md  # Architecture design doc
│   └── benchmark-notes/
│       └── 2026-03-10-coco-fsod-baselines.md
│
├── .research-memory/                  # Persistent experiment state
│   ├── current-state.json             # Machine-readable current status
│   ├── checkpoints/latest.md          # Human-readable latest checkpoint
│   ├── experiment-log.md              # All experiment records
│   └── decision-log.md                # All route-level decisions
│
├── skills/                            # AI agent skills for this research line
│   └── advancing-snn-fewshot-detection/
│       └── SKILL.md                   # Long-running research management skill
│
└── datasets/
    └── README.md                      # Dataset setup instructions
```

### Key Files Explained

| File | Purpose |
|------|---------|
| `src/spike_fsod/cloud_entry.py` | The main entry point for cloud training. Reads the benchmark protocol, builds a training plan, and launches Ultralytics-based training. Supports `plan`, `smoke`, and `train` actions. |
| `src/spike_fsod/fsod_to_yolo.py` | Converts FsDet-style COCO JSON annotations to YOLO-format labels. Handles the class mapping between 60-class base training and 80-class few-shot fine-tuning. |
| `src/spike_fsod/checkpoint_surgery.py` | Performs class-aware weight remapping when transitioning from a 60-class stage1 checkpoint to an 80-class stage3 model. Maps base-class classifier weights to their correct positions in the expanded head. |
| `src/spike_fsod/metric_aggregation.py` | Runs validation on a trained checkpoint and aggregates per-class AP into protocol-aligned groups: overall (`AP`), base classes (`bAP`), and novel classes (`nAP`). |
| `configs/benchmark/coco_fsod_protocol.yaml` | The single source of truth for the COCO few-shot detection benchmark: class splits, shot settings, seed policies, dataset registry names, and stage definitions. |
| `configs/spike_fsod/first_benchmark_stage3_30shot_seed0.yaml` | Frozen training budget for the first benchmark run, derived from FPD's 18000-iteration COCO 30-shot config converted to 61 epochs at batch size 4. |

### Third-Party Dependencies (not included, clone separately)

| Repository | Role | Clone Command |
|------------|------|---------------|
| [SpikeYOLO](https://github.com/BICLab/SpikeYOLO) | SNN detector backbone | `git clone https://github.com/BICLab/SpikeYOLO.git third_party/SpikeYOLO` |
| [FsDet](https://github.com/ucbdrive/few-shot-object-detection) | Benchmark protocol source | `git clone https://github.com/ucbdrive/few-shot-object-detection.git third_party/FsDet` |
| [FPD](https://github.com/wangchen1801/FPD) | ANN few-shot baseline reference | `git clone https://github.com/wangchen1801/FPD.git third_party/FPD` |
| [SMILe-FSOD](https://github.com/amajee11us/SMILe-FSOD) | ANN few-shot baseline reference | `git clone https://github.com/amajee11us/SMILe-FSOD.git third_party/SMILe-FSOD` |
| [FEAT](https://github.com/Sha-Lab/FEAT) | Few-shot classification reference | `git clone https://github.com/Sha-Lab/FEAT.git third_party/FEAT` |
| [RENet](https://github.com/dahyun-kang/renet) | Few-shot classification reference | `git clone https://github.com/dahyun-kang/renet.git third_party/RENet` |
| [TET](https://github.com/brain-intelligence-lab/temporal_efficient_training) | SNN temporal training reference | `git clone https://github.com/brain-intelligence-lab/temporal_efficient_training.git third_party/temporal_efficient_training` |

### SpikeYOLO Modifications

The following files inside `third_party/SpikeYOLO` were modified by this project:

| File | Modification |
|------|-------------|
| `ultralytics/nn/modules/few_shot.py` | **New file.** FEAT-inspired `FeatPrototypeAdapter`, RENet-inspired `LightRelationCrossAttention`, and `FewShotMetricHead`. |
| `ultralytics/nn/modules/yolo_spikformer.py` | Added `SpikeFewShotDetect` class inheriting from `SpikeDetect` with few-shot and temporal supervision hooks. |
| `ultralytics/nn/modules/__init__.py` | Exported new few-shot modules. |
| `ultralytics/nn/tasks.py` | Added `SpikeFewShotDetect` to model parsing and criterion initialization. |
| `ultralytics/utils/loss.py` | Added `v8FewShotDetectionLoss` with optional temporal auxiliary terms. |
| `ultralytics/utils/metrics.py` | Fixed `np.trapz` -> `np.trapezoid` compatibility for NumPy 2.x. |
| `ultralytics/engine/trainer.py` | Added `deepcopy_model_for_checkpoint()` to safely handle transient tensor caches during checkpoint saving. |
| `ultralytics/models/yolo/detect/train.py` | Extended `loss_names` to include temporal loss terms. |
| `ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml` | **New file.** Model config that replaces `SpikeDetect` with `SpikeFewShotDetect`. |

## Quick Start

### 1. Clone and set up

```bash
git clone https://github.com/pursurer/SNN-FewShot-Detection.git
cd SNN-FewShot-Detection

# Clone required third-party repos
git clone https://github.com/BICLab/SpikeYOLO.git third_party/SpikeYOLO
git clone https://github.com/ucbdrive/few-shot-object-detection.git third_party/FsDet

# Apply SpikeYOLO modifications (copy modified files from this repo)
# See the "SpikeYOLO Modifications" section above for the file list
```

### 2. Prepare COCO dataset

Follow the instructions in `datasets/README.md` to download COCO 2014 images and FsDet benchmark split files.

### 3. Generate YOLO-format data

```bash
# For stage1 base training (60 classes)
python -m src.spike_fsod.fsod_to_yolo \
  --benchmark-config configs/benchmark/coco_fsod_protocol.yaml \
  --datasets-root /path/to/datasets \
  --output-root /path/to/datasets/coco_fsod_yolo \
  --stage base-training --shot 30 --seed 0

# For stage3 few-shot fine-tuning (80 classes)
python -m src.spike_fsod.fsod_to_yolo \
  --benchmark-config configs/benchmark/coco_fsod_protocol.yaml \
  --datasets-root /path/to/datasets \
  --output-root /path/to/datasets/coco_fsod_yolo \
  --stage few-shot-finetune --shot 30 --seed 0
```

### 4. Train and evaluate

```bash
# Stage 1: Base training
STAGE=base-training EPOCHS=100 BATCH=4 bash scripts/cloud/train_spike_fsod_coco.sh

# Checkpoint surgery: 60-class -> 80-class
python -m src.spike_fsod.checkpoint_surgery \
  --benchmark-config configs/benchmark/coco_fsod_protocol.yaml \
  --model-config third_party/SpikeYOLO/ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml \
  --stage1-weights /path/to/stage1/weights/best.pt \
  --output /path/to/checkpoints/stage3_init.pt

# Stage 3: Few-shot fine-tuning
STAGE=few-shot-finetune EPOCHS=61 WEIGHTS=/path/to/stage3_init.pt \
  bash scripts/cloud/train_spike_fsod_coco.sh

# Aggregate benchmark metrics
python -m src.spike_fsod.metric_aggregation \
  --benchmark-config configs/benchmark/coco_fsod_protocol.yaml \
  --model-config third_party/SpikeYOLO/ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml \
  --weights /path/to/stage3/weights/best.pt \
  --data-yaml /path/to/datasets/coco_fsod_yolo/few_shot_finetune_30shot_seed0/data.yaml
```

### 5. Run tests

```bash
PYTHONPATH=.:third_party/SpikeYOLO python -m unittest discover -s tests
```

## Improvement Directions

The current performance gap compared to CNN-based methods is significant but expected for a first-generation approach. Here are the most promising directions for future work, ordered by expected impact:

### High Priority

1. **Complete the support/query training loop.** The few-shot modules (`FeatPrototypeAdapter`, `FewShotMetricHead`) are wired but not yet connected to a real support-set sampler during training. Implementing this is the single highest-impact next step.

2. **Longer and more careful base training.** The current stage1 checkpoint was trained with limited epochs. A properly trained base model (matching SpikeYOLO's published COCO performance of ~48.9 mAP50-95) would provide a much stronger foundation for few-shot fine-tuning.

3. **Tune the temporal supervision gains.** The TET-style `temporal_cls` and `temporal_obj` loss terms are currently set to 0.0. Carefully ablating non-zero values (starting with `temporal_cls=0.1`) could improve classification quality without destabilizing bbox regression.

4. **Verify data bridge correctness.** Cross-check the COCO/FsDet to YOLO label conversion against the original FsDet evaluation to ensure the class mapping and annotation filtering are perfectly aligned.

### Medium Priority

5. **Enable RENet-style relation modeling.** The `LightRelationCrossAttention` module exists but is disabled (`enable_relation=False`). Turning it on after the support/query loop is working could improve query-support matching.

6. **Explore backbone unfreezing strategies.** The current fine-tuning freezes the backbone. Gradually unfreezing later layers (following DeFRCN-style decoupling insights) might help.

7. **Multi-seed evaluation.** The current result is single-seed (seed=0). Running seeds 0-9 and reporting mean +/- std is required for a paper-quality comparison.

### Lower Priority

8. **Try SpikeYOLO-s or SpikeYOLO-m scales.** The current experiments use the nano scale. Larger models may be necessary to close the gap with CNN baselines.

9. **Event camera datasets.** The current evaluation uses standard COCO images. SNN detectors may show stronger advantages on neuromorphic event camera data (e.g., Gen1).

## Known Issues and Fixes

During development, several compatibility issues were encountered and fixed:

| Issue | Root Cause | Fix |
|-------|-----------|-----|
| `np.trapz` AttributeError during validation | NumPy 2.x removed `np.trapz` | Added `getattr(np, "trapz", np.trapezoid)` fallback in `metrics.py` |
| `RuntimeError: Only Tensors created explicitly by the user` during checkpoint save | `SpikeFewShotDetect.latest_aux` cached non-leaf tensors that break `deepcopy` | Added `deepcopy_model_for_checkpoint()` that temporarily clears transient caches |
| Silent shape mismatch when loading 60-class weights into 80-class model | Ultralytics' default `intersect_dicts` silently skips mismatched keys | Built explicit `checkpoint_surgery.py` with class-aware remapping |

## AI Agent Skill

This project includes an AI agent skill (`skills/advancing-snn-fewshot-detection/SKILL.md`) designed for use with Claude Code or similar AI coding assistants. The skill encodes:

- The validated research route and phase model
- Evidence-gated progress rules
- Persistent state management via `.research-memory/`
- Known failure patterns and their fixes
- The proven first-benchmark pipeline

This is particularly useful for long-running research projects where context is lost between sessions.

## References

- **SpikeYOLO:** Li et al., "Integer-Valued Training and Spike-Driven Inference Spiking Neural Network for High-performance and Energy-efficient Object Detection" (ECCV 2024, Best Paper Candidate)
- **TET:** Deng et al., "Temporal Efficient Training of Spiking Neural Network via Gradient Re-weighting" (ICLR 2022)
- **FEAT:** Ye et al., "Few-Shot Learning via Embedding Adaptation with Set-to-Set Functions" (CVPR 2020)
- **RENet:** Kang et al., "Relational Embedding for Few-Shot Classification" (ICCV 2021)
- **FsDet/TFA:** Wang et al., "Frustratingly Simple Few-Shot Object Detection" (ICML 2020)
- **FPD:** Wang et al., "Fine-Grained Prototypes Distillation for Few-Shot Object Detection" (AAAI 2024)
- **DeFRCN:** Qiao et al., "DeFRCN: Decoupled Faster R-CNN for Few-Shot Object Detection" (ICCV 2021)

## License

This project's own code (under `src/`, `configs/`, `scripts/`, `tests/`) is released under the MIT License.

Note that the third-party dependencies have their own licenses:
- SpikeYOLO: AGPL-3.0
- FsDet: Apache-2.0
- Others: Check their respective repositories

Please respect all upstream licenses when using this project.
