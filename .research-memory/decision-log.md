# Decision Log

Record route-level decisions, delays, and rejections here.

## Adopt staged integration route

- Timestamp: 2026-03-09T17:01:47Z
- Decision: Use a directly trained SNN detector baseline first, then TET-style training enhancement, then FEAT-style adaptation, and delay RENet-style relation modeling
- Why: This keeps baseline, training, and few-shot adaptation separable and matches the current project direction
- Impact: The next concrete task is to lock the detector baseline and first sanity run
- Revisit when: Baseline reproduction or few-shot protocol evidence forces a route change

## Select SpikeYOLO as primary phase-1 baseline codebase

- Timestamp: 2026-03-09T17:24:08Z
- Decision: Use the public SpikeYOLO repository as the primary detector codebase for phase-1 environment validation and the first sanity run
- Why: The core MSD paper did not yield an obvious official public codebase during quick search, while SpikeYOLO is available, relevant, and already part of the planned route
- Impact: Phase 1 now proceeds around repos/SpikeYOLO rather than an unspecified detector implementation
- Revisit when: An official MSD implementation appears and is clearly more aligned with the target route

## Use head-side decoupled few-shot skeleton on the design machine

- Timestamp: 2026-03-09T17:46:47Z
- Decision: Implement a SpikeFewShotDetect head, FEAT-style prototype adapter, TET cls/objectness hooks, and a lightweight RENet relation interface locally without attempting training on this machine
- Why: The current machine is for code design only, and the head-side decoupled route best preserves the original detector while preparing a clean remote training path
- Impact: Remote training can start from snn_yolov8_fewshot.yaml instead of modifying the original SpikeDetect path in place
- Revisit when: Baseline evidence or remote experiments show that neck conditioning or ROI-style few-shot classification is necessary

## Standardize project layout for local-dev and cloud-train workflow

- Timestamp: 2026-03-10T05:08:44Z
- Decision: Rename repos to third_party, keep the local SpikeYOLO modifications in place, and separate project-owned code, configs, scripts, datasets, outputs, and checkpoints at the workspace root
- Why: This makes the workspace easier to develop locally, easier to sync to cloud training machines, and less likely to mix third-party code with project-owned logic
- Impact: Future work should reference third_party/SpikeYOLO as the SNN codebase, third_party/FsDet as the protocol source, and configs/scripts/src as the project-owned execution layer
- Revisit when: The team decides to extract custom SpikeYOLO modifications completely out of the vendor tree

## Place ANN FSOD baselines and benchmark under third_party

- Timestamp: 2026-03-10T05:08:44Z
- Decision: Add FPD, SMILe-FSOD, and FsDet under third_party and treat them as baseline and benchmark reference repositories rather than code to merge into SpikeYOLO
- Why: This keeps ANN baselines and benchmark protocol available without entangling their frameworks with the SNN training codebase
- Impact: Benchmark and baseline work can proceed in parallel with SpikeYOLO-based method development
- Revisit when: A unified benchmark wrapper is introduced under src/spike_fsod

## Use project-owned COCO FSOD protocol files instead of ad hoc third-party references

- Timestamp: 2026-03-10T05:20:45Z
- Decision: Treat configs/benchmark/coco_fsod_protocol.yaml as the project-owned source of truth for COCO few-shot detection benchmark rules, dataset names, class splits, shots, and stage mapping
- Why: This avoids re-reading FsDet documentation and configs ad hoc on every later task and gives cloud scripts a stable input contract
- Impact: Subsequent cloud wrappers and SNN training configs should reference the project-owned benchmark files first, not raw third_party/FsDet docs
- Revisit when: The team adopts a different benchmark protocol or extends beyond the FsDet COCO convention

## Use project-owned cloud wrappers instead of raw third-party train.py

- Timestamp: 2026-03-10T05:39:37Z
- Decision: Route cloud-side SpikeYOLO training through scripts/cloud wrappers and src/spike_fsod/cloud_entry.py, explicitly consuming the project-owned benchmark protocol and the few-shot model config
- Why: This avoids relying on the raw hardcoded SpikeYOLO train.py and gives the project a stable cloud-side entry contract
- Impact: Future remote training should start with plan_spike_fsod_coco.sh and smoke_spike_fsod_coco.sh before full training
- Revisit when: The team later replaces the wrapper layer with a richer project-owned trainer

## Require proactive workflow skills inside the SNN research skill

- Timestamp: 2026-03-10T07:20:22Z
- Decision: Update the advancing-snn-fewshot-detection skill so it explicitly requires proactive use of using-superpowers, brainstorming, systematic-debugging, verification-before-completion, strategic-compact, and ai-paper-repro by situation
- Why: This reduces ad hoc project推进, makes future agents invoke the right process skills earlier, and hardens the skill against skipping workflow discipline under pressure
- Impact: Future sessions on this research line should route architecture changes, debugging, verification, long-session compaction, and repo reproduction through explicit workflow skills before acting
- Revisit when: The workflow proves too rigid or new recurring failure modes show that additional routing rules are needed

## Freeze first benchmark route around stage3 surgery path

- Timestamp: 2026-03-10T14:30:54Z
- Decision: For the first reportable COCO few-shot benchmark result, require a completed stage1 checkpoint gate, use class-aware stage1-to-stage3 checkpoint surgery, generate stage3 30-shot seed0 YOLO data, freeze the 61-epoch first-run budget, keep TET gains off, keep RENet disabled, and aggregate AP/AP50/bAP/bAP50/nAP/nAP50 from best.pt
- Why: This minimizes moving parts, encodes the now-proven operational route, and gives future sessions a stable reference point before any architecture or loss ablations
- Impact: not recorded
- Revisit when: not recorded
