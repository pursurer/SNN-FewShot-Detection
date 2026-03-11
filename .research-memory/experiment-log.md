# Experiment Log

Use one section per meaningful run, failed run, or analysis step.

## SpikeYOLO codebase intake on local machine

- Timestamp: 2026-03-09T17:24:08Z
- Phase: 1 / `codebase-and-environment`
- Track: `baseline-detector`
- Goal: Lock the primary detector codebase and test the minimum local entry path
- Hypothesis: SpikeYOLO is the most practical first baseline codebase, but local environment mismatch blocks a direct sanity run

### Change

- What changed: Cloned repos/SpikeYOLO and tested the local YOLO import entry
- What stayed frozen: not recorded

### Execution

- Command: `git clone https://github.com/BICLab/SpikeYOLO.git repos/SpikeYOLO && python3 -c "from ultralytics import YOLO; print('YOLO import ok')"`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- repos/SpikeYOLO/README.md
- repos/SpikeYOLO/environment.yaml
- repos/SpikeYOLO/train.py

- Log path: Local shell output: Python 3.14.3, Darwin arm64, YOLO import failure due to missing cv2 and torch

### Result

- Outcome: Repository cloned successfully, but the local import failed with ModuleNotFoundError: No module named 'cv2'
- Failure or success condition: not recorded

### Conclusion

- What this means: The codebase is locked, but the local macOS environment is not yet compatible with the published Linux/CUDA-oriented setup
- What not to conclude: This does not prove the repository itself is broken or unreproducible on a proper runtime
- Next action: Set up or locate a compatible Linux/CUDA Python 3.9 runtime, then rerun minimal import and entry validation

## SpikeYOLO few-shot skeleton integration on design machine

- Timestamp: 2026-03-09T17:46:48Z
- Phase: 1 / `codebase-and-environment`
- Track: `fewshot-head-skeleton-design`
- Goal: Wire a non-breaking few-shot head skeleton into SpikeYOLO for later remote training
- Hypothesis: A head-side decoupled few-shot skeleton can be integrated locally while runtime validation remains deferred to a compatible training machine

### Change

- What changed: Added FEAT/RENet-inspired adapter modules, a SpikeFewShotDetect head, a v8FewShotDetectionLoss skeleton, a snn_yolov8_fewshot.yaml config, and a local design document
- What stayed frozen: not recorded

### Execution

- Command: `Local code design changes under repos/SpikeYOLO plus syntax verification via python3 -m py_compile`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- repos/SpikeYOLO/ultralytics/nn/modules/few_shot.py
- repos/SpikeYOLO/ultralytics/nn/modules/yolo_spikformer.py
- repos/SpikeYOLO/ultralytics/nn/tasks.py
- repos/SpikeYOLO/ultralytics/utils/loss.py
- repos/SpikeYOLO/ultralytics/models/yolo/detect/train.py
- repos/SpikeYOLO/ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml
- docs/plans/2026-03-10-spiking-fewshot-head-design.md

- Log path: Syntax check passed with python3 -m py_compile; ReadLints reported no errors on modified files

### Result

- Outcome: All modified Python files compiled successfully, the new config and design doc were created, and no linter errors were reported
- Failure or success condition: not recorded

### Conclusion

- What this means: The design machine now contains a remote-trainable few-shot code skeleton while preserving the original SpikeYOLO baseline path
- What not to conclude: This does not prove the remote runtime, data protocol, or few-shot training loop are already correct
- Next action: Use a compatible Linux/CUDA runtime to import the modified repo and smoke-test snn_yolov8_fewshot.yaml

## Training-friendly workspace reorganization

- Timestamp: 2026-03-10T05:08:44Z
- Phase: 1 / `codebase-and-environment`
- Track: `training-friendly-reorg`
- Goal: Restructure the project into a local-dev/cloud-train friendly layout without losing existing research state or SpikeYOLO few-shot modifications
- Hypothesis: A standardized workspace layout will make the next benchmark and cloud-entry tasks easier without disrupting the existing SpikeYOLO few-shot skeleton

### Change

- What changed: Renamed repos to third_party, created src/configs/scripts/datasets/outputs/checkpoints directories, added placeholder README files, and cloned FPD, SMILe-FSOD, and FsDet into third_party
- What stayed frozen: not recorded

### Execution

- Command: `Workspace reorganization and verification via ls/git status/glob checks`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- third_party/SpikeYOLO
- third_party/FPD
- third_party/SMILe-FSOD
- third_party/FsDet
- src/spike_fsod/README.md
- configs/benchmark/README.md
- scripts/cloud/README.md
- datasets/README.md
- docs/benchmark-notes/2026-03-10-coco-fsod-baselines.md

- Log path: Shell verification confirmed new root directories and preserved SpikeYOLO git modifications

### Result

- Outcome: The new root layout is in place, third_party contains all planned reference repositories, .research-memory remained intact, and SpikeYOLO still contains the local few-shot modifications
- Failure or success condition: not recorded

### Conclusion

- What this means: The project now has a cleaner separation between third-party code, project-owned layers, benchmark notes, and future cloud training entry points
- What not to conclude: This does not yet mean the benchmark protocol files or cloud training wrapper scripts are implemented
- Next action: Translate the FsDet COCO few-shot protocol into project-owned benchmark files and replace raw third-party training entry usage with a cloud wrapper

## Project-owned COCO FSOD benchmark protocol extraction

- Timestamp: 2026-03-10T05:20:45Z
- Phase: 1 / `codebase-and-environment`
- Track: `benchmark-protocol-config`
- Goal: Turn the FsDet COCO few-shot benchmark into project-owned configuration and documentation
- Hypothesis: A project-owned COCO FSOD benchmark protocol file will make cloud-side training wrappers and baseline comparisons more reliable

### Change

- What changed: Added configs/benchmark/coco_fsod_protocol.yaml, configs/benchmark/coco_fsod_protocol.md, updated configs/benchmark/README.md, and clarified FsDet runtime dataset layout in datasets/README.md
- What stayed frozen: not recorded

### Execution

- Command: `Read FsDet dataset docs, training instructions, builtin metadata, and COCO config files; then authored project-owned benchmark files`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- configs/benchmark/coco_fsod_protocol.yaml
- configs/benchmark/coco_fsod_protocol.md
- configs/benchmark/README.md
- datasets/README.md

- Log path: Verification via file inspection and ReadLints; no lint errors reported on the new benchmark files

### Result

- Outcome: Project-owned benchmark files now define COCO base/novel classes, dataset registry names, shots, seeds, stage mapping, and the trainval2014 runtime caveat
- Failure or success condition: not recorded

### Conclusion

- What this means: The workspace now has a stable benchmark protocol source of truth for ANN baseline comparisons and future SNN cloud wrappers
- What not to conclude: This does not yet implement the cloud wrapper scripts or make the training machine runnable
- Next action: Implement project-owned cloud training wrapper scripts that load the benchmark protocol and the SpikeYOLO few-shot config

## Project-owned cloud wrapper layer for SpikeYOLO few-shot training

- Timestamp: 2026-03-10T05:39:37Z
- Phase: 1 / `codebase-and-environment`
- Track: `cloud-wrapper-entry`
- Goal: Provide remote wrappers that read the project-owned COCO benchmark protocol and the SpikeYOLO few-shot model config
- Hypothesis: A project-owned cloud wrapper layer can make remote SpikeYOLO few-shot training reproducible without relying on hardcoded third-party scripts

### Change

- What changed: Added src/spike_fsod/cloud_entry.py, package init files, unittest coverage, a COCO SpikeYOLO data config template, and plan/smoke/train wrappers under scripts/cloud
- What stayed frozen: not recorded

### Execution

- Command: `python3 -m unittest discover -s tests -p test_cloud_entry.py && bash scripts/cloud/plan_spike_fsod_coco.sh (dry-run)`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- src/spike_fsod/cloud_entry.py
- src/__init__.py
- src/spike_fsod/__init__.py
- tests/test_cloud_entry.py
- scripts/cloud/plan_spike_fsod_coco.sh
- scripts/cloud/smoke_spike_fsod_coco.sh
- scripts/cloud/train_spike_fsod_coco.sh
- configs/spike_fsod/coco_spike_fsod_data.template.yaml
- scripts/cloud/README.md

- Log path: Unit tests passed; py_compile passed; plan wrapper produced a valid JSON execution plan

### Result

- Outcome: Three unit tests passed, the cloud_entry module compiled successfully, shell wrappers passed bash syntax checks, and the plan wrapper emitted a valid training plan JSON
- Failure or success condition: not recorded

### Conclusion

- What this means: The workspace now has a project-owned cloud entry layer that consumes benchmark and model configs instead of the raw third-party SpikeYOLO train.py
- What not to conclude: This does not yet prove that the remote environment can import ultralytics or that the filled data config matches the actual cloud dataset layout
- Next action: Fill the COCO SpikeYOLO data template on the cloud machine and execute the plan then smoke wrapper there

## RunPod cloud instance acquired

- Timestamp: 2026-03-10T06:20:59Z
- Phase: 1 / `codebase-and-environment`
- Track: `cloud-wrapper-entry`
- Goal: Record that a compatible first cloud training machine now exists for the SpikeYOLO few-shot wrapper flow
- Hypothesis: A project-owned cloud wrapper layer can make remote SpikeYOLO few-shot training reproducible without relying on hardcoded third-party scripts

### Change

- What changed: User provisioned a RunPod instance with pod id gh3mts3fidd0np and RTX 4090 x1
- What stayed frozen: not recorded

### Execution

- Command: `Cloud acquisition event only; no remote shell actions have been executed from this session yet`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- scripts/cloud/plan_spike_fsod_coco.sh
- scripts/cloud/smoke_spike_fsod_coco.sh

- Log path: not recorded

### Result

- Outcome: A remote cloud training machine is now available, removing the previous blocker of having no cloud runtime at all
- Failure or success condition: not recorded

### Conclusion

- What this means: The next concrete step is to access the pod and run the project-owned plan and smoke wrappers there
- What not to conclude: This does not yet prove the remote environment paths, dependencies, or data layout are correct
- Next action: Obtain the pod SSH or web terminal access method and start remote setup on gh3mts3fidd0np

## RunPod remote environment inspection

- Timestamp: 2026-03-10T06:44:51Z
- Phase: 1 / `codebase-and-environment`
- Track: `remote-env-inspection`
- Goal: Validate that the newly rented RunPod machine is reachable and has enough GPU, Python, and disk resources for wrapper-first validation
- Hypothesis: The first RunPod RTX 4090 machine is reachable and suitable for wrapper validation, but project sync and Python compatibility checks are still needed

### Change

- What changed: User connected to pod gh3mts3fidd0np over SSH and inspected GPU, Python, user, working directory, and disk mounts
- What stayed frozen: not recorded

### Execution

- Command: `SSH into RunPod pod and run nvidia-smi, python3 --version, whoami, pwd, df -h`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- scripts/cloud/plan_spike_fsod_coco.sh
- scripts/cloud/smoke_spike_fsod_coco.sh

- Log path: User-provided remote output: RTX 4090 24GB, CUDA 12.4, Python 3.11.10, root shell, /workspace large mount

### Result

- Outcome: Remote shell is reachable as root; the pod exposes an RTX 4090 with 24GB VRAM, driver 550.127.05, CUDA 12.4, Python 3.11.10, a 20GB container root filesystem, and a large /workspace mount
- Failure or success condition: not recorded

### Conclusion

- What this means: The machine is good enough to proceed with wrapper validation, but the project must live under /workspace rather than /, and the runtime still needs torch/package compatibility checks against the SpikeYOLO code
- What not to conclude: This does not yet prove that the base image contains a compatible torch stack for SpikeYOLO or that the cloud data config is valid
- Next action: Check torch in the remote base image, then sync the project to /workspace and run the plan wrapper there

## Remote SpikeYOLO few-shot smoke test success on RunPod

- Timestamp: 2026-03-10T07:04:19Z
- Phase: 2 / `baseline-reproduction`
- Track: `remote-smoke-success`
- Goal: Verify that the synced project, benchmark protocol, wrapper layer, and vendored SpikeYOLO can build the few-shot model on the remote machine
- Hypothesis: The remote RunPod environment can construct the SpikeYOLO few-shot model through the project-owned wrappers, so the project can move from environment setup into baseline-side smoke validation

### Change

- What changed: Installed the minimum missing Python dependencies on RunPod, synced the project to /workspace/snn_fsod_project, and ran scripts/cloud/smoke_spike_fsod_coco.sh remotely
- What stayed frozen: not recorded

### Execution

- Command: `Remote smoke wrapper on RunPod pod gh3mts3fidd0np after dependency installation and project sync`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- scripts/cloud/smoke_spike_fsod_coco.sh
- src/spike_fsod/cloud_entry.py
- third_party/SpikeYOLO/ultralytics/cfg/models/v8/snn_yolov8_fewshot.yaml

- Log path: Remote smoke output showed torch 2.4.1+cu124, successful model construction, and SMOKE_OK

### Result

- Outcome: Smoke test succeeded: the remote machine constructed snn_yolov8_fewshot, printed the model summary, and returned SMOKE_OK for stage1_base_training on coco_trainval_base -> coco_test_base
- Failure or success condition: not recorded

### Conclusion

- What this means: The cloud wrapper path is operational on the first remote machine, and the project has passed the first real remote model-construction milestone
- What not to conclude: This does not yet mean the COCO data config is real, the dataset paths are correct, or that training has started successfully
- Next action: Instantiate the cloud COCO data config and run the first base-training wrapper with real dataset paths

## Skill hardening for proactive superpowers workflow usage

- Timestamp: 2026-03-10T07:20:22Z
- Phase: 2 / `baseline-reproduction`
- Track: `remote-smoke-success`
- Goal: Make the project skill actively require the correct workflow skills during engineering推进
- Hypothesis: The remote RunPod environment can construct the SpikeYOLO few-shot model through the project-owned wrappers, so the project can move from environment setup into baseline-side smoke validation

### Change

- What changed: Updated ~/.cursor/skills/advancing-snn-fewshot-detection/SKILL.md to add required workflow-skill routing, local/cloud split guidance, stronger blocker rules, and explicit instructions for updating the skill itself
- What stayed frozen: not recorded

### Execution

- Command: `Edited the personal skill file and re-ran two representative scenario checks with readonly subagents`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- /Users/huigu/.cursor/skills/advancing-snn-fewshot-detection/SKILL.md

- Log path: wc -l confirms 246 lines; ReadLints reported no errors; scenario subagents reported workflow-skill usage

### Result

- Outcome: The updated skill now documents required workflow-skill routing, remains concise at 246 lines, and scenario rechecks showed active use of using-superpowers plus process skills such as systematic-debugging or brainstorming
- Failure or success condition: not recorded

### Conclusion

- What this means: The skill is now more likely to proactively pull in the correct superpowers workflow before research actions, debugging, or completion claims
- What not to conclude: This does not replace the need to keep validating the actual project code and remote training path
- Next action: Return to the main research flow: instantiate the cloud COCO data config and run the first base-training wrapper with real dataset paths

## Strict-provenance dataset preparation on RunPod

- Timestamp: 2026-03-10T08:00:51Z
- Phase: 2 / `baseline-reproduction`
- Track: `remote-dataset-provenance-setup`
- Goal: Prepare only real official COCO data and real FsDet/Detectron benchmark files on the remote machine without self-generated split files
- Hypothesis: With exact FsDet datasplit files and official COCO annotations in place, the remaining blocker before the first base-training wrapper is the completion and extraction of official COCO images

### Change

- What changed: Downloaded exact FsDet datasplit JSONs and 30-shot seed0 benchmark files from dl.yf.io, downloaded official COCO 2014 annotation zip from cocodataset.org, downloaded Detectron minival annotations, extracted official annotation files on RunPod, corrected URL-encoded benchmark filenames, instantiated a real remote COCO data config, and started official train2014/val2014 image downloads in the background
- What stayed frozen: not recorded

### Execution

- Command: `Remote download and extraction steps under /workspace/datasets using official COCO and dl.yf.io benchmark sources`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- /workspace/datasets/cocosplit/datasplit/5k.json
- /workspace/datasets/cocosplit/datasplit/trainvalno5k.json
- /workspace/datasets/coco/annotations/instances_train2014.json
- /workspace/datasets/coco/annotations/instances_val2014.json
- /workspace/datasets/coco/annotations/instances_minival2014.json
- /workspace/datasets/coco/annotations/instances_valminusminival2014.json
- /workspace/snn_fsod_project/configs/spike_fsod/coco_spike_fsod_data.cloud.yaml

- Log path: Remote checks confirmed exact datasplit file sizes, extracted annotation filenames, and active background downloads for train2014.zip and val2014.zip

### Result

- Outcome: Exact benchmark files are now present on RunPod, official annotation files were extracted successfully, the remote COCO data config exists, and the official train2014/val2014 image archives are actively downloading
- Failure or success condition: not recorded

### Conclusion

- What this means: The project now has verified benchmark split provenance and official annotation provenance; image download completion is the remaining blocker before the first real base-training wrapper run
- What not to conclude: This does not yet mean that COCO images are fully present, that trainval2014 is constructed, or that base-training has started
- Next action: After image downloads complete, extract train2014 and val2014, build trainval2014, and launch the first base-training wrapper

## COCO image download progress check on RunPod

- Timestamp: 2026-03-10T08:05:40Z
- Phase: 2 / `baseline-reproduction`
- Track: `remote-dataset-provenance-setup`
- Goal: Confirm whether the remaining blocker before first base-training is still the official COCO image download
- Hypothesis: With exact FsDet datasplit files and official COCO annotations in place, the remaining blocker before the first base-training wrapper is the completion and extraction of official COCO images

### Change

- What changed: Polled active train2014.zip and val2014.zip download sizes on the remote machine
- What stayed frozen: not recorded

### Execution

- Command: `Remote direct SSH progress check for /workspace/datasets/coco/train2014.zip and val2014.zip`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- /workspace/datasets/coco/train2014.zip
- /workspace/datasets/coco/val2014.zip

- Log path: Remote SSH progress check with exact byte counts and percentages

### Result

- Outcome: Downloads are still active: train2014.zip reached 36.45% and val2014.zip reached 49.58%
- Failure or success condition: not recorded

### Conclusion

- What this means: The data layer is still progressing normally; no intervention is needed yet besides waiting for official image downloads to complete
- What not to conclude: This does not yet mean the images are extracted or that trainval2014 exists
- Next action: Poll again after more download progress, then extract images and build trainval2014

## First remote base-training wrapper entered dataset scan stage

- Timestamp: 2026-03-10T09:12:01Z
- Phase: 2 / `baseline-reproduction`
- Track: `base-training-started`
- Goal: Use the real official COCO data and real FsDet benchmark files to launch the first SpikeYOLO base-training wrapper under方案A
- Hypothesis: The project-owned YOLO bridge for the FsDet base protocol is valid enough to let SpikeYOLO enter a real remote base-training run

### Change

- What changed: Completed the base-training YOLO bridge, generated a 60-class base-training data.yaml, and launched the first base-training wrapper on RunPod with STAGE=base-training, EPOCHS=1, BATCH=4, WORKERS=4
- What stayed frozen: not recorded

### Execution

- Command: `Remote command: STAGE=base-training DATA_CONFIG=/workspace/datasets/coco_fsod_yolo/base_training_30shot_seed0/data.yaml EPOCHS=1 BATCH=4 WORKERS=4 DEVICE=0 bash scripts/cloud/train_spike_fsod_coco.sh`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- /workspace/datasets/coco_fsod_yolo/base_training_30shot_seed0/data.yaml
- /workspace/snn_fsod_project/outputs/spike_fsod/stage1_base_training/base-training_30shot_seed0.console.log

- Log path: Remote training log shows Ultralytics trainer init plus dataset scanning progress reaching at least 70% of train labels

### Result

- Outcome: The training wrapper initialized successfully, overrode nc from 80 to 60, created the output directory, and entered Ultralytics label scanning on the generated base-training dataset
- Failure or success condition: not recorded

### Conclusion

- What this means: This is the first real training-stage milestone beyond smoke: the model, benchmark protocol, data bridge, and wrapper are aligned enough to begin a true base-training attempt
- What not to conclude: This does not yet prove that the first epoch completed or that baseline metrics were produced
- Next action: Continue monitoring the remote training log until dataset scan finishes and first epoch/loss lines appear

## First real training loss observed on RunPod base-training

- Timestamp: 2026-03-10T09:55:02Z
- Phase: 2 / `baseline-reproduction`
- Track: `base-training-active-first-loss`
- Goal: Verify that the first remote base-training run progresses beyond dataset scanning into actual optimization steps
- Hypothesis: After disabling early aux caching and turning plots off, the project-owned base-training wrapper can progress past initialization into real optimization steps

### Change

- What changed: Restarted the base-training wrapper after two minimal fixes: delaying few-shot aux tensor caching until loss initialization, and adding a wrapper-level plots=false override
- What stayed frozen: not recorded

### Execution

- Command: `Remote background run on RunPod with STAGE=base-training, DATA_CONFIG=/workspace/datasets/coco_fsod_yolo/base_training_30shot_seed0/data.yaml, EPOCHS=1, BATCH=4, WORKERS=4, DEVICE=0, PLOTS=false`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- /workspace/snn_fsod_project/outputs/spike_fsod/stage1_base_training/base-training_30shot_seed0.console.log
- /workspace/datasets/coco_fsod_yolo/base_training_30shot_seed0/data.yaml
- /workspace/snn_fsod_project/third_party/SpikeYOLO/ultralytics/nn/modules/yolo_spikformer.py
- /workspace/snn_fsod_project/third_party/SpikeYOLO/ultralytics/utils/loss.py
- /workspace/snn_fsod_project/scripts/cloud/train_spike_fsod_coco.sh

- Log path: Remote log now contains actual training progress lines plus GPU_mem and loss values, not only scan/init output

### Result

- Outcome: The run stayed alive and the console log produced true training progress lines. A representative line is: 1/1 2.54G 3.774 6.042 3.701 ... 640 at roughly 28% of the epoch, which confirms the model entered real optimization rather than just setup or cache building
- Failure or success condition: not recorded

### Conclusion

- What this means: The first SNN baseline run is now genuinely training on the remote machine, so the engineering chain from benchmark protocol to data bridge to cloud wrapper is operational
- What not to conclude: This does not yet mean epoch 1 finished, final metrics exist, or the run is guaranteed to complete without later errors
- Next action: Keep monitoring this run until completion or the next concrete runtime failure, then compare its artifacts to the chosen ANN baselines

## Base-training progress confirmed at mid-epoch

- Timestamp: 2026-03-10T10:01:50Z
- Phase: 2 / `baseline-reproduction`
- Track: `base-training-mid-epoch`
- Goal: Verify that the current remote base-training run is still progressing and not stalled in a pre-training stage
- Hypothesis: The current remote base-training run is healthy enough to continue and is progressing through epoch 1 rather than hanging before optimization

### Change

- What changed: Polled the live remote process, expanded the log past carriage-return progress bars, and checked process state plus GPU usage
- What stayed frozen: not recorded

### Execution

- Command: `Remote monitoring of base-training_30shot_seed0 via ps, nvidia-smi, and direct log tail inspection`
- Key config delta: not recorded
- Seed: not recorded

### Evidence

Metrics:
- not recorded

Artifacts:
- /workspace/snn_fsod_project/outputs/spike_fsod/stage1_base_training/base-training_30shot_seed0.console.log

- Log path: Remote monitoring showed a live process plus log lines such as 1/1 2.58G 3.78 5.994 3.611 ... 640 at roughly 40 percent of the epoch

### Result

- Outcome: The training run remains alive and the log now shows true epoch-1 progress near 40 percent with loss values around box=3.78 cls=5.994 dfl=3.611 and GPU memory around 2.58G
- Failure or success condition: not recorded

### Conclusion

- What this means: The current baseline run has moved well beyond initialization and is actively training; it is not stuck at the earlier setup/cache stage
- What not to conclude: This still does not mean epoch 1 finished or that final baseline metrics are ready yet
- Next action: Keep the current run alive until epoch completion or the next runtime error, then inspect produced artifacts for baseline scoring

## First baseline metrics produced but checkpoint save failed

- Timestamp: 2026-03-10T11:56:10Z
- Phase: 2 / `baseline-reproduction`
- Track: `base-training-first-results`
- Goal: Capture the first valid SpikeYOLO baseline metrics on the COCO FSOD base-training bridge and record the remaining artifact blocker
- Hypothesis: The remaining checkpoint save failure comes from transient non-leaf aux tensors on SpikeFewShotDetect rather than from the training or validation loops

### Change

- What changed: Reran 1-epoch base-training after the NumPy metrics compatibility fix under a new retry output root
- What stayed frozen: Benchmark protocol, dataset bridge, remote machine, and 1-epoch base-training config stayed fixed

### Execution

- Command: `Remote RunPod command with STAGE=base-training, SHOT=30, SEED=0, EPOCHS=1, BATCH=4, WORKERS=4, PLOTS=false, OUTPUT_ROOT=/workspace/snn_fsod_project/outputs/spike_fsod_npfix_retry`
- Key config delta: Reused the same 1-epoch base-training config after the NumPy trapz compatibility patch
- Seed: 0

### Evidence

Metrics:
- precision(B)=0.00039
- recall(B)=0.00016
- mAP50(B)=0.00022
- mAP50-95(B)=0.00004

Artifacts:
- /workspace/snn_fsod_project/outputs/spike_fsod_npfix_retry/stage1_base_training/base-training_30shot_seed0/results.csv
- /workspace/snn_fsod_project/outputs/spike_fsod_npfix_retry/stage1_base_training/base-training_30shot_seed0.console.log

- Log path: /workspace/snn_fsod_project/outputs/spike_fsod_npfix_retry/stage1_base_training/base-training_30shot_seed0.console.log

### Result

- Outcome: The retry completed epoch-1 training and validation, wrote results.csv with non-zero detection metrics, and then failed during checkpoint save with a deepcopy RuntimeError
- Failure or success condition: Success for metrics; failure for checkpoint save

### Conclusion

- What this means: The end-to-end baseline path can now emit a first reportable metric file, but transient few-shot aux caches still block best.pt/last.pt persistence until checkpoint deepcopy is sanitized
- What not to conclude: This does not yet prove that checkpoint artifacts can be saved or that the 1-epoch metric is paper-ready
- Next action: Patch the checkpoint save path so it ignores transient aux caches, verify with tests, then rerun 1 epoch to confirm last.pt and best.pt are produced

## Checkpoint deepcopy save fix verified

- Timestamp: 2026-03-10T11:56:10Z
- Phase: 2 / `baseline-reproduction`
- Track: `checkpoint-save-fix-verified`
- Goal: Remove the final checkpoint-save blocker without changing training or metric logic
- Hypothesis: Temporarily clearing transient aux caches before deepcopy is sufficient to eliminate the checkpoint save RuntimeError

### Change

- What changed: Added deepcopy_model_for_checkpoint in the vendored trainer and a regression test that simulates non-leaf latest_aux caches on SpikeFewShotDetect
- What stayed frozen: Training data, metric protocol, and the previously produced baseline results stayed unchanged

### Execution

- Command: `Remote verification via python3 -m unittest tests.test_spikeyolo_checkpoint_safety tests.test_spikeyolo_metrics_numpy_compat plus a synthetic torch.save checkpoint script on RunPod`
- Key config delta: Checkpoint deepcopy now routes through deepcopy_model_for_checkpoint, which temporarily clears latest_aux and enable_aux_cache during cloning
- Seed: 0

### Evidence

Metrics:
- remote_unittest=2/2_passed
- synthetic_checkpoint_save=success

Artifacts:
- third_party/SpikeYOLO/ultralytics/engine/trainer.py
- tests/test_spikeyolo_checkpoint_safety.py
- tests/test_spikeyolo_metrics_numpy_compat.py

- Log path: Remote verification output: CKPT_SAVE_OK True 485627 and unittest OK

### Result

- Outcome: Both regression tests passed on RunPod, and a synthetic checkpoint save succeeded while preserving the live model cache and disabling caches only on the copied checkpoint model
- Failure or success condition: Success when regression tests pass and synthetic checkpoint save completes without RuntimeError

### Conclusion

- What this means: The checkpoint-save blocker now has direct regression evidence and a concrete code fix; the remaining task is an end-to-end rerun to confirm real training now writes last.pt and best.pt
- What not to conclude: This does not yet prove the full 1-epoch training path has regenerated real last.pt and best.pt files end to end
- Next action: Launch a fresh 1-epoch base-training rerun under a new output root and monitor until results.csv plus checkpoint files appear

## First stage3 benchmark result with class-aware surgery

- Timestamp: 2026-03-10T14:30:54Z
- Phase: 2 / `baseline-reproduction`
- Track: `stage3-first-benchmark-result`
- Goal: Produce the first COCO few-shot benchmark-style result from the stabilized SNN baseline path
- Hypothesis: A class-aware stage1-to-stage3 checkpoint handoff plus a frozen first-run budget is sufficient to obtain the first reportable COCO few-shot benchmark result from the current SNN baseline path

### Change

- What changed: Closed the stage1 checkpoint gate, generated a class-aware 60-to-80 class stage3 init checkpoint, prepared the 30-shot seed0 all-class YOLO dataset, froze the first-run budget to 61 epochs, and ran the first stage3 benchmark training
- What stayed frozen: TET gains remained off, RENet relation stayed disabled, the benchmark protocol stayed fixed, and the first-run budget stayed frozen at 61 epochs / batch 4 / seed 0 / shot 30

### Execution

- Command: `Remote RunPod command with STAGE=few-shot-finetune, SHOT=30, SEED=0, EPOCHS=61, BATCH=4, WEIGHTS=/workspace/snn_fsod_project/checkpoints_spike_fsod/stage3_init/base_to_all_30shot_seed0.pt, DATA_CONFIG=/workspace/datasets/coco_fsod_yolo/few_shot_finetune_30shot_seed0/data.yaml, OUTPUT_ROOT=/workspace/snn_fsod_project/outputs/spike_fsod_stage3_first_benchmark`
- Key config delta: Used configs/spike_fsod/first_benchmark_stage3_30shot_seed0.yaml, src/spike_fsod/checkpoint_surgery.py, and src/spike_fsod/metric_aggregation.py
- Seed: 0

### Evidence

Metrics:
- AP=0.01618
- AP50=0.03003
- bAP=0.01375
- bAP50=0.02492
- nAP=0.02349
- nAP50=0.04536

Artifacts:
- /workspace/snn_fsod_project/outputs/spike_fsod_stage3_first_benchmark/stage3_few_shot_finetune/few-shot-finetune_30shot_seed0/results.csv
- /workspace/snn_fsod_project/outputs/spike_fsod_stage3_first_benchmark/stage3_few_shot_finetune/few-shot-finetune_30shot_seed0/weights/best.pt
- /workspace/snn_fsod_project/outputs/spike_fsod_stage3_first_benchmark/stage3_few_shot_finetune/few-shot-finetune_30shot_seed0/weights/last.pt
- src/spike_fsod/checkpoint_surgery.py
- src/spike_fsod/metric_aggregation.py
- configs/spike_fsod/first_benchmark_stage3_30shot_seed0.yaml

- Log path: /workspace/snn_fsod_project/outputs/spike_fsod_stage3_first_benchmark/stage3_few_shot_finetune/few-shot-finetune_30shot_seed0.console.log

### Result

- Outcome: The run completed 61 epochs without new tracebacks, produced results.csv plus best.pt and last.pt, and the project-owned metric aggregation on best.pt reported AP=0.01618, AP50=0.03003, bAP=0.01375, bAP50=0.02492, nAP=0.02349, and nAP50=0.04536
- Failure or success condition: Success when the stage3 run completes, best.pt and last.pt exist, and AP/bAP/nAP metrics are aggregated from the best checkpoint

### Conclusion

- What this means: The full stage1-to-stage3 benchmark path is now operational and reproducible, but the first SNN few-shot benchmark result remains far below ANN baselines such as FPD 30-shot nAP=20.1, TFA 30-shot AP=13.7, and DeFRCN 30-shot AP=22.6, so the next work should focus on root-cause analysis and controlled improvement rather than on more plumbing
- What not to conclude: This does not mean the method is competitive yet, does not include multi-seed averaging, and does not prove the FEAT/RENet/TET route has been fully exercised
- Next action: Analyze why the first stage3 benchmark result remains low before turning on additional few-shot or temporal modules
