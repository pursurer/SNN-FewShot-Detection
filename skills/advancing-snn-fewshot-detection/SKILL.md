---
name: advancing-snn-fewshot-detection
description: Advances long-running spiking neural network (SNN) few-shot detection and object recognition experiments with recoverable state, phase-based execution, evidence gates, and checkpoint handoff. Use when working on 脉冲神经网络, 少样本检测, 目标识别, SpikeYOLO, TET, FEAT, RENet, interrupted research sessions, experiment planning, blocker recovery, or progress summaries across multiple sessions.
---

# Advancing SNN Few-Shot Detection

## Overview

Use this skill for one research line: spiking neural networks plus few-shot detection/object recognition.

The core rule is simple:

- Trust disk state over chat memory.
- Move one bounded experiment at a time.
- Do not claim progress without fresh evidence.
- Always leave a resume-ready checkpoint before stopping.

## Required Workflow Skills

This skill coordinates research work. It does not replace workflow discipline.

**REQUIRED START:** Use `superpowers:using-superpowers` before any action on this research line.

Choose additional workflow skills by situation:

- **Architecture, benchmark, cloud workflow, project layout, or skill changes**  
  **REQUIRED SUB-SKILL:** Use `superpowers:brainstorming` before changing the design.
- **Code implementation, wrapper updates, adapters, or benchmark tooling**  
  **REQUIRED SUB-SKILL:** Use `superpowers:test-driven-development` before production edits when practical.
- **Runtime failure, OOM, import error, training divergence, metric mismatch, smoke failure**  
  **REQUIRED SUB-SKILL:** Use `superpowers:systematic-debugging` before proposing fixes.
- **Paper reproduction, environment alignment, or repo setup debugging**  
  **RECOMMENDED SUB-SKILL:** Use `ai-paper-repro`.
- **Any success or completion claim**  
  **REQUIRED SUB-SKILL:** Use `superpowers:verification-before-completion`.
- **Long sessions, phase transitions, or context pressure**  
  **RECOMMENDED SUB-SKILL:** Use `strategic-compact` after writing a checkpoint.

When multiple skills apply, use this order:

1. `superpowers:using-superpowers`
2. process skill (`superpowers:brainstorming` or `superpowers:systematic-debugging`)
3. implementation or verification skill
4. this research skill

## Scope

Use this skill to:

- resume interrupted experiment sessions
- decide the next smallest useful experiment
- handle blockers without changing the whole route
- log experiments, decisions, and checkpoints
- summarize weekly progress from persistent state

Do not use this skill for:

- generic CV literature survey work
- unrelated model engineering tasks
- one-off coding tasks without research state
- claiming a result based only on intuition or old chat context

## Local vs Cloud Split

Default responsibility split for this project:

- local machine:
  - project structure
  - benchmark protocol files
  - code skeletons
  - wrappers
  - docs and checkpoint management
- cloud machine:
  - environment setup
  - smoke tests
  - training
  - checkpoints and outputs

Do not assume the local machine can validate runtime behavior. Do not assume the cloud machine is the right place for broad refactors.

## Default Route Anchors

Unless the project state says otherwise, assume this route:

- detector baseline: a directly trained SNN detector, usually `SpikeYOLO` or an MSD-like baseline
- training enhancement: `TET`-style temporal supervision, applied to `cls/objectness` before touching `bbox`
- few-shot adaptation stage 1: `FEAT`-style support/query prototype adaptation
- few-shot adaptation stage 2: lightweight `RENet`-style query-support relation modeling
- evaluation caution: `Gen1` is good for baseline validation, but not the only final few-shot benchmark

## First Benchmark Route

For the first COCO benchmark-style result on this project line:

- treat `stage1_base_training` metrics as sanity evidence, not the final benchmark value
- target `COCO / stage3_few_shot_finetune / 30-shot / seed0` first unless the state says another shot or seed is locked
- close the `stage1` gate before moving on:
  - require `results.csv`
  - require `best.pt` and `last.pt`
  - require no checkpoint-save traceback in the final run
- do not rely on silent shape-mismatch loading for `60-class -> 80-class` transition
- use the project-owned class-aware checkpoint surgery before the first `stage3` run
- generate `stage3` YOLO-format data from the benchmark protocol before launching `stage3`
- freeze the first benchmark budget in a project-owned config before launching the run
- keep `TET` gains off and keep `RENet` relation disabled for the first benchmark run unless the state explicitly says otherwise
- after the run completes, aggregate and report:
  - `AP`
  - `AP50`
  - `bAP`
  - `bAP50`
  - `nAP`
  - `nAP50`

Project-owned tools already proven on this line:

- `src/spike_fsod/checkpoint_surgery.py`
- `src/spike_fsod/fsod_to_yolo.py`
- `src/spike_fsod/metric_aggregation.py`
- `configs/spike_fsod/first_benchmark_stage3_30shot_seed0.yaml`

## State-First Rule

Before proposing a next step, recovery plan, or checkpoint summary:

1. Read `.research-memory/current-state.json`.
2. Read `.research-memory/checkpoints/latest.md`.
3. If experiments are involved, read `.research-memory/experiment-log.md`.
4. If route changes or trade-offs are involved, read `.research-memory/decision-log.md`.
5. If the memory files do not exist, initialize them first:

```bash
python "/Users/huigu/.cursor/skills/advancing-snn-fewshot-detection/scripts/state_manager.py" init --project-root "<project-root>"
```

Never answer from chat history alone when persistent state is expected.

Before doing any of the above, confirm the required workflow skill for the current situation has already been invoked. If not, stop and invoke it first.

## Standard Execution Loop

Copy this checklist and work through it:

```text
Research Loop:
- [ ] Invoke required workflow skill(s) for this situation
- [ ] Load current state and latest checkpoint
- [ ] Identify current phase and missing evidence
- [ ] Choose the next smallest bounded experiment or analysis step
- [ ] Execute or prepare exactly one coherent step
- [ ] Verify with logs, commands, metrics, or artifacts
- [ ] Update state and append experiment/decision records
- [ ] Write a checkpoint before stopping, compacting, or switching phase
```

Default answer structure for "what next?":

1. `Current phase`
2. `What evidence says`
3. `Next smallest step`
4. `What to log after running`

## Evidence Rules

- Do not say a run is stable unless there is a command, log, or metric confirming it.
- Do not say a method is better unless there is an explicit comparison target and config delta.
- Do not move to the next phase until the current phase has its minimum deliverables.
- If evidence is missing, say status is unknown and ask for or collect the missing evidence.

**REQUIRED SUB-SKILL:** Use `superpowers:verification-before-completion` before any success wording.

For the full gates, read [references/verification-gates.md](references/verification-gates.md).

## Memory Updates

Use the state manager for durable memory updates:

```bash
python "/Users/huigu/.cursor/skills/advancing-snn-fewshot-detection/scripts/state_manager.py" init --project-root "<project-root>"

python "/Users/huigu/.cursor/skills/advancing-snn-fewshot-detection/scripts/state_manager.py" update-phase --project-root "<project-root>" --phase-id 2 --phase-name "baseline-reproduction" --status in_progress --hypothesis "Baseline detector can train end-to-end before few-shot adaptation" --next-action "Run one sanity train/eval cycle"

python "/Users/huigu/.cursor/skills/advancing-snn-fewshot-detection/scripts/state_manager.py" log-experiment --project-root "<project-root>" --title "SpikeYOLO sanity run" --goal "Verify end-to-end baseline training" --change "No architectural changes; smoke training only" --command "python train.py --config configs/baseline.yaml" --result "Run completed with valid metrics output" --conclusion "Baseline is runnable; proceed to controlled ablations"

python "/Users/huigu/.cursor/skills/advancing-snn-fewshot-detection/scripts/state_manager.py" log-decision --project-root "<project-root>" --title "Use SpikeYOLO as primary detector baseline" --decision "Adopt SpikeYOLO-style detector before adding few-shot modules" --why "It is the most stable starting point for SNN detection in this route"

python "/Users/huigu/.cursor/skills/advancing-snn-fewshot-detection/scripts/state_manager.py" write-checkpoint --project-root "<project-root>" --focus "Baseline reproduction finished" --next-action "Start TET-style cls/objectness-only ablation"
```

Use the current workspace as `<project-root>` unless the user names another project.

For file roles and schema, read [references/memory-system.md](references/memory-system.md).

For long sessions:

- checkpoint before context shifts
- checkpoint before handoff to cloud execution
- use `strategic-compact` after the checkpoint if the session is getting large

## Phase Handling

When phase is unclear, or when you are about to switch project focus, read [references/phases.md](references/phases.md).

If resolving phase ambiguity changes architecture, benchmark rules, or training strategy:

- stop
- use `superpowers:brainstorming`
- only then update design, plan, or code

Use the phase model to avoid these common mistakes:

- mixing baseline reproduction, loss changes, and few-shot modules in one jump
- treating few-shot classification repos as ready-made detectors
- using `Gen1` as the only formal few-shot benchmark
- adding `RENet`-style relation modules before the baseline is stable

## Blocker Recovery Rules

When the user reports a blocker:

- **REQUIRED SUB-SKILL:** Use `superpowers:systematic-debugging` first
- preserve the current research direction unless there is hard evidence to re-route
- propose the smallest repair experiment first
- freeze most variables and change one variable cluster at a time
- record the blocker and the repair attempt in durable state

Examples:

- OOM: lower `batch size`, enable AMP, add gradient accumulation, then consider resolution and time steps
- unstable training: confirm baseline reproducibility before blaming the new module
- poor metrics: verify split, seeds, and metric protocol before redesigning the architecture

Route-specific reminders already observed on this project line:

- if validation crashes in `ultralytics/utils/metrics.py` due to `np.trapz`, treat it as a `NumPy 2.x` compatibility issue and confirm the `np.trapezoid` fallback path
- if checkpoint save crashes during `deepcopy(de_parallel(self.model))`, inspect transient few-shot caches such as `latest_aux` before changing the training route
- if moving from `stage1` to `stage3`, assume classifier-head shape mismatch is expected and use class-aware checkpoint surgery instead of raw `load()` assumptions

For route-specific failure patterns, read [references/common-failures.md](references/common-failures.md).

## Checkpoint Discipline

Before stopping, switching sessions, or compacting context:

1. Update `current-state.json`.
2. Append experiment and decision records if anything changed.
3. Rewrite `.research-memory/checkpoints/latest.md`.
4. Include the exact next action, required inputs, and unblock condition.

The next agent should be able to continue by reading the checkpoint and state files alone.

If the session is long or the next task is unrelated, use `strategic-compact` after writing the checkpoint.

## Stop And Ask Conditions

Stop and ask for clarification when:

- an applicable workflow skill has not been invoked yet
- the memory files and workspace state disagree
- two routes would materially change the project direction
- evaluation protocol changed, making comparisons invalid
- licensing affects whether the chosen codebase can be used
- the user asks for a conclusion that has no fresh evidence

## When Updating This Skill

If the task is to change this skill itself:

- **REQUIRED SUB-SKILL:** Use `superpowers:brainstorming` before editing
- **REQUIRED SUB-SKILL:** Use `writing-skills` when changing the skill content or structure
- **REQUIRED SUB-SKILL:** Use `superpowers:test-driven-development` for skill tests
- verify behavior with scenario-based checks before claiming the update is complete

## References

- Phase model: [references/phases.md](references/phases.md)
- Memory contract: [references/memory-system.md](references/memory-system.md)
- Verification gates: [references/verification-gates.md](references/verification-gates.md)
- Route-specific failures: [references/common-failures.md](references/common-failures.md)
- Experiment template: [templates/experiment-log.md](templates/experiment-log.md)
- Checkpoint template: [templates/checkpoint-report.md](templates/checkpoint-report.md)
- Resume template: [templates/session-resume.md](templates/session-resume.md)
