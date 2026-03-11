# Memory System

## Contents

- Principles
- File contract
- `current-state.json` schema
- Update rules
- Resume protocol
- Compaction protocol

## Principles

For long-running research, conversation memory is not enough.

Use these rules:

- persistent state on disk is the source of truth
- `current-state.json` is the live control plane
- logs are append-only whenever possible
- checkpoints are handoff artifacts, not private notes
- another session must be able to continue from files alone

## File Contract

The project root contains `.research-memory/`.

Expected files:

| File | Role | Update cadence |
|------|------|----------------|
| `.research-memory/current-state.json` | Current phase, active hypothesis, next action, latest experiment, blockers | Update whenever the active state changes |
| `.research-memory/experiment-log.md` | Append-only experiment history | Append after each meaningful run or analysis |
| `.research-memory/decision-log.md` | Route-level decisions and trade-offs | Append when a branch is locked, rejected, or delayed |
| `.research-memory/checkpoints/latest.md` | Resume-ready handoff summary | Rewrite before stopping, compacting, or switching phase |

`project-context` lives inside `current-state.json` under the `project_context` key. Keep it short and stable.

## `current-state.json` Schema

Use this structure:

```json
{
  "project_name": "脉冲神经网络_少样本检测_目标识别",
  "goal": "Use spiking neural networks under few-shot constraints for object detection or object recognition.",
  "project_context": {
    "problem_statement": "SNN + few-shot detection, not only few-shot classification.",
    "core_route": [
      "Start from a directly trained SNN detector baseline.",
      "Use TET-style training enhancements conservatively.",
      "Add FEAT-style adaptation before RENet-style relation modeling.",
      "Do not treat Gen1 alone as final few-shot evidence."
    ]
  },
  "phase": {
    "id": 2,
    "name": "baseline-reproduction",
    "status": "in_progress"
  },
  "current_track": "baseline-detector",
  "current_hypothesis": "Baseline detector can run end-to-end before few-shot modules are added.",
  "last_experiment": {
    "timestamp": "2026-03-10T12:00:00Z",
    "title": "SpikeYOLO sanity run",
    "summary": "Run completed and emitted baseline metrics."
  },
  "next_action": "Run one controlled ablation on cls/objectness-only temporal supervision.",
  "blockers": [],
  "updated_at": "2026-03-10T12:05:00Z"
}
```

Field intent:

- `project_name`: human-facing project label
- `goal`: stable high-level objective
- `project_context`: durable route constraints that should survive many sessions
- `phase`: current stage in the research loop
- `current_track`: short label such as `baseline-detector`, `loss-ablation`, `few-shot-adaptation`
- `current_hypothesis`: the main claim currently under test
- `last_experiment`: latest logged experiment summary
- `next_action`: one concrete next step, not a broad wish
- `blockers`: active blockers that still matter
- `updated_at`: last state change time

## Update Rules

Update `current-state.json` when:

- a new phase starts or a phase is blocked
- the active hypothesis changes
- the next action changes
- a new latest experiment becomes the most relevant one

Append to `experiment-log.md` when:

- a run finished
- a run failed in a meaningful way
- a metrics comparison was produced
- a manual analysis materially changed the next action

Append to `decision-log.md` when:

- choosing the primary baseline
- delaying or rejecting a method branch
- changing evaluation protocol
- locking in a dataset or split strategy

Rewrite `checkpoints/latest.md` when:

- ending the session
- before compaction
- after a phase transition
- before handing off to another agent or future self

## Resume Protocol

When resuming:

1. Read `current-state.json`.
2. Read `checkpoints/latest.md`.
3. Read `experiment-log.md` if the next action depends on the last runs.
4. Read `decision-log.md` if the request may change route or assumptions.
5. Only then answer what to do next.

The first response after resume should identify:

- current phase
- active hypothesis
- latest evidence
- next smallest step

## Compaction Protocol

Before compacting context or ending a long session:

1. make sure `current-state.json` names one exact next action
2. make sure the latest important run is in `experiment-log.md`
3. make sure route-level conclusions are in `decision-log.md`
4. rewrite `checkpoints/latest.md` with enough detail for a fresh session

Good checkpoint content:

- what was completed
- what evidence exists
- what is still uncertain
- the exact next command, file, or analysis target

Bad checkpoint content:

- vague phrases like "continue tuning later"
- claims without metrics or artifacts
- route changes that are not reflected in `decision-log.md`
