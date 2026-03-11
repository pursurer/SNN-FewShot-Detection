# Phase Model

## Contents

- Phase 0: Problem framing and route lock
- Phase 1: Codebase and environment validation
- Phase 2: Baseline reproduction and sanity run
- Phase 3: Training enhancement and loss ablation
- Phase 4: Few-shot adaptation integration
- Phase 5: Comparison and failure analysis
- Phase 6: Reporting and next-cycle planning

## Phase 0: Problem Framing And Route Lock

Use this phase when the project direction is still ambiguous.

Focus:

- confirm the task is detection, not only classification
- choose the primary detector baseline
- define how `TET`, `FEAT`, and `RENet` enter the route
- note dataset and evaluation limitations up front

Minimum deliverables:

- one-sentence problem statement
- one decision entry naming the primary baseline
- one decision entry stating the integration order
- an initial `current-state.json`

Default exit gate:

- the project can say what the next executable baseline step is
- the route does not try to merge all repositories at once

## Phase 1: Codebase And Environment Validation

Use this phase when the route is clear but the codebase is not yet runnable.

Focus:

- identify the main repo or detector backbone
- confirm environment creation, dependencies, and entry commands
- note license constraints if they affect downstream usage

Minimum deliverables:

- environment note or setup log
- one successful import, script help call, or smoke entry command
- one decision entry recording why this repo is the primary base

Default exit gate:

- there is a concrete command path for training or evaluation
- toolchain uncertainty is low enough to attempt a sanity run

## Phase 2: Baseline Reproduction And Sanity Run

Use this phase before adding any new method ideas.

Focus:

- run one end-to-end baseline path
- verify metrics are emitted correctly
- verify the data split and metric protocol

Minimum deliverables:

- one recorded sanity run
- one experiment entry with command, result, and conclusion
- baseline metrics with protocol clearly named

Default exit gate:

- the baseline can run without crashing
- metrics are interpretable
- the project can say what counts as a fair comparison

If this phase is unstable, do not enter Phase 3 or Phase 4.

## Phase 3: Training Enhancement And Loss Ablation

Use this phase when the baseline detector is stable enough to compare controlled training changes.

Focus:

- test `TET`-style temporal supervision or related training improvements
- keep the architectural surface area small
- change one variable cluster at a time

Route-specific rule:

- start with `cls/objectness`
- keep `bbox` regression conservative until there is evidence that the baseline remains stable

Minimum deliverables:

- at least one ablation against the baseline
- clear config delta
- metric comparison and stability notes

Default exit gate:

- the training enhancement either shows value or is explicitly rejected
- the project knows whether to keep, revise, or drop the training change

## Phase 4: Few-Shot Adaptation Integration

Use this phase only after the detector baseline and training recipe are stable enough to support controlled few-shot changes.

Focus:

- define the `base/novel` protocol
- integrate `FEAT`-style support/query adaptation first
- delay heavy `RENet`-style relation modeling until the adaptation path is understandable

Route-specific rule:

- borrow representation logic, not the original few-shot classification training script

Minimum deliverables:

- explicit few-shot protocol note
- one few-shot adaptation experiment with durable logs
- decision entry stating whether `RENet` remains delayed or is ready for lightweight entry

Default exit gate:

- the project can separate detector failures from few-shot adaptation failures
- support/query logic is integrated without hiding the baseline behavior

## Phase 5: Comparison And Failure Analysis

Use this phase when there are at least two meaningful variants to compare.

Focus:

- compare baseline versus training-enhanced versus few-shot-adapted variants
- analyze failures, not only wins
- identify whether the main bottleneck is data, training, architecture, or evaluation

Minimum deliverables:

- comparison table or structured summary
- failure note with likely causes
- next-cycle priority order

Default exit gate:

- the project has a defensible recommendation for what to try next
- low-value branches are explicitly paused or rejected

## Phase 6: Reporting And Next-Cycle Planning

Use this phase whenever you need to hand off progress or prepare the next work cycle.

Focus:

- write a checkpoint that another session can resume from
- summarize evidence, decisions, open risks, and next action
- preserve only the context that matters

Minimum deliverables:

- updated `.research-memory/checkpoints/latest.md`
- current state with a specific next action
- summary of what not to forget next time

Default exit gate:

- a fresh agent can read the state files and continue without chat history

## Phase Transitions

Use these defaults when choosing the next phase:

- `0 -> 1`: route is stable enough to select a concrete codebase
- `1 -> 2`: environment is runnable enough for a sanity run
- `2 -> 3`: baseline is stable enough for controlled ablations
- `2 -> 4`: only if few-shot protocol is already locked and baseline evidence is strong
- `3 -> 4`: preferred route when training enhancement is understood first
- `4 -> 5`: there are at least two interpretable variants worth comparing
- `5 -> 6`: time to summarize, checkpoint, or plan the next cycle

If a phase fails, do not force the next one. Record the failure, update state, and either retry the phase or step back one phase.
