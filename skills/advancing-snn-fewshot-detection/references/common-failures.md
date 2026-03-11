# Common Failures

## Contents

- Route design failures
- Evaluation failures
- Runtime failures
- Minimal recovery ladders

## Route Design Failures

### Failure: Hard-splicing all reference repos at once

Symptom:

- the plan tries to mix `SpikeYOLO`, `TET`, `FEAT`, and `RENet` in one first build

Why it fails:

- too many moving parts
- impossible to attribute failure
- detector, training, and few-shot logic are not yet separated

First response:

- lock the baseline detector first
- keep one research question active at a time
- record the staged integration order in `decision-log.md`

### Failure: Treating `FEAT` or `RENet` as ready-made detectors

Symptom:

- the plan assumes their original training scripts can be dropped into dense detection

Why it fails:

- both are few-shot classification references, not full detectors

First response:

- borrow support/query representation logic only
- keep the detector training path separate

### Failure: Applying `TET` directly to `bbox` regression

Symptom:

- `bbox` instability appears right after adding temporal classification-style supervision

Why it fails:

- `bbox` is a sensitive continuous regression branch

First response:

- revert `bbox` changes first
- keep `TET`-style ideas on `cls/objectness`
- rerun a controlled ablation

### Failure: Introducing heavy `RENet` too early

Symptom:

- memory spikes, unstable training, unclear gains

Why it fails:

- dense detection plus temporal unrolling plus heavy relation modeling is expensive and hard to debug

First response:

- delay `RENet`
- if relation modeling is still needed, start with a lightweight cross-attention variant only after FEAT-style adaptation is understood

### Failure: Using `Gen1` as the only final few-shot benchmark

Symptom:

- conclusions about novel-class few-shot detection are drawn from a two-class setting

Why it fails:

- `Gen1` is valuable for baseline validation, but class diversity is limited for formal few-shot evaluation

First response:

- keep `Gen1` for detector validation
- add or plan a richer few-shot protocol with more categories

### Failure: Ignoring licensing constraints

Symptom:

- the project assumes future closed use while relying on `SpikeYOLO`

Why it fails:

- codebase choice can impose downstream licensing constraints

First response:

- record the risk in `decision-log.md`
- treat it as a route constraint, not a side note

## Evaluation Failures

### Failure: Comparing incompatible metrics

Symptom:

- one result uses `mAP@0.5`, another uses `mAP@0.5:0.95`, and they are discussed as if identical

First response:

- normalize the comparison table
- write the protocol next to every metric

### Failure: No clear base/novel protocol

Symptom:

- the project says "few-shot" but cannot name the split or shot setting

First response:

- stop adding modules
- write the protocol first
- then rerun the baseline under that protocol

### Failure: Multiple variable clusters changed at once

Symptom:

- architecture, data split, loss, and time steps change in one experiment

First response:

- split the change into smaller ablations
- mark the combined run as exploratory, not conclusive

## Runtime Failures

### Failure: OOM during training

Minimal recovery ladder:

1. lower `batch size`
2. enable AMP or mixed precision
3. add gradient accumulation if needed
4. reduce input resolution
5. reduce SNN time steps

Do not change architecture and data protocol in the same repair step.

### Failure: Training becomes unstable after a new module

Minimal recovery ladder:

1. confirm the baseline still reproduces
2. revert the newest module only
3. rerun the nearest controlled ablation
4. check whether the failure belongs to training, data, or metric code

### Failure: Report cannot be reproduced later

Symptom:

- there is no seed, command, config delta, or artifact path

First response:

- do not treat the result as final evidence
- reconstruct the run record before making conclusions

## Minimal Recovery Ladders

Use these defaults when blocked:

- baseline unclear: go back to Phase 2 and recover a runnable detector baseline
- loss unclear: isolate one loss or supervision change and compare against baseline
- few-shot unclear: freeze detection recipe and debug the support/query protocol only
- checkpoint unclear: rewrite `current-state.json` and `checkpoints/latest.md` before any new experiment
