# Verification Gates

## Contents

- Core rule
- Claim types
- Phase transition gate
- Checkpoint gate
- Red flags

## Core Rule

No progress claim without fresh evidence.

For this research route, evidence usually means one or more of:

- an executed command and its outcome
- a log snippet with a date or run identity
- a metric table with named protocol
- an artifact path such as a config, checkpoint, or report

If evidence is missing, report uncertainty instead of pretending certainty.

## Claim Types

### Claim: "The baseline runs"

Required evidence:

- the actual command or run identity
- whether it finished or failed
- the metric or output it produced

Not enough:

- "it should run now"
- "the code looks correct"
- "it worked earlier"

### Claim: "Method A is better than method B"

Required evidence:

- the exact comparison target
- the config delta
- the metric name and protocol
- enough context to know the comparison is fair

Not enough:

- isolated single-run numbers with unknown settings
- incompatible metrics such as `mAP@0.5` versus `mAP@0.5:0.95`
- changed data split without disclosure

### Claim: "We are ready for the next phase"

Required evidence:

- the previous phase's minimum deliverables exist
- `current-state.json` has been updated
- the next phase has one concrete entry action

Not enough:

- "we've done enough"
- "the direction is obvious"

### Claim: "This blocker is fixed"

Required evidence:

- the failing symptom is named
- the repair experiment is named
- the new evidence shows the symptom is gone or reduced

Not enough:

- a code change without rerun evidence
- a guess based on best practices alone

### Claim: "This checkpoint is complete"

Required evidence:

- `checkpoints/latest.md` exists and is current
- it names phase, evidence, open risks, and next action
- it can hand off the work without chat history

Not enough:

- a narrative summary with no exact next step

## Phase Transition Gate

Before changing `phase.id` or `phase.name`:

1. confirm the current phase exit gate from `references/phases.md`
2. log the last relevant experiment if one just finished
3. log any route-level decision that caused the transition
4. update `current-state.json`
5. write a new checkpoint

If any of these are missing, stay in the current phase and report what is missing.

## Checkpoint Gate

A valid checkpoint must answer these questions:

- What phase are we in?
- What just happened?
- What evidence exists?
- What remains uncertain?
- What is the exact next action?
- What condition would block or redirect that next action?

If the checkpoint cannot answer those questions, rewrite it before ending the session.

## Red Flags

Stop and reassess when you notice:

- "probably", "should", "seems", or other soft claims replacing evidence
- summaries written without reading the log files
- route changes made without `decision-log.md`
- multiple changes bundled into one experiment and called a conclusion
- new metrics reported under a different protocol without saying so
- `Gen1` used as final few-shot evidence without category-limit warning
- `TET`-style changes pushed directly into `bbox` regression without controlled evidence
