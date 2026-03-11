#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_GOAL = (
    "Use spiking neural networks under few-shot constraints for object detection "
    "or object recognition."
)

DEFAULT_ROUTE = [
    "Start from a directly trained SNN detector baseline.",
    "Use TET-style temporal supervision conservatively and prefer cls/objectness before bbox.",
    "Use FEAT-style support/query adaptation before RENet-style relation modeling.",
    "Do not treat Gen1 alone as the final few-shot benchmark.",
]

PHASE_NAMES = {
    0: "problem-framing",
    1: "codebase-and-environment",
    2: "baseline-reproduction",
    3: "training-enhancement",
    4: "few-shot-adaptation",
    5: "comparison-and-failure-analysis",
    6: "reporting-and-next-cycle",
}


def now_utc() -> str:
    return (
        datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z")
    )


def timestamp_slug() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")


def resolve_root(project_root: str | None) -> Path:
    return Path(project_root or os.getcwd()).expanduser().resolve()


def memory_paths(project_root: Path) -> dict[str, Path]:
    memory_dir = project_root / ".research-memory"
    checkpoints_dir = memory_dir / "checkpoints"
    return {
        "memory_dir": memory_dir,
        "checkpoints_dir": checkpoints_dir,
        "state": memory_dir / "current-state.json",
        "experiments": memory_dir / "experiment-log.md",
        "decisions": memory_dir / "decision-log.md",
        "latest_checkpoint": checkpoints_dir / "latest.md",
    }


def ensure_memory_dirs(paths: dict[str, Path]) -> None:
    paths["memory_dir"].mkdir(parents=True, exist_ok=True)
    paths["checkpoints_dir"].mkdir(parents=True, exist_ok=True)


def write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def read_state(paths: dict[str, Path]) -> dict:
    state_path = paths["state"]
    if not state_path.exists():
        raise SystemExit(
            f"State file not found: {state_path}\n"
            "Run `init` first to create .research-memory."
        )
    return json.loads(state_path.read_text(encoding="utf-8"))


def write_text_if_missing(path: Path, content: str) -> None:
    if not path.exists():
        path.write_text(content, encoding="utf-8")


def append_markdown(path: Path, entry: str) -> None:
    with path.open("a", encoding="utf-8") as handle:
        if handle.tell() and not entry.startswith("\n"):
            handle.write("\n")
        handle.write(entry.rstrip() + "\n")


def phase_name_for(phase_id: int | None, fallback: str) -> str:
    if phase_id is None:
        return fallback
    return PHASE_NAMES.get(phase_id, fallback)


def bullet_block(items: list[str], fallback: str) -> str:
    clean_items = [item.strip() for item in items if item and item.strip()]
    if not clean_items:
        clean_items = [fallback]
    return "\n".join(f"- {item}" for item in clean_items)


def default_state(project_root: Path, project_name: str | None, goal: str | None) -> dict:
    ts = now_utc()
    return {
        "project_name": project_name or project_root.name,
        "goal": goal or DEFAULT_GOAL,
        "project_context": {
            "problem_statement": "SNN plus few-shot detection or object recognition, not only few-shot classification.",
            "core_route": DEFAULT_ROUTE,
            "core_components": {
                "detector_baseline": "SpikeYOLO or another directly trained SNN detector baseline",
                "training_enhancement": "TET-style temporal supervision for cls/objectness before bbox",
                "few_shot_adaptation": "FEAT-style support/query prototype adaptation",
                "relation_module": "Lightweight RENet-style query-support relation modeling",
            },
            "dataset_notes": [
                "Gen1 is good for baseline validation but limited for novel-class few-shot evaluation.",
                "Prefer a richer event-detection split for formal few-shot conclusions.",
            ],
        },
        "phase": {
            "id": 0,
            "name": PHASE_NAMES[0],
            "status": "in_progress",
        },
        "current_track": "baseline-detector",
        "current_hypothesis": "",
        "last_experiment": None,
        "next_action": (
            "Lock the baseline detector route, evaluation constraints, and first sanity run."
        ),
        "blockers": [],
        "updated_at": ts,
    }


def initial_experiment_log() -> str:
    return "# Experiment Log\n\nUse one section per meaningful run, failed run, or analysis step.\n"


def initial_decision_log() -> str:
    return "# Decision Log\n\nRecord route-level decisions, delays, and rejections here.\n"


def render_checkpoint(
    *,
    project_root: Path,
    state: dict,
    focus: str,
    completed: list[str],
    evidence: list[str],
    decisions: list[str],
    risks: list[str],
    next_action: str,
    required_input: str,
    blocker_condition: str,
) -> str:
    phase = state.get("phase", {})
    return f"""# Checkpoint

- Timestamp: {now_utc()}
- Project root: `{project_root}`
- Current phase: {phase.get("id", "?")} / `{phase.get("name", "unknown")}` / `{phase.get("status", "unknown")}`
- Current track: `{state.get("current_track", "unknown")}`
- Focus: {focus}

## Completed

{bullet_block(completed, "No completed items were recorded.")}

## Evidence

{bullet_block(evidence, "Fresh evidence was not recorded yet.")}

## Decisions Locked

{bullet_block(decisions, "No new route-level decisions were recorded.")}

## Open Risks

{bullet_block(risks, "No active risk was recorded.")}

## Exact Next Action

- Next step: {next_action}
- Required input or file: {required_input}
- Blocker condition: {blocker_condition}
"""


def command_init(args: argparse.Namespace) -> int:
    project_root = resolve_root(args.project_root)
    paths = memory_paths(project_root)
    ensure_memory_dirs(paths)

    if args.force or not paths["state"].exists():
        write_json(paths["state"], default_state(project_root, args.project_name, args.goal))

    write_text_if_missing(paths["experiments"], initial_experiment_log())
    write_text_if_missing(paths["decisions"], initial_decision_log())

    state = read_state(paths)
    write_text_if_missing(
        paths["latest_checkpoint"],
        render_checkpoint(
            project_root=project_root,
            state=state,
            focus="Initial research memory bootstrap",
            completed=["Created .research-memory structure."],
            evidence=["State file and logs were initialized."],
            decisions=["No route-level decision has been logged yet."],
            risks=["Project route is not fully locked yet."],
            next_action=state.get("next_action", "Define the next concrete step."),
            required_input="Read current-state.json and lock the next bounded action.",
            blocker_condition="Route ambiguity remains unresolved.",
        ),
    )

    print(f"Initialized research memory at: {paths['memory_dir']}")
    return 0


def command_show_state(args: argparse.Namespace) -> int:
    project_root = resolve_root(args.project_root)
    state = read_state(memory_paths(project_root))
    phase = state.get("phase", {})
    last_experiment = state.get("last_experiment") or {}
    blockers = state.get("blockers") or []

    lines = [
        f"Project: {state.get('project_name', project_root.name)}",
        f"Goal: {state.get('goal', '')}",
        f"Phase: {phase.get('id', '?')} / {phase.get('name', 'unknown')} / {phase.get('status', 'unknown')}",
        f"Track: {state.get('current_track', 'unknown')}",
        f"Hypothesis: {state.get('current_hypothesis', '')}",
        f"Next action: {state.get('next_action', '')}",
        f"Last experiment: {last_experiment.get('title', 'none')}",
        f"Last summary: {last_experiment.get('summary', 'none')}",
        "Blockers:",
    ]
    if blockers:
        lines.extend(f"- {item}" for item in blockers)
    else:
        lines.append("- none")

    print("\n".join(lines))
    return 0


def command_update_phase(args: argparse.Namespace) -> int:
    project_root = resolve_root(args.project_root)
    paths = memory_paths(project_root)
    state = read_state(paths)
    phase = state.get("phase", {})

    phase_id = args.phase_id if args.phase_id is not None else phase.get("id", 0)
    phase_name = args.phase_name or phase_name_for(phase_id, phase.get("name", "unknown"))

    state["phase"] = {
        "id": phase_id,
        "name": phase_name,
        "status": args.status or phase.get("status", "in_progress"),
    }

    if args.track is not None:
        state["current_track"] = args.track
    if args.hypothesis is not None:
        state["current_hypothesis"] = args.hypothesis
    if args.next_action is not None:
        state["next_action"] = args.next_action

    if args.clear_blockers:
        state["blockers"] = []
    elif args.blocker:
        state["blockers"] = args.blocker

    state["updated_at"] = now_utc()
    write_json(paths["state"], state)
    print(f"Updated phase to {phase_id} / {phase_name}")
    return 0


def command_log_experiment(args: argparse.Namespace) -> int:
    project_root = resolve_root(args.project_root)
    paths = memory_paths(project_root)
    state = read_state(paths)
    phase = state.get("phase", {})
    timestamp = now_utc()

    phase_id = args.phase_id if args.phase_id is not None else phase.get("id", "?")
    phase_name = args.phase_name or phase.get("name", "unknown")
    track = args.track or state.get("current_track", "unknown")
    hypothesis = args.hypothesis or state.get("current_hypothesis", "")

    entry = f"""## {args.title}

- Timestamp: {timestamp}
- Phase: {phase_id} / `{phase_name}`
- Track: `{track}`
- Goal: {args.goal}
- Hypothesis: {hypothesis or "not recorded"}

### Change

- What changed: {args.change}
- What stayed frozen: {args.frozen or "not recorded"}

### Execution

- Command: `{args.command}`
- Key config delta: {args.config_delta or "not recorded"}
- Seed: {args.seed or "not recorded"}

### Evidence

Metrics:
{bullet_block(args.metric or [], "not recorded")}

Artifacts:
{bullet_block(args.artifact or [], "not recorded")}

- Log path: {args.log_path or "not recorded"}

### Result

- Outcome: {args.result}
- Failure or success condition: {args.condition or "not recorded"}

### Conclusion

- What this means: {args.conclusion}
- What not to conclude: {args.not_conclude or "not recorded"}
- Next action: {args.next_action or state.get("next_action", "not recorded")}
"""
    append_markdown(paths["experiments"], entry)

    state["last_experiment"] = {
        "timestamp": timestamp,
        "title": args.title,
        "summary": args.result,
    }
    if args.track:
        state["current_track"] = args.track
    if args.hypothesis:
        state["current_hypothesis"] = args.hypothesis
    if args.next_action:
        state["next_action"] = args.next_action
    state["updated_at"] = timestamp
    write_json(paths["state"], state)

    print(f"Logged experiment: {args.title}")
    return 0


def command_log_decision(args: argparse.Namespace) -> int:
    project_root = resolve_root(args.project_root)
    paths = memory_paths(project_root)
    state = read_state(paths)
    timestamp = now_utc()

    entry = f"""## {args.title}

- Timestamp: {timestamp}
- Decision: {args.decision}
- Why: {args.why}
- Impact: {args.impact or "not recorded"}
- Revisit when: {args.revisit_when or "not recorded"}
"""
    append_markdown(paths["decisions"], entry)

    state["updated_at"] = timestamp
    write_json(paths["state"], state)
    print(f"Logged decision: {args.title}")
    return 0


def command_write_checkpoint(args: argparse.Namespace) -> int:
    project_root = resolve_root(args.project_root)
    paths = memory_paths(project_root)
    state = read_state(paths)

    checkpoint = render_checkpoint(
        project_root=project_root,
        state=state,
        focus=args.focus,
        completed=args.completed or [],
        evidence=args.evidence or [],
        decisions=args.decision or [],
        risks=args.risk or (state.get("blockers") or []),
        next_action=args.next_action or state.get("next_action", "not recorded"),
        required_input=args.required_input or "Read current-state.json and the latest experiment entry.",
        blocker_condition=args.blocker_condition or "A required input, run, or artifact is missing.",
    )

    paths["latest_checkpoint"].write_text(checkpoint, encoding="utf-8")
    dated_path = paths["checkpoints_dir"] / f"{timestamp_slug()}-checkpoint.md"
    dated_path.write_text(checkpoint, encoding="utf-8")

    state["updated_at"] = now_utc()
    write_json(paths["state"], state)

    print(f"Wrote checkpoint: {paths['latest_checkpoint']}")
    print(f"Archived copy: {dated_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Manage persistent research state for long-run SNN few-shot detection experiments."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init", help="Initialize .research-memory in the project root.")
    init_parser.add_argument("--project-root", help="Project root. Defaults to the current working directory.")
    init_parser.add_argument("--project-name", help="Optional project name override.")
    init_parser.add_argument("--goal", help="Optional project goal override.")
    init_parser.add_argument("--force", action="store_true", help="Overwrite the state file if it exists.")
    init_parser.set_defaults(func=command_init)

    show_parser = subparsers.add_parser("show-state", help="Print a readable state summary.")
    show_parser.add_argument("--project-root", help="Project root. Defaults to the current working directory.")
    show_parser.set_defaults(func=command_show_state)

    update_parser = subparsers.add_parser("update-phase", help="Update current phase and live state.")
    update_parser.add_argument("--project-root", help="Project root. Defaults to the current working directory.")
    update_parser.add_argument("--phase-id", type=int, help="Numeric phase id.")
    update_parser.add_argument("--phase-name", help="Phase name override.")
    update_parser.add_argument(
        "--status",
        choices=["not_started", "in_progress", "blocked", "completed"],
        help="Phase status.",
    )
    update_parser.add_argument("--track", help="Current research track label.")
    update_parser.add_argument("--hypothesis", help="Current active hypothesis.")
    update_parser.add_argument("--next-action", help="Exact next action.")
    update_parser.add_argument("--blocker", action="append", help="Active blocker. Repeat as needed.")
    update_parser.add_argument("--clear-blockers", action="store_true", help="Clear blockers.")
    update_parser.set_defaults(func=command_update_phase)

    experiment_parser = subparsers.add_parser("log-experiment", help="Append an experiment entry.")
    experiment_parser.add_argument("--project-root", help="Project root. Defaults to the current working directory.")
    experiment_parser.add_argument("--title", required=True, help="Experiment title.")
    experiment_parser.add_argument("--goal", required=True, help="What this experiment tried to learn.")
    experiment_parser.add_argument("--change", required=True, help="What changed in this experiment.")
    experiment_parser.add_argument("--command", required=True, help="Command or run identifier.")
    experiment_parser.add_argument("--result", required=True, help="Observed outcome.")
    experiment_parser.add_argument("--conclusion", required=True, help="What the result means.")
    experiment_parser.add_argument("--phase-id", type=int, help="Optional phase id override.")
    experiment_parser.add_argument("--phase-name", help="Optional phase name override.")
    experiment_parser.add_argument("--track", help="Track label override.")
    experiment_parser.add_argument("--hypothesis", help="Hypothesis override.")
    experiment_parser.add_argument("--frozen", help="What stayed unchanged.")
    experiment_parser.add_argument("--config-delta", help="Key config delta.")
    experiment_parser.add_argument("--seed", help="Seed or seed policy.")
    experiment_parser.add_argument("--metric", action="append", help="Metric line. Repeat as needed.")
    experiment_parser.add_argument("--artifact", action="append", help="Artifact path. Repeat as needed.")
    experiment_parser.add_argument("--log-path", help="Primary log path.")
    experiment_parser.add_argument("--condition", help="Failure or success condition.")
    experiment_parser.add_argument("--not-conclude", help="What this experiment does not prove.")
    experiment_parser.add_argument("--next-action", help="Next action to store in current state.")
    experiment_parser.set_defaults(func=command_log_experiment)

    decision_parser = subparsers.add_parser("log-decision", help="Append a route-level decision entry.")
    decision_parser.add_argument("--project-root", help="Project root. Defaults to the current working directory.")
    decision_parser.add_argument("--title", required=True, help="Decision title.")
    decision_parser.add_argument("--decision", required=True, help="The decision that was made.")
    decision_parser.add_argument("--why", required=True, help="Why this decision was made.")
    decision_parser.add_argument("--impact", help="Immediate project impact.")
    decision_parser.add_argument("--revisit-when", help="Condition for revisiting the decision.")
    decision_parser.set_defaults(func=command_log_decision)

    checkpoint_parser = subparsers.add_parser("write-checkpoint", help="Write latest and archived checkpoints.")
    checkpoint_parser.add_argument("--project-root", help="Project root. Defaults to the current working directory.")
    checkpoint_parser.add_argument("--focus", required=True, help="Short checkpoint focus.")
    checkpoint_parser.add_argument("--completed", action="append", help="Completed item. Repeat as needed.")
    checkpoint_parser.add_argument("--evidence", action="append", help="Evidence item. Repeat as needed.")
    checkpoint_parser.add_argument("--decision", action="append", help="Decision item. Repeat as needed.")
    checkpoint_parser.add_argument("--risk", action="append", help="Open risk. Repeat as needed.")
    checkpoint_parser.add_argument("--next-action", help="Exact next action.")
    checkpoint_parser.add_argument("--required-input", help="Required input or file for the next action.")
    checkpoint_parser.add_argument("--blocker-condition", help="Condition that would block the next action.")
    checkpoint_parser.set_defaults(func=command_write_checkpoint)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
