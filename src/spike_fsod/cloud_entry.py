from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def _strip_comment(line: str) -> str:
    if "#" not in line:
        return line
    return line.split("#", 1)[0].rstrip()


def _parse_scalar(value: str):
    value = value.strip()
    if value in {"", "null", "None", "~"}:
        return None
    if value == "true":
        return True
    if value == "false":
        return False
    if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
        return value[1:-1]
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value


def _yaml_load_minimal(path: Path):
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    lines = []
    for raw_line in raw_lines:
        if not raw_line.strip():
            continue
        content = _strip_comment(raw_line)
        if not content.strip():
            continue
        indent = len(content) - len(content.lstrip(" "))
        lines.append((indent, content.strip()))

    root = {}
    stack = [(-1, root)]

    for index, (indent, content) in enumerate(lines):
        while len(stack) > 1 and indent <= stack[-1][0]:
            stack.pop()
        container = stack[-1][1]

        if content.startswith("- "):
            if not isinstance(container, list):
                raise ValueError(f"Unexpected list item at line {index + 1}: {content}")
            container.append(_parse_scalar(content[2:]))
            continue

        key, raw_value = content.split(":", 1)
        key = key.strip()
        raw_value = raw_value.strip()

        if not isinstance(container, dict):
            raise ValueError(f"Unexpected mapping item at line {index + 1}: {content}")

        if raw_value:
            container[key] = _parse_scalar(raw_value)
            continue

        next_container = {}
        if index + 1 < len(lines) and lines[index + 1][0] > indent and lines[index + 1][1].startswith("- "):
            next_container = []
        container[key] = next_container
        stack.append((indent, next_container))

    return root


def load_benchmark_protocol(path: Path | str) -> dict:
    benchmark_path = Path(path).resolve()
    if benchmark_path.suffix not in {".yaml", ".yml"}:
        raise ValueError(f"Expected YAML benchmark file, got: {benchmark_path}")
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark config not found: {benchmark_path}")
    return _yaml_load_minimal(benchmark_path)


def ensure_vendor_import_paths(project_root: Path | str) -> list[str]:
    """Ensure vendored third-party repos needed for cloud wrappers are importable."""
    project_root = Path(project_root).resolve()
    candidate_roots = [
        project_root / "third_party" / "SpikeYOLO",
    ]
    added = []
    for candidate in candidate_roots:
        candidate_str = str(candidate)
        if candidate.exists() and candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)
            added.append(candidate_str)
        elif candidate.exists():
            added.append(candidate_str)
    return added


def _seed_suffix(protocol: dict, seed: int) -> str:
    naming_rule = protocol["seeds"]["naming_rule"]
    if seed == 0:
        return naming_rule["seed0_suffix"]
    return naming_rule["seedN_suffix"].format(seed=seed)


def resolve_stage_name(protocol: dict, stage_name: str, shot: int, seed: int) -> dict:
    stage_aliases = {
        "base-training": "stage1_base_training",
        "base_training": "stage1_base_training",
        "novel-weight-training": "stage2_novel_weight_training",
        "novel_weight_training": "stage2_novel_weight_training",
        "few-shot-finetune": "stage3_few_shot_finetune",
        "few_shot_finetune": "stage3_few_shot_finetune",
    }
    if stage_name not in stage_aliases:
        raise ValueError(f"Unsupported stage name: {stage_name}")

    stage_key = stage_aliases[stage_name]
    stage = dict(protocol["stages"][stage_key])
    seed_suffix = _seed_suffix(protocol, seed)

    if "train_dataset_template" in stage:
        stage["train_dataset"] = stage["train_dataset_template"].format(shot=shot, seed_suffix=seed_suffix)
    if "test_dataset" not in stage:
        raise ValueError(f"Stage {stage_key} has no test dataset")
    stage["stage_key"] = stage_key
    stage["requested_stage_name"] = stage_name
    stage["shot"] = shot
    stage["seed"] = seed
    stage["seed_suffix"] = seed_suffix
    return stage


def build_cloud_plan(
    *,
    project_root: Path,
    benchmark_config: Path,
    model_config: Path,
    stage_name: str,
    shot: int,
    seed: int,
    dataset_root: Path,
    output_root: Path,
    checkpoint_root: Path,
    data_config: Path,
    weights: Path | None,
    device: str,
    epochs: int,
    batch: int,
    imgsz: int,
    workers: int,
    plots: bool = True,
) -> dict:
    protocol = load_benchmark_protocol(benchmark_config)
    stage = resolve_stage_name(protocol, stage_name, shot, seed)

    project_root = Path(project_root).resolve()
    benchmark_config = Path(benchmark_config).resolve()
    model_config = Path(model_config).resolve()
    dataset_root = Path(dataset_root).resolve()
    output_root = Path(output_root).resolve()
    checkpoint_root = Path(checkpoint_root).resolve()
    data_config = Path(data_config).resolve()

    run_name = f"{stage_name}_{shot}shot_seed{seed}"
    stage_dir = output_root / stage["stage_key"] / run_name
    checkpoint_dir = checkpoint_root / stage["stage_key"] / run_name

    plan = {
        "project_root": str(project_root),
        "benchmark_config": str(benchmark_config),
        "model_config": str(model_config),
        "data_config": str(data_config),
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "checkpoint_root": str(checkpoint_root),
        "run_dir": str(stage_dir),
        "checkpoint_dir": str(checkpoint_dir),
        "run_name": run_name,
        "device": device,
        "epochs": epochs,
        "batch": batch,
        "imgsz": imgsz,
        "workers": workers,
        "weights": str(weights.resolve()) if weights else None,
        "stage": stage,
        "benchmark_dataset": protocol["project_defaults"]["benchmark_dataset"],
        "ultralytics_train_kwargs": {
            "data": str(data_config),
            "device": device,
            "epochs": epochs,
            "batch": batch,
            "imgsz": imgsz,
            "workers": workers,
            "plots": plots,
            "project": str(output_root / stage["stage_key"]),
            "name": run_name,
        },
    }
    return plan


def execute_smoke(plan: dict) -> int:
    ensure_vendor_import_paths(plan["project_root"])
    from ultralytics import YOLO

    model = YOLO(plan["model_config"])
    if plan["weights"]:
        model = model.load(plan["weights"])

    print("SMOKE_OK")
    print(json.dumps({
        "model_config": plan["model_config"],
        "stage": plan["stage"]["stage_key"],
        "train_dataset": plan["stage"]["train_dataset"],
        "test_dataset": plan["stage"]["test_dataset"],
    }, ensure_ascii=False, indent=2))
    return 0


def execute_train(plan: dict) -> int:
    ensure_vendor_import_paths(plan["project_root"])
    from ultralytics import YOLO

    model = YOLO(plan["model_config"])
    if plan["weights"]:
        model = model.load(plan["weights"])
    model.train(**plan["ultralytics_train_kwargs"])
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Project-owned cloud entry for Spike FSOD.")
    parser.add_argument("--action", choices=["plan", "smoke", "train"], default="plan")
    parser.add_argument("--project-root", required=True)
    parser.add_argument("--benchmark-config", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--data-config", required=True)
    parser.add_argument("--stage", required=True, choices=["base-training", "novel-weight-training", "few-shot-finetune"])
    parser.add_argument("--shot", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--checkpoint-root", required=True)
    parser.add_argument("--weights")
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--plots", choices=["true", "false"], default="true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    plan = build_cloud_plan(
        project_root=Path(args.project_root),
        benchmark_config=Path(args.benchmark_config),
        model_config=Path(args.model_config),
        stage_name=args.stage,
        shot=args.shot,
        seed=args.seed,
        dataset_root=Path(args.dataset_root),
        output_root=Path(args.output_root),
        checkpoint_root=Path(args.checkpoint_root),
        data_config=Path(args.data_config),
        weights=Path(args.weights) if args.weights else None,
        device=args.device,
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        plots=(args.plots == "true"),
    )

    if args.action == "plan":
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    if args.action == "smoke":
        return execute_smoke(plan)
    return execute_train(plan)


if __name__ == "__main__":
    sys.exit(main())
