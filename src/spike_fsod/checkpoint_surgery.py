from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import torch

from src.spike_fsod.cloud_entry import ensure_vendor_import_paths, load_benchmark_protocol
from src.spike_fsod.fsod_to_yolo import build_stage_class_spec

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLASSIFIER_LAYER_MARKER = ".cv3."
CLASSIFIER_OUTPUT_MARKER = ".2.conv."


def build_class_index_map(
    protocol: dict,
    *,
    source_stage_name: str,
    target_stage_name: str,
) -> dict[int, int]:
    source_spec = build_stage_class_spec(protocol, source_stage_name)
    target_spec = build_stage_class_spec(protocol, target_stage_name)
    target_id_to_index = target_spec["id_to_index"]
    return {source_idx: target_id_to_index[class_id] for source_idx, class_id in enumerate(source_spec["ordered_ids"])}


def remap_class_output_tensor(
    source_tensor: torch.Tensor,
    target_tensor: torch.Tensor,
    class_index_map: dict[int, int],
) -> torch.Tensor:
    if source_tensor.ndim != target_tensor.ndim:
        raise ValueError("Source and target tensors must have the same rank for class remapping.")
    if source_tensor.shape[1:] != target_tensor.shape[1:]:
        raise ValueError("Source and target tensors must match on all non-class dimensions.")

    remapped = target_tensor.clone()
    for source_index, target_index in class_index_map.items():
        remapped[target_index].copy_(source_tensor[source_index])
    return remapped


def _is_classifier_output_key(key: str, source_tensor: torch.Tensor, target_tensor: torch.Tensor) -> bool:
    return (
        CLASSIFIER_LAYER_MARKER in key
        and CLASSIFIER_OUTPUT_MARKER in key
        and source_tensor.ndim >= 1
        and target_tensor.ndim == source_tensor.ndim
        and source_tensor.shape[1:] == target_tensor.shape[1:]
        and source_tensor.shape[0] != target_tensor.shape[0]
    )


def merge_state_dicts_with_class_surgery(
    source_state: dict[str, torch.Tensor],
    target_state: dict[str, torch.Tensor],
    class_index_map: dict[int, int],
) -> dict[str, torch.Tensor]:
    merged = {key: value.clone() for key, value in target_state.items()}
    for key, source_tensor in source_state.items():
        if key not in merged:
            continue

        target_tensor = merged[key]
        if source_tensor.shape == target_tensor.shape:
            merged[key] = source_tensor.clone()
            continue

        if _is_classifier_output_key(key, source_tensor, target_tensor):
            merged[key] = remap_class_output_tensor(source_tensor, target_tensor, class_index_map)

    return merged


def create_stage3_surgery_checkpoint(
    *,
    benchmark_config: Path,
    model_config: Path,
    stage1_weights: Path,
    output_path: Path,
    source_stage_name: str = "base-training",
    target_stage_name: str = "few-shot-finetune",
) -> dict:
    protocol = load_benchmark_protocol(benchmark_config)
    class_index_map = build_class_index_map(
        protocol,
        source_stage_name=source_stage_name,
        target_stage_name=target_stage_name,
    )

    ensure_vendor_import_paths(PROJECT_ROOT)
    from ultralytics import YOLO

    source_ckpt = torch.load(stage1_weights, map_location="cpu")
    source_model = (source_ckpt.get("ema") or source_ckpt["model"]).float()
    target_model = YOLO(str(model_config)).model.float()

    merged_state = merge_state_dicts_with_class_surgery(
        source_model.state_dict(),
        target_model.state_dict(),
        class_index_map,
    )
    target_model.load_state_dict(merged_state, strict=False)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt = {
        "model": target_model.half(),
        "train_args": dict(source_ckpt.get("train_args", {})),
        "epoch": source_ckpt.get("epoch", -1),
        "best_fitness": source_ckpt.get("best_fitness"),
        "date": datetime.now().isoformat(),
        "surgery_meta": {
            "source_stage_name": source_stage_name,
            "target_stage_name": target_stage_name,
            "source_weights": str(stage1_weights),
            "class_index_map": class_index_map,
            "source_class_count": len(class_index_map),
            "target_class_count": len(build_stage_class_spec(protocol, target_stage_name)["ordered_ids"]),
        },
    }
    torch.save(ckpt, output_path)

    classifier_keys = sorted(
        key for key in merged_state if CLASSIFIER_LAYER_MARKER in key and CLASSIFIER_OUTPUT_MARKER in key
    )
    return {
        "output_path": str(output_path),
        "source_stage_name": source_stage_name,
        "target_stage_name": target_stage_name,
        "class_index_map_size": len(class_index_map),
        "classifier_keys": classifier_keys,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Create a class-aware stage3 initialization checkpoint from stage1 weights.")
    parser.add_argument("--benchmark-config", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--stage1-weights", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--source-stage", default="base-training")
    parser.add_argument("--target-stage", default="few-shot-finetune")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = create_stage3_surgery_checkpoint(
        benchmark_config=Path(args.benchmark_config),
        model_config=Path(args.model_config),
        stage1_weights=Path(args.stage1_weights),
        output_path=Path(args.output),
        source_stage_name=args.source_stage,
        target_stage_name=args.target_stage,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
