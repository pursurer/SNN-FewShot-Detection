from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from src.spike_fsod.cloud_entry import ensure_vendor_import_paths, load_benchmark_protocol
from src.spike_fsod.fsod_to_yolo import build_stage_class_spec

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def aggregate_protocol_metrics(
    protocol: dict,
    per_class_ap: np.ndarray,
    per_class_ap50: np.ndarray,
    *,
    stage_name: str = "few-shot-finetune",
) -> dict[str, float]:
    class_spec = build_stage_class_spec(protocol, stage_name)
    per_class_ap = np.asarray(per_class_ap, dtype=float)
    per_class_ap50 = np.asarray(per_class_ap50, dtype=float)
    if per_class_ap.shape[0] != class_spec["num_classes"] or per_class_ap50.shape[0] != class_spec["num_classes"]:
        raise ValueError("Per-class metric arrays must match the class count for the requested stage.")

    id_to_index = class_spec["id_to_index"]
    base_positions = [id_to_index[class_id] for class_id in protocol["classes"]["base_ids"]]
    novel_positions = [id_to_index[class_id] for class_id in protocol["classes"]["novel_ids"]]

    return {
        "AP": float(per_class_ap.mean()),
        "AP50": float(per_class_ap50.mean()),
        "bAP": float(per_class_ap[base_positions].mean()),
        "bAP50": float(per_class_ap50[base_positions].mean()),
        "nAP": float(per_class_ap[novel_positions].mean()),
        "nAP50": float(per_class_ap50[novel_positions].mean()),
    }


def densify_metric_array(values, class_indices, class_count: int) -> np.ndarray:
    dense = np.zeros(class_count, dtype=float)
    for value, class_index in zip(values, class_indices):
        dense[int(class_index)] = float(value)
    return dense


def extract_box_metric_arrays(metrics) -> tuple[np.ndarray, np.ndarray]:
    box = metrics.box
    per_class_ap = np.asarray(box.maps, dtype=float)
    per_class_ap50 = densify_metric_array(box.ap50, box.ap_class_index, box.nc)
    return per_class_ap, per_class_ap50


def validate_and_aggregate(
    *,
    benchmark_config: Path,
    model_config: Path,
    weights: Path,
    data_yaml: Path,
    stage_name: str = "few-shot-finetune",
    device: str = "0",
    batch: int = 4,
    imgsz: int = 640,
    workers: int = 4,
    split: str = "val",
) -> dict:
    protocol = load_benchmark_protocol(benchmark_config)
    ensure_vendor_import_paths(PROJECT_ROOT)
    from ultralytics import YOLO

    model = YOLO(str(model_config))
    model = model.load(str(weights))
    metrics = model.val(
        data=str(data_yaml),
        device=device,
        batch=batch,
        imgsz=imgsz,
        workers=workers,
        split=split,
        plots=False,
        save_json=False,
    )
    per_class_ap, per_class_ap50 = extract_box_metric_arrays(metrics)
    summary = aggregate_protocol_metrics(protocol, per_class_ap, per_class_ap50, stage_name=stage_name)
    return {
        "stage_name": stage_name,
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "summary": summary,
        "overall_results": {key: float(value) for key, value in metrics.results_dict.items()},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run validation and aggregate AP/bAP/nAP metrics by benchmark protocol.")
    parser.add_argument("--benchmark-config", required=True)
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data-yaml", required=True)
    parser.add_argument("--stage", default="few-shot-finetune")
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--split", default="val")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = validate_and_aggregate(
        benchmark_config=Path(args.benchmark_config),
        model_config=Path(args.model_config),
        weights=Path(args.weights),
        data_yaml=Path(args.data_yaml),
        stage_name=args.stage,
        device=args.device,
        batch=args.batch,
        imgsz=args.imgsz,
        workers=args.workers,
        split=args.split,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
