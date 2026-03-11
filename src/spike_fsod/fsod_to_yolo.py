from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.spike_fsod.cloud_entry import load_benchmark_protocol


def build_stage_class_spec(protocol: dict, stage_name: str) -> dict:
    if stage_name == "base-training":
        ordered_ids = protocol["classes"]["base_ids"]
        names = protocol["classes"]["base_names"]
    elif stage_name == "novel-weight-training":
        ordered_ids = protocol["classes"]["novel_ids"]
        names = protocol["classes"]["novel_names"]
    elif stage_name == "few-shot-finetune":
        pairs = list(zip(protocol["classes"]["base_ids"], protocol["classes"]["base_names"]))
        pairs += list(zip(protocol["classes"]["novel_ids"], protocol["classes"]["novel_names"]))
        pairs = sorted(pairs, key=lambda item: item[0])
        ordered_ids = [item[0] for item in pairs]
        names = [item[1] for item in pairs]
    else:
        raise ValueError(f"Unsupported stage name: {stage_name}")

    return {
        "ordered_ids": ordered_ids,
        "names": names,
        "num_classes": len(names),
        "id_to_index": {cid: idx for idx, cid in enumerate(ordered_ids)},
    }


def xywh_to_yolo(image_width: float, image_height: float, bbox: list[float]) -> tuple[float, float, float, float]:
    x, y, w, h = bbox
    x_center = (x + w / 2.0) / image_width
    y_center = (y + h / 2.0) / image_height
    w_norm = w / image_width
    h_norm = h / image_height
    return x_center, y_center, w_norm, h_norm


def _image_stem(file_name: str) -> str:
    return Path(file_name).with_suffix("").name


def convert_coco_jsons_to_yolo_labels(
    *,
    json_paths: list[Path],
    labels_dir: Path,
    ordered_category_ids: list[int],
) -> dict:
    labels_dir.mkdir(parents=True, exist_ok=True)
    id_to_index = {cid: idx for idx, cid in enumerate(ordered_category_ids)}
    image_records: dict[int, dict] = {}
    label_map: dict[int, list[str]] = {}
    annotation_count = 0

    for json_path in json_paths:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        for image in data.get("images", []):
            image_records.setdefault(image["id"], image)
        for ann in data.get("annotations", []):
            if ann.get("iscrowd", 0) == 1:
                continue
            category_id = ann["category_id"]
            if category_id not in id_to_index:
                continue
            image = image_records.get(ann["image_id"])
            if image is None:
                continue
            xc, yc, w, h = xywh_to_yolo(image["width"], image["height"], ann["bbox"])
            line = f"{id_to_index[category_id]} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}"
            label_map.setdefault(ann["image_id"], []).append(line)
            annotation_count += 1

    for image_id, image in image_records.items():
        stem = _image_stem(image["file_name"])
        txt_path = labels_dir / f"{stem}.txt"
        lines = label_map.get(image_id, [])
        txt_path.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")

    return {
        "image_count": len(image_records),
        "annotation_count": annotation_count,
        "label_dir": str(labels_dir),
    }


def ensure_symlink(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        return
    target.symlink_to(source)


def write_yolo_data_yaml(
    yaml_path: Path,
    *,
    dataset_root: str,
    train_rel: str,
    val_rel: str,
    class_names: list[str],
) -> None:
    yaml_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"path: {dataset_root}",
        f"train: {train_rel}",
        f"val: {val_rel}",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for name in class_names:
        lines.append(f"  - {name}")
    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def stage_train_json_paths(protocol: dict, datasets_root: Path, stage_name: str, shot: int, seed: int) -> list[Path]:
    if stage_name == "base-training":
        return [datasets_root / "cocosplit" / "datasplit" / "trainvalno5k.json"]

    class_spec = build_stage_class_spec(protocol, stage_name)
    split_root = datasets_root / "cocosplit"
    if seed != 0:
        split_root = split_root / f"seed{seed}"
    return [
        split_root / f"full_box_{shot}shot_{class_name}_trainval.json"
        for class_name in class_spec["names"]
    ]


def stage_val_json_paths(datasets_root: Path) -> list[Path]:
    return [datasets_root / "cocosplit" / "datasplit" / "5k.json"]


def collect_image_records(json_paths: list[Path]) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for json_path in json_paths:
        data = json.loads(Path(json_path).read_text(encoding="utf-8"))
        for image in data.get("images", []):
            records.setdefault(image["file_name"], image)
    return records


def link_image_records(image_records: dict[str, dict], image_sources: list[Path], target_dir: Path) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    linked = 0
    for file_name in image_records.keys():
        source = None
        for image_root in image_sources:
            candidate = image_root / file_name
            if candidate.exists():
                source = candidate
                break
        if source is None:
            raise FileNotFoundError(f"Image not found for benchmark sample: {file_name}")
        ensure_symlink(source, target_dir / file_name)
        linked += 1
    return linked


def prepare_stage_yolo_dataset(
    *,
    protocol: dict | None = None,
    benchmark_config: Path | None = None,
    datasets_root: Path,
    output_root: Path,
    stage_name: str,
    shot: int,
    seed: int,
) -> dict:
    if protocol is None:
        if benchmark_config is None:
            raise ValueError("Either protocol or benchmark_config must be provided.")
        protocol = load_benchmark_protocol(benchmark_config)
    class_spec = build_stage_class_spec(protocol, stage_name)

    dataset_name = f"{stage_name.replace('-', '_')}_{shot}shot_seed{seed}"
    dataset_dir = output_root / dataset_name
    images_root = dataset_dir / "images"
    labels_root = dataset_dir / "labels"
    train_image_dir = images_root / "train"
    val_image_dir = images_root / "val"
    train_label_dir = labels_root / "train"
    val_label_dir = labels_root / "val"

    train_jsons = stage_train_json_paths(protocol, datasets_root, stage_name, shot, seed)
    val_jsons = stage_val_json_paths(datasets_root)
    train_records = collect_image_records(train_jsons)
    val_records = collect_image_records(val_jsons)

    link_image_records(
        train_records,
        [datasets_root / "coco" / "trainval2014", datasets_root / "coco" / "train2014", datasets_root / "coco" / "val2014"],
        train_image_dir,
    )
    link_image_records(
        val_records,
        [datasets_root / "coco" / "val2014", datasets_root / "coco" / "trainval2014", datasets_root / "coco" / "train2014"],
        val_image_dir,
    )

    train_summary = convert_coco_jsons_to_yolo_labels(
        json_paths=train_jsons,
        labels_dir=train_label_dir,
        ordered_category_ids=class_spec["ordered_ids"],
    )
    val_summary = convert_coco_jsons_to_yolo_labels(
        json_paths=val_jsons,
        labels_dir=val_label_dir,
        ordered_category_ids=class_spec["ordered_ids"],
    )

    data_yaml = dataset_dir / "data.yaml"
    write_yolo_data_yaml(
        data_yaml,
        dataset_root=str(dataset_dir),
        train_rel="images/train",
        val_rel="images/val",
        class_names=class_spec["names"],
    )

    return {
        "dataset_dir": str(dataset_dir),
        "data_yaml": str(data_yaml),
        "class_spec": class_spec,
        "train_summary": train_summary,
        "val_summary": val_summary,
        "train_image_count": len(train_records),
        "val_image_count": len(val_records),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare YOLO-format datasets from COCO/FsDet benchmark JSON files.")
    parser.add_argument("--benchmark-config", required=True)
    parser.add_argument("--datasets-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--stage", required=True, choices=["base-training", "novel-weight-training", "few-shot-finetune"])
    parser.add_argument("--shot", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    result = prepare_stage_yolo_dataset(
        benchmark_config=Path(args.benchmark_config),
        datasets_root=Path(args.datasets_root),
        output_root=Path(args.output_root),
        stage_name=args.stage,
        shot=args.shot,
        seed=args.seed,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
