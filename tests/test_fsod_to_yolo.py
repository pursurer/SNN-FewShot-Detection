import json
import tempfile
import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spike_fsod.cloud_entry import load_benchmark_protocol
from src.spike_fsod.fsod_to_yolo import (
    build_stage_class_spec,
    convert_coco_jsons_to_yolo_labels,
    prepare_stage_yolo_dataset,
    write_yolo_data_yaml,
)
BENCHMARK_CONFIG = PROJECT_ROOT / "configs" / "benchmark" / "coco_fsod_protocol.yaml"


class FsodToYoloTests(unittest.TestCase):
    def test_build_stage_class_spec_base_training_uses_base_classes(self):
        protocol = load_benchmark_protocol(BENCHMARK_CONFIG)
        spec = build_stage_class_spec(protocol, "base-training")
        self.assertEqual(spec["num_classes"], 60)
        self.assertEqual(spec["ordered_ids"][0], 8)
        self.assertEqual(spec["names"][0], "truck")

    def test_convert_coco_jsons_to_yolo_labels_filters_and_normalizes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            json_path = tmp / "sample.json"
            labels_dir = tmp / "labels"
            data = {
                "images": [
                    {"id": 1, "file_name": "a.jpg", "width": 100, "height": 200},
                    {"id": 2, "file_name": "b.jpg", "width": 50, "height": 50},
                ],
                "categories": [
                    {"id": 8, "name": "truck"},
                    {"id": 1, "name": "person"},
                ],
                "annotations": [
                    {"image_id": 1, "category_id": 8, "bbox": [10, 20, 30, 40], "iscrowd": 0},
                    {"image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10], "iscrowd": 0},
                    {"image_id": 2, "category_id": 1, "bbox": [5, 5, 10, 10], "iscrowd": 0},
                ],
            }
            json_path.write_text(json.dumps(data), encoding="utf-8")

            summary = convert_coco_jsons_to_yolo_labels(
                json_paths=[json_path],
                labels_dir=labels_dir,
                ordered_category_ids=[8],
            )
            self.assertEqual(summary["image_count"], 2)
            self.assertEqual(summary["annotation_count"], 1)

            a_txt = (labels_dir / "a.txt").read_text(encoding="utf-8").strip()
            b_txt = (labels_dir / "b.txt").read_text(encoding="utf-8").strip()
            self.assertTrue(a_txt.startswith("0 "))
            self.assertEqual(b_txt, "")

    def test_write_yolo_data_yaml_writes_expected_structure(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            yaml_path = tmp / "data.yaml"
            write_yolo_data_yaml(
                yaml_path=yaml_path,
                dataset_root="/dataset/root",
                train_rel="images/train",
                val_rel="images/val",
                class_names=["truck", "traffic light"],
            )
            text = yaml_path.read_text(encoding="utf-8")
            self.assertIn("path: /dataset/root", text)
            self.assertIn("train: images/train", text)
            self.assertIn("val: images/val", text)
            self.assertIn("nc: 2", text)
            self.assertIn("  - truck", text)

    def test_prepare_stage_yolo_dataset_links_only_referenced_images(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            datasets_root = tmp / "datasets"
            (datasets_root / "coco" / "train2014").mkdir(parents=True)
            (datasets_root / "coco" / "val2014").mkdir(parents=True)
            (datasets_root / "cocosplit" / "datasplit").mkdir(parents=True)
            (datasets_root / "cocosplit").mkdir(exist_ok=True)

            train_img = datasets_root / "coco" / "train2014" / "a.jpg"
            val_img = datasets_root / "coco" / "val2014" / "b.jpg"
            extra_img = datasets_root / "coco" / "train2014" / "unused.jpg"
            train_img.write_text("x", encoding="utf-8")
            val_img.write_text("y", encoding="utf-8")
            extra_img.write_text("z", encoding="utf-8")

            train_json = datasets_root / "cocosplit" / "datasplit" / "trainvalno5k.json"
            val_json = datasets_root / "cocosplit" / "datasplit" / "5k.json"
            payload_train = {
                "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
                "categories": [{"id": 8, "name": "truck"}],
                "annotations": [{"image_id": 1, "category_id": 8, "bbox": [10, 10, 20, 20], "iscrowd": 0}],
            }
            payload_val = {
                "images": [{"id": 2, "file_name": "b.jpg", "width": 100, "height": 100}],
                "categories": [{"id": 8, "name": "truck"}],
                "annotations": [{"image_id": 2, "category_id": 8, "bbox": [5, 5, 10, 10], "iscrowd": 0}],
            }
            train_json.write_text(json.dumps(payload_train), encoding="utf-8")
            val_json.write_text(json.dumps(payload_val), encoding="utf-8")

            protocol = load_benchmark_protocol(BENCHMARK_CONFIG)
            result = prepare_stage_yolo_dataset(
                protocol=protocol,
                datasets_root=datasets_root,
                output_root=tmp / "out",
                stage_name="base-training",
                shot=30,
                seed=0,
            )
            train_link = Path(result["dataset_dir"]) / "images" / "train" / "a.jpg"
            val_link = Path(result["dataset_dir"]) / "images" / "val" / "b.jpg"
            unused_link = Path(result["dataset_dir"]) / "images" / "train" / "unused.jpg"
            self.assertTrue(train_link.is_symlink())
            self.assertTrue(val_link.is_symlink())
            self.assertFalse(unused_link.exists())


if __name__ == "__main__":
    unittest.main()
