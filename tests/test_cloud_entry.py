import unittest
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spike_fsod.cloud_entry import (
    build_cloud_plan,
    ensure_vendor_import_paths,
    load_benchmark_protocol,
    resolve_stage_name,
)

BENCHMARK_CONFIG = PROJECT_ROOT / "configs" / "benchmark" / "coco_fsod_protocol.yaml"
MODEL_CONFIG = (
    PROJECT_ROOT
    / "third_party"
    / "SpikeYOLO"
    / "ultralytics"
    / "cfg"
    / "models"
    / "v8"
    / "snn_yolov8_fewshot.yaml"
)


class CloudEntryTests(unittest.TestCase):
    def test_ensure_vendor_import_paths_includes_spikeyolo_repo(self):
        added = ensure_vendor_import_paths(PROJECT_ROOT)
        expected = str(PROJECT_ROOT / "third_party" / "SpikeYOLO")
        self.assertIn(expected, added)
        self.assertIn(expected, sys.path)

    def test_load_benchmark_protocol_reads_project_owned_yaml(self):
        protocol = load_benchmark_protocol(BENCHMARK_CONFIG)
        self.assertEqual(protocol["benchmark"]["name"], "coco_fsod")
        self.assertEqual(protocol["shots"]["default"], 30)
        self.assertEqual(protocol["classes"]["novel_class_count"], 20)

    def test_resolve_stage_name_maps_base_training(self):
        protocol = load_benchmark_protocol(BENCHMARK_CONFIG)
        stage = resolve_stage_name(protocol, "base-training", shot=30, seed=0)
        self.assertEqual(stage["stage_key"], "stage1_base_training")
        self.assertEqual(stage["train_dataset"], "coco_trainval_base")
        self.assertEqual(stage["test_dataset"], "coco_test_base")

    def test_build_cloud_plan_for_fewshot_finetune(self):
        plan = build_cloud_plan(
            project_root=PROJECT_ROOT,
            benchmark_config=BENCHMARK_CONFIG,
            model_config=MODEL_CONFIG,
            stage_name="few-shot-finetune",
            shot=30,
            seed=0,
            dataset_root=PROJECT_ROOT / "datasets",
            output_root=PROJECT_ROOT / "outputs" / "spike_fsod",
            checkpoint_root=PROJECT_ROOT / "checkpoints",
            data_config=PROJECT_ROOT / "configs" / "spike_fsod" / "coco_spike_fsod_data.template.yaml",
            weights=None,
            device="0",
            epochs=100,
            batch=16,
            imgsz=640,
            workers=8,
            plots=False,
        )
        self.assertEqual(plan["stage"]["stage_key"], "stage3_few_shot_finetune")
        self.assertEqual(plan["stage"]["train_dataset"], "coco_trainval_all_30shot")
        self.assertEqual(plan["stage"]["test_dataset"], "coco_test_all")
        self.assertEqual(plan["model_config"], str(MODEL_CONFIG))
        self.assertTrue(plan["run_name"].startswith("few-shot-finetune_30shot"))
        self.assertFalse(plan["ultralytics_train_kwargs"]["plots"])


if __name__ == "__main__":
    unittest.main()
