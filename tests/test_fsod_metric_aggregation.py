import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spike_fsod.cloud_entry import load_benchmark_protocol
from src.spike_fsod.metric_aggregation import aggregate_protocol_metrics

BENCHMARK_CONFIG = PROJECT_ROOT / "configs" / "benchmark" / "coco_fsod_protocol.yaml"


class FsodMetricAggregationTests(unittest.TestCase):
    def test_aggregate_protocol_metrics_splits_base_and_novel(self):
        protocol = load_benchmark_protocol(BENCHMARK_CONFIG)
        per_class_ap = np.arange(80, dtype=float)
        per_class_ap50 = np.arange(100, 180, dtype=float)

        summary = aggregate_protocol_metrics(protocol, per_class_ap, per_class_ap50)

        all_ids = sorted(protocol["classes"]["base_ids"] + protocol["classes"]["novel_ids"])
        novel_positions = [all_ids.index(class_id) for class_id in protocol["classes"]["novel_ids"]]
        base_positions = [all_ids.index(class_id) for class_id in protocol["classes"]["base_ids"]]

        self.assertAlmostEqual(summary["AP"], per_class_ap.mean())
        self.assertAlmostEqual(summary["AP50"], per_class_ap50.mean())
        self.assertAlmostEqual(summary["nAP"], per_class_ap[novel_positions].mean())
        self.assertAlmostEqual(summary["nAP50"], per_class_ap50[novel_positions].mean())
        self.assertAlmostEqual(summary["bAP"], per_class_ap[base_positions].mean())
        self.assertAlmostEqual(summary["bAP50"], per_class_ap50[base_positions].mean())


if __name__ == "__main__":
    unittest.main()
