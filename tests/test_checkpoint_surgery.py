import sys
import unittest
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.spike_fsod.cloud_entry import load_benchmark_protocol
from src.spike_fsod.checkpoint_surgery import (
    build_class_index_map,
    merge_state_dicts_with_class_surgery,
    remap_class_output_tensor,
)

BENCHMARK_CONFIG = PROJECT_ROOT / "configs" / "benchmark" / "coco_fsod_protocol.yaml"


class CheckpointSurgeryTests(unittest.TestCase):
    def test_build_class_index_map_base_to_finetune_uses_protocol_order(self):
        protocol = load_benchmark_protocol(BENCHMARK_CONFIG)

        mapping = build_class_index_map(
            protocol,
            source_stage_name="base-training",
            target_stage_name="few-shot-finetune",
        )

        self.assertEqual(len(mapping), 60)
        self.assertEqual(mapping[0], 7)  # category id 8 becomes index 7 in the 80-class sorted order

    def test_remap_class_output_tensor_copies_only_base_rows(self):
        source = torch.tensor([[10.0, 11.0], [20.0, 21.0]])
        target = torch.tensor([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]])

        remapped = remap_class_output_tensor(source, target, {0: 1, 1: 3})

        expected = torch.tensor([[1.0, 1.0], [10.0, 11.0], [3.0, 3.0], [20.0, 21.0]])
        self.assertTrue(torch.equal(remapped, expected))

    def test_merge_state_dicts_with_class_surgery_remaps_classifier_outputs(self):
        source_state = {
            "model.26.cv2.0.2.conv.bias": torch.tensor([9.0, 8.0]),
            "model.26.cv3.0.2.conv.bias": torch.tensor([100.0, 200.0]),
            "model.26.cv3.0.2.conv.weight": torch.tensor(
                [
                    [[[1.0]], [[2.0]]],
                    [[[3.0]], [[4.0]]],
                ]
            ),
        }
        target_state = {
            "model.26.cv2.0.2.conv.bias": torch.tensor([0.0, 0.0]),
            "model.26.cv3.0.2.conv.bias": torch.tensor([5.0, 6.0, 7.0, 8.0]),
            "model.26.cv3.0.2.conv.weight": torch.tensor(
                [
                    [[[10.0]], [[10.0]]],
                    [[[11.0]], [[11.0]]],
                    [[[12.0]], [[12.0]]],
                    [[[13.0]], [[13.0]]],
                ]
            ),
        }

        merged = merge_state_dicts_with_class_surgery(
            source_state,
            target_state,
            {0: 1, 1: 3},
        )

        self.assertTrue(torch.equal(merged["model.26.cv2.0.2.conv.bias"], torch.tensor([9.0, 8.0])))
        self.assertTrue(
            torch.equal(
                merged["model.26.cv3.0.2.conv.bias"],
                torch.tensor([5.0, 100.0, 7.0, 200.0]),
            )
        )
        self.assertTrue(
            torch.equal(
                merged["model.26.cv3.0.2.conv.weight"][1],
                torch.tensor([[[1.0]], [[2.0]]]),
            )
        )
        self.assertTrue(
            torch.equal(
                merged["model.26.cv3.0.2.conv.weight"][3],
                torch.tensor([[[3.0]], [[4.0]]]),
            )
        )
        self.assertTrue(
            torch.equal(
                merged["model.26.cv3.0.2.conv.weight"][0],
                torch.tensor([[[10.0]], [[10.0]]]),
            )
        )


if __name__ == "__main__":
    unittest.main()
