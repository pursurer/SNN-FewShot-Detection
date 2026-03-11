import sys
import unittest
from copy import deepcopy
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPIKEYOLO_ROOT = PROJECT_ROOT / "third_party" / "SpikeYOLO"

for path in (PROJECT_ROOT, SPIKEYOLO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from ultralytics.nn.modules.yolo_spikformer import SpikeFewShotDetect
from ultralytics.engine.trainer import deepcopy_model_for_checkpoint


class SpikeYoloCheckpointSafetyTests(unittest.TestCase):
    def _build_head_with_nonleaf_cache(self):
        head = SpikeFewShotDetect(nc=2, proto_dim=8, ch=(16, 32, 64))
        base = torch.randn(1, requires_grad=True)
        head.enable_aux_cache = True
        head.latest_aux = {"query_tokens": base * 2}
        return head

    def test_deepcopy_model_for_checkpoint_clears_transient_aux_cache(self):
        head = self._build_head_with_nonleaf_cache()

        with self.assertRaises(RuntimeError):
            deepcopy(head)

        cloned = deepcopy_model_for_checkpoint(head, half=False)

        self.assertEqual(cloned.latest_aux, {})
        self.assertFalse(cloned.enable_aux_cache)
        self.assertIn("query_tokens", head.latest_aux)
        self.assertTrue(head.enable_aux_cache)


if __name__ == "__main__":
    unittest.main()
