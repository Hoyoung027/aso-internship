import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from verify_decoder import inputs


class BenchmarkInputTests(unittest.TestCase):
    def test_evaluation_phase_boundaries_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "COMPLETE").touch()
            sample = root / "eval_test"
            sample.mkdir()
            meta = dict(split="evaluation", prefill_tokens=128, decode_tokens=64)
            (sample / "sample.json").write_text(json.dumps(meta))
            bits = np.full((1, 192, 128), 120 << 7, np.uint16)
            for kind in ("K", "V"):
                np.save(sample / f"layer_00_{kind}.npy", bits)
            calibration = root / "calibration.json"
            calibration.write_text(json.dumps(dict(layer_00_K=117, layer_00_V=119)))
            cases = inputs(root, calibration, "eval_test", [0], [0], [64, 128])
            self.assertEqual(len(cases), 6)
            decode = [c for c in cases if c["phase"] == "decode_completed"]
            self.assertTrue(all(c["token_begin"] == 128 and c["tokens"] == 64 for c in decode))
            self.assertEqual([c["start"] for c in decode], [117, 119])
            with self.assertRaises(ValueError):
                inputs(root, calibration, "eval_test", [0], [0], [256])
            meta["split"] = "calibration"
            (sample / "sample.json").write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                inputs(root, calibration, "eval_test", [0], [0], [64])
