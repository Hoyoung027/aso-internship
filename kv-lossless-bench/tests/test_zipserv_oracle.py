"""Optional array compatibility check against the ORIGINAL C++ CPU encoder."""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from test_zipserv_encoder import cases, ARRAYS, encode_reference


@unittest.skipUnless(os.environ.get("KV_ZIPSERV_CPU_ORACLE"), "Set KV_ZIPSERV_CPU_ORACLE to the built oracle")
class UpstreamCompatibilityTests(unittest.TestCase):
    def test_upstream_arrays(self):
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "input.bin", Path(tmp) / "output.bin"
            for bits, start in cases():
                bits.tofile(source)
                subprocess.run([os.environ["KV_ZIPSERV_CPU_ORACLE"], str(source), str(target),
                                str(bits.shape[0]), str(bits.shape[1]), str(start)],
                               check=True, stdout=subprocess.DEVNULL)
                expected = encode_reference(bits, start)
                g = bits.size // 4096
                with target.open("rb") as f:
                    high, full, max_high, max_full = np.fromfile(f, dtype=np.int32, count=4)
                    specs = [(np.uint64, g*64)] * 3 + [(np.uint8, high), (np.uint16, full),
                             (np.int32, g*64*2), (np.int32, g*4*2), (np.int32, (g+1)*2)]
                    for key, (dtype, count) in zip(ARRAYS, specs):
                        actual = np.fromfile(f, dtype=dtype, count=int(count))
                        np.testing.assert_array_equal(actual, expected[key].ravel(), err_msg=key)
                    self.assertEqual(f.read(), b"")
                self.assertEqual(max_high, expected["max_high_freq_count"])
                self.assertEqual(max_full, expected["max_full_count"])
