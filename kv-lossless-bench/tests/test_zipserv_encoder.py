import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zipserv_reference import encode_reference, decode_reference

ARRAYS = ("bitmap1", "bitmap2", "bitmap3", "sign_mantissa", "compressed_full",
          "tile_counts", "median_offsets", "global_offsets")


def cases():
    rng = np.random.default_rng(817)
    yield np.full((64, 64), 120 << 7, np.uint16), 117
    yield np.full((64, 64), 255 << 7, np.uint16), 117
    # Exhaust all 65,536 bit patterns, including signed zeros, subnormals,
    # infinities and all NaN payloads, across multiple global rows/columns.
    all_bits = np.arange(65536, dtype=np.uint16).reshape(256, 256)
    for start in (0, 117, 249):
        yield all_bits, start
    for shape in ((64, 128), (128, 64), (128, 192)):
        bits = rng.integers(0, 65536, shape, dtype=np.uint16)
        mask = rng.random(shape) < 0.8
        bits[mask] = (bits[mask] & 0x807f) | (rng.integers(117, 124, mask.sum(), dtype=np.uint16) << 7)
        yield bits, 117


class ReferenceTests(unittest.TestCase):
    def test_round_trip(self):
        for bits, start in cases():
            with self.subTest(shape=bits.shape, start=start):
                record = encode_reference(bits, start)
                np.testing.assert_array_equal(decode_reference(record), bits)

    def test_known_bitmap_and_padding(self):
        bits = np.full((64, 64), 120 << 7, dtype=np.uint16)
        bits[0, 0] = 0x8000  # low-frequency signed zero at bitmap bit 0
        record = encode_reference(bits, 120)
        self.assertEqual(int(record["bitmap1"][0]), 2**64 - 2)
        self.assertEqual(int(record["bitmap2"].sum()), 0)
        self.assertEqual(int(record["bitmap3"].sum()), 0)
        np.testing.assert_array_equal(record["global_offsets"][-1], [4096, 8])
        np.testing.assert_array_equal(record["median_offsets"][1], [1023, 1])
        self.assertEqual(record["compressed_full"][0], 0x8000)
        self.assertTrue(np.all(record["compressed_full"][1:] == 0))
        self.assertEqual(record["sign_mantissa"][-1], 0)

    def test_payload_visit_order(self):
        bits = np.arange(4096, dtype=np.uint16).reshape(64, 64)
        record = encode_reference(bits, 120)  # all full values
        expected = np.concatenate([bits[0:8, 0:8].ravel(), bits[8:16, 0:8].ravel(),
                                   bits[0:8, 8:16].ravel(), bits[8:16, 8:16].ravel()])
        np.testing.assert_array_equal(record["compressed_full"][:256], expected)

    def test_invalid_inputs(self):
        for bits, start in ((np.zeros((63, 64), np.uint16), 117),
                            (np.zeros((0, 64), np.uint16), 117),
                            (np.zeros((64, 64), np.float32), 117),
                            (np.zeros((64, 64), np.uint16), 250)):
            with self.assertRaises((ValueError, TypeError)):
                encode_reference(bits, start)


class CudaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device required; CUDA tests were not run")

    def test_arrays_and_nondefault_stream(self):
        import torch
        from zipserv_encoder import allocate, encode_out
        stream = torch.cuda.Stream()
        for bits, start in cases():
            expected = encode_reference(bits, start)
            with torch.cuda.stream(stream):
                source = torch.from_numpy(bits.copy()).cuda()
                output = allocate(source)
                encode_out(source, start, output)
                stream.synchronize()
                actual = output.to_cpu()
            for key in ARRAYS:
                np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
            np.testing.assert_array_equal(decode_reference(actual), bits)

    def test_reuse_and_graph(self):
        import torch
        from zipserv_encoder import allocate, encode_out
        stream = torch.cuda.Stream()
        bits = np.full((64, 128), 120 << 7, np.uint16)
        with torch.cuda.stream(stream):
            source = torch.from_numpy(bits.copy()).cuda()
            output = allocate(source)
            for start in (117, 200, 0, 117):
                encode_out(source, start, output)
                stream.synchronize()
                actual = output.to_cpu()
                for key in ARRAYS:
                    np.testing.assert_array_equal(actual[key], encode_reference(bits, start)[key])
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                encode_out(source, 117, output)
            graph.replay()
            stream.synchronize()
            np.testing.assert_array_equal(decode_reference(output.to_cpu()), bits)


if __name__ == "__main__":
    unittest.main()
