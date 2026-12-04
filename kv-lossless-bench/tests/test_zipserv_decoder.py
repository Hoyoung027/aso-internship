import copy
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zipserv_reference import encode_reference
from zipserv_decoder import validate_record
from test_zipserv_encoder import cases


class DecoderRecordTests(unittest.TestCase):
    def test_persistent_arrays_only(self):
        for bits, start in cases():
            record = encode_reference(bits, start)
            del record["tile_counts"]
            shape, selected, _ = validate_record(record)
            self.assertEqual(shape, bits.shape)
            self.assertEqual(selected, start)
            del record["start"]
            self.assertEqual(validate_record(record)[1], start)

    def test_bad_offsets_and_payload(self):
        record = encode_reference(np.full((64, 128), 120 << 7, np.uint16), 117)
        for key in ("median_offsets", "global_offsets", "compressed_full", "bitmap1"):
            damaged = copy.deepcopy(record)
            if key == "compressed_full":
                damaged[key] = np.zeros(1, np.uint16)
            elif key == "bitmap1":
                damaged[key] = damaged[key][:-1]
            else:
                damaged[key].flat[0] = 1
            with self.assertRaises(ValueError, msg=key):
                validate_record(damaged)


class CudaDecoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA device required")

    def test_cpu_encoder_to_gpu_decoder(self):
        import torch
        from zipserv_decoder import DecoderInput, decode
        stream = torch.cuda.Stream()
        for bits, start in cases():
            # This path is independent of GPU encoder workspace and counts.
            record = encode_reference(bits, start)
            del record["tile_counts"]
            with torch.cuda.stream(stream):
                compressed = DecoderInput.from_cpu(record)
                result = decode(compressed)
                actual = result.view(torch.uint16).cpu().numpy()
            np.testing.assert_array_equal(actual, bits)

    def test_gpu_round_trip_reuse_and_graph(self):
        import torch
        from zipserv_encoder import allocate as allocate_encoder, encode_out
        from zipserv_decoder import allocate, decode_out
        stream = torch.cuda.Stream()
        bits = np.arange(65536, dtype=np.uint16).reshape(256, 256)
        with torch.cuda.stream(stream):
            source = torch.from_numpy(bits.copy()).cuda()
            compressed = allocate_encoder(source)
            encode_out(source, 117, compressed)
            restored = allocate(compressed, torch.uint16)
            for start in (117, 0, 249, 200):
                encode_out(source, start, compressed)
                decode_out(compressed, restored)
                np.testing.assert_array_equal(restored.cpu().numpy(), bits)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                encode_out(source, 117, compressed)
                decode_out(compressed, restored)
            source.copy_(torch.from_numpy(np.flip(bits, axis=1).copy()).cuda())
            graph.replay()
            np.testing.assert_array_equal(restored.cpu().numpy(), np.flip(bits, axis=1))

    def test_output_validation(self):
        import torch
        from zipserv_encoder import encode
        from zipserv_decoder import decode_out
        compressed = encode(torch.zeros((64, 64), dtype=torch.uint16, device="cuda"), 0)
        for output in (torch.empty((128, 64), dtype=torch.uint16, device="cuda"),
                       torch.empty((64, 64), dtype=torch.float32, device="cuda")):
            with self.assertRaises((ValueError, TypeError)):
                decode_out(compressed, output)
        # A contiguous tensor can still have an unaligned storage offset.
        unaligned = torch.empty(4097, dtype=torch.uint16, device="cuda")[1:].reshape(64, 64)
        with self.assertRaises(RuntimeError):
            decode_out(compressed, unaligned)
        alias = compressed.buffers[4][:4096].reshape(64, 64)
        with self.assertRaises(RuntimeError):
            decode_out(compressed, alias)


if __name__ == "__main__":
    unittest.main()
