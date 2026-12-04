"""Verify one saved KV head against ZipServ's CPU bit reference on a GPU."""
import argparse
from pathlib import Path
import numpy as np
import torch
from zipserv_encoder import encode
from zipserv_reference import encode_reference, decode_reference


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Experiment A layer_XX_K/V.npy")
    p.add_argument("--head", type=int, default=0)
    p.add_argument("--start", type=int, required=True, help="First selected exponent (calibration.json value)")
    args = p.parse_args()
    bits = np.load(args.input, mmap_mode="r")
    if bits.dtype != np.uint16 or bits.ndim != 3 or not 0 <= args.head < bits.shape[0]:
        raise ValueError("Expected [kv_head, token, head_dim] uint16 data and a valid head")
    # Deliberately reject tails instead of silently benchmarking a subset.
    bits = np.array(bits[args.head], copy=True)
    expected = encode_reference(bits, args.start)
    result = encode(torch.from_numpy(bits).cuda(), args.start)
    actual = result.to_cpu()
    for key in ("bitmap1", "bitmap2", "bitmap3", "sign_mantissa", "compressed_full",
                "tile_counts", "median_offsets", "global_offsets"):
        np.testing.assert_array_equal(actual[key], expected[key], err_msg=key)
    np.testing.assert_array_equal(decode_reference(actual), bits)
    stored = sum(actual[key].nbytes for key in ("bitmap1", "bitmap2", "bitmap3",
                 "sign_mantissa", "compressed_full", "median_offsets", "global_offsets"))
    print(f"PASS: exact CPU/GPU encoded arrays and BF16 bit round trip; shape={bits.shape}")
    print(f"Original={bits.nbytes} B, ZipServ arrays={stored} B, output/workspace capacity={result.allocated_bytes} B")
    if args.start == 0:
        print("Exponent-zero interval passed CPU decode; the unchanged ZipServ GPU decoder needs wraparound handling.")


if __name__ == "__main__":
    main()
