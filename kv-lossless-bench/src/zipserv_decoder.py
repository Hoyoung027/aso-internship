"""Standalone ZipServ-format CUDA BF16 decoder; no GEMM/attention fusion.

GPU path: decode_out(EncoderBuffers, output). No allocation or synchronization.
CPU records can be validated/uploaded via DecoderInput.from_cpu outside timing.
"""
import numpy as np
import torch
from zipserv_encoder import EncoderBuffers, extension

NAMES = ("bitmap1", "bitmap2", "bitmap3", "sign_mantissa", "compressed_full",
         "median_offsets", "global_offsets")


def validate_record(record):
    """Validate CPU offset contents against bitmaps before any GPU access.

    tile_counts and encoder workspace are intentionally not required.
    This checks addressing, not authentication of a record's BF16 values.
    """
    shape = tuple(record["shape"])
    if len(shape) != 2 or any(not isinstance(n, (int, np.integer)) or n <= 0 or n % 64 for n in shape):
        raise ValueError("Dimensions must be positive multiples of 64")
    n = int(shape[0]) * int(shape[1])
    if n > (2**31 - 1) // 2:
        raise ValueError("Matrix exceeds the int32 address limit")
    start = record["start"] if "start" in record else (int(record["start_exp"]) + 1) & 255
    if not isinstance(start, (int, np.integer)) or not 0 <= start <= 249:
        raise ValueError("Selected interval start must be in [0,249]")
    g = n // 4096
    arrays = [np.asarray(record[name]) for name in NAMES]
    dtypes = [np.uint64] * 3 + [np.uint8, np.uint16, np.int32, np.int32]
    sizes = [g*64] * 3 + [None, None, g*4*2, (g+1)*2]
    for name, a, dtype, size in zip(NAMES, arrays, dtypes, sizes):
        if a.dtype != dtype or (size is not None and a.size != size):
            raise ValueError(f"Invalid dtype/size: {name}")
    selected = arrays[0].ravel() | arrays[1].ravel() | arrays[2].ravel()
    high = np.array([int(x).bit_count() for x in selected], dtype=np.int64).reshape(g, 64)
    full = 64 - high
    hi_prefix = np.cumsum(high, axis=1) - high
    full_prefix = np.cumsum(full, axis=1) - full
    expected_median = np.stack([hi_prefix[:, ::16], full_prefix[:, ::16]], axis=-1).reshape(g*4, 2)
    padded = np.stack([(high.sum(axis=1)+15)//16*16, (full.sum(axis=1)+7)//8*8], axis=1)
    expected_global = np.vstack([np.zeros((1, 2), dtype=np.int64), np.cumsum(padded, axis=0)])
    if not np.array_equal(arrays[5].reshape(g*4, 2), expected_median):
        raise ValueError("Median offsets do not match bitmap payload counts")
    if not np.array_equal(arrays[6].reshape(g+1, 2), expected_global):
        raise ValueError("Global offsets do not match padded bitmap payload counts")
    if arrays[3].size != expected_global[-1, 0] or arrays[4].size != expected_global[-1, 1]:
        raise ValueError("Payload lengths do not match global offsets")
    return shape, int(start), arrays


class DecoderInput:
    """Only the seven persistent ZipServ arrays plus shape/exponent metadata."""
    def __init__(self, shape, start, arrays):
        self.shape, self.start, self.arrays = tuple(shape), start, arrays

    @classmethod
    def from_encoder(cls, encoded):
        if encoded.start is None:
            raise ValueError("Encoder buffers have not been encoded")
        # References only: no GPU copies, offset reads, or synchronization.
        # start is a snapshot; recreate this view after changing the interval.
        return cls(encoded.shape, encoded.start, [encoded.buffers[i] for i in (0, 1, 2, 3, 4, 7, 9)])

    @classmethod
    def from_cpu(cls, record, device="cuda"):
        shape, start, arrays = validate_record(record)
        # Padding is validated above, and torch's newly allocated CUDA storage
        # provides the 16-byte alignment required by the vector loads.
        uploaded = [torch.from_numpy(np.array(a, copy=True).ravel()).to(device) for a in arrays]
        if any(not a.is_cuda for a in uploaded):
            raise ValueError("Decoder input must be uploaded to a CUDA device")
        return cls(shape, start, uploaded)

    @property
    def device(self):
        return self.arrays[0].device


def _input(encoded):
    if isinstance(encoded, EncoderBuffers):
        return DecoderInput.from_encoder(encoded)
    if not isinstance(encoded, DecoderInput):
        raise TypeError("Expected EncoderBuffers or DecoderInput")
    return encoded


def allocate(encoded, dtype=torch.bfloat16):
    encoded = _input(encoded)
    if dtype not in (torch.bfloat16, torch.uint16):
        raise TypeError("Output must be BF16 or uint16 bit patterns")
    return torch.empty(encoded.shape, dtype=dtype, device=encoded.device)


def decode_out(encoded, output):
    """Single kernel on current stream; no GPU allocation or synchronization.

    Caller must order producers/consumers across streams and ensure input
    arrays contain a valid ZipServ record. Output must be 16-byte aligned.
    """
    encoded = _input(encoded)
    if not output.is_cuda or output.ndim != 2 or not output.is_contiguous():
        raise ValueError("Expected a contiguous 2D CUDA output tensor")
    if tuple(output.shape) != encoded.shape:
        raise ValueError("Output shape does not match compressed input")
    if output.dtype not in (torch.bfloat16, torch.uint16):
        raise TypeError("Output must be BF16 or uint16 bit patterns")
    bits = output.view(torch.uint16) if output.dtype == torch.bfloat16 else output
    extension().decode_out(encoded.arrays, encoded.start, bits)
    return output


def decode(encoded, dtype=torch.bfloat16):
    """Convenience function including output allocation, outside benchmark timing."""
    return decode_out(encoded, allocate(encoded, dtype))
