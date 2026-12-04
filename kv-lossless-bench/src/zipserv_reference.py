"""CPU bit reference for ZipServ's 8x8 / 16x64 / 64x64 BF16 layout.

Mirrors kernel_benchmark/utils.h::CompressBF16MatrixTripleBitmap_Host.
No float conversion, independent tile headers, or raw fallback.
"""
import numpy as np


def validate(bits, start):
    if bits.dtype != np.uint16 or bits.ndim != 2:
        raise TypeError("Expected a 2D uint16 matrix of BF16 bits")
    if not bits.size or any(n % 64 for n in bits.shape):
        raise ValueError("Both matrix dimensions must be positive multiples of 64")
    if not isinstance(start, (int, np.integer)) or not 0 <= start <= 249:
        raise ValueError("Selected exponent interval start must be in [0,249]")


def small_tiles(bits):
    """Yield global, median, small tiles in the upstream payload order."""
    m, k = bits.shape
    for row in range(0, m, 64):
        for col in range(0, k, 64):
            yield [bits[row+median+i:row+median+i+8, col+group+j:col+group+j+8]
                   for median in range(0, 64, 16)
                   for group in range(0, 64, 16)
                   for j in (0, 8) for i in (0, 8)]


def encode_reference(bits, start):
    validate(bits, start)
    bitmaps = [[], [], []]
    signs, full, counts, median, global_offsets = [], [], [], [], [[0, 0]]
    max_high = max_full = 0
    for tiles in small_tiles(bits):
        high_count = full_count = 0
        for index, tile in enumerate(tiles):
            if index % 16 == 0:
                median.append([high_count, full_count])
            high = low = 0
            bitmap = [0, 0, 0]
            for pos, value in enumerate(tile.ravel()):
                value = int(value)
                exponent = (value >> 7) & 255
                code = exponent - start + 1 if start <= exponent <= start + 6 else 0
                for plane in range(3):
                    bitmap[plane] |= ((code >> plane) & 1) << pos
                if code:
                    signs.append(((value >> 8) & 128) | (value & 127))
                    high += 1
                else:
                    full.append(value)
                    low += 1
            counts.append([high, low])
            high_count += high
            full_count += low
            for plane in range(3):
                bitmaps[plane].append(bitmap[plane])
        high_pad = (-high_count) % 16
        full_pad = (-full_count) % 8
        signs.extend([0] * high_pad)
        full.extend([0] * full_pad)
        max_high = max(max_high, high_count + high_pad)
        max_full = max(max_full, full_count + full_pad)
        global_offsets.append([len(signs), len(full)])
    result = dict(sign_mantissa=np.array(signs, dtype=np.uint8),
                  compressed_full=np.array(full, dtype=np.uint16),
                  tile_counts=np.array(counts, dtype=np.int32),
                  median_offsets=np.array(median, dtype=np.int32),
                  global_offsets=np.array(global_offsets, dtype=np.int32),
                  start=start, start_exp=(start - 1) & 255, shape=bits.shape,
                  max_high_freq_count=max_high, max_full_count=max_full)
    result.update({f"bitmap{i+1}": np.array(b, dtype=np.uint64) for i, b in enumerate(bitmaps)})
    return result


def decode_reference(record):
    """Bit-only CPU decoder, including exponent-zero interval wraparound."""
    output = np.empty(record["shape"], dtype=np.uint16)
    for g, tiles in enumerate(small_tiles(output)):
        for index, tile in enumerate(tiles):
            median = g * 4 + index // 16
            high, full = map(int, record["global_offsets"][g] + record["median_offsets"][median])
            first = (index // 16) * 16
            previous = record["tile_counts"][g * 64 + first:g * 64 + index].sum(axis=0)
            high += int(previous[0])
            full += int(previous[1])
            b = [int(record[f"bitmap{i}"][g * 64 + index]) for i in (1, 2, 3)]
            for pos in range(64):
                code = sum(((b[i] >> pos) & 1) << i for i in range(3))
                if code:
                    sm = int(record["sign_mantissa"][high])
                    exponent = (int(record["start_exp"]) + code) & 255
                    value = ((sm & 128) << 8) | (exponent << 7) | (sm & 127)
                    high += 1
                else:
                    value = record["compressed_full"][full]
                    full += 1
                tile[pos // 8, pos % 8] = value
    return output
