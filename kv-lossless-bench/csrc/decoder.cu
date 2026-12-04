// Standalone ZipServ-style BF16 reconstruction: no MMA/GEMM/attention fusion.
// Layout and traversal follow BF16TripleBitmap_Decompress_Kernel and
// DecompressMedianTileToSharedMemory in ZipServ_ASPLOS26/csrc/L_Kernel.cuh.
// This is an independent implementation with ordinary vector loads instead of
// cp.async and fixed shared-memory capacity (no host-side payload maxima needed).
#include "decoder.h"

namespace {
struct __align__(16) SharedTile {
    uint16_t output[64 * 72];  // ZipServ's +8-column shared-memory padding.
    uint64_t bitmap[3][64];
    uint8_t signs[4096];
    uint16_t full[4096];
};
static_assert(sizeof(SharedTile) == 23040, "Expected fixed shared-memory footprint");

__device__ uint16_t restore(int code, int pos, int high_before,
                           int high_start, int full_start, int start,
                           const uint8_t* signs, const uint16_t* full) {
    if (!code) return full[full_start + pos - high_before];
    uint8_t sm = signs[high_start + high_before];
    // Using the first selected exponent avoids uint8(s-1) underflow for s=0.
    return uint16_t(((sm & 128) << 8) | ((start + code - 1) << 7) | (sm & 127));
}

__global__ void decompress(const uint64_t* b1, const uint64_t* b2, const uint64_t* b3,
                           const uint8_t* signs, const uint16_t* full,
                           const PayloadCounts* median, const PayloadCounts* global,
                           uint16_t* output, int k, int start) {
    __shared__ SharedTile tile;
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    int g = blockIdx.x;
    PayloadCounts base = global[g], end = global[g + 1];
    int high_count = end.high - base.high, full_count = end.full - base.full;

    for (int i = tid; i < 64; i += 128) {
        tile.bitmap[0][i] = b1[g * 64 + i];
        tile.bitmap[1][i] = b2[g * 64 + i];
        tile.bitmap[2][i] = b3[g * 64 + i];
    }
    // Upstream global offsets/counts include 16-byte alignment padding, so
    // these 128-bit loads are aligned and never read beyond a valid payload.
    for (int i = tid; i < high_count / 16; i += 128)
        reinterpret_cast<uint4*>(tile.signs)[i] =
            reinterpret_cast<const uint4*>(signs + base.high)[i];
    for (int i = tid; i < full_count / 8; i += 128)
        reinterpret_cast<uint4*>(tile.full)[i] =
            reinterpret_cast<const uint4*>(full + base.full)[i];
    __syncthreads();

    // Each warp owns one 16x64 median tile. Every lane restores two adjacent
    // elements in each 8x8 tile, matching the ZipServ lane mapping.
    PayloadCounts at = median[g * 4 + warp];
    int pos0 = lane * 2, pos1 = pos0 + 1;
    #pragma unroll
    for (int local = 0; local < 16; ++local) {
        int small = warp * 16 + local;
        uint64_t a = tile.bitmap[0][small];
        uint64_t b = tile.bitmap[1][small];
        uint64_t c = tile.bitmap[2][small];
        uint64_t selected = a | b | c;
        int code0 = ((a >> pos0) & 1) | (((b >> pos0) & 1) << 1) | (((c >> pos0) & 1) << 2);
        int code1 = ((a >> pos1) & 1) | (((b >> pos1) & 1) << 1) | (((c >> pos1) & 1) << 2);
        int high_before = __popcll(selected & ((uint64_t(1) << pos0) - 1));
        uint16_t v0 = restore(code0, pos0, high_before, at.high, at.full, start, tile.signs, tile.full);
        uint16_t v1 = restore(code1, pos1, high_before + (code0 != 0), at.high, at.full,
                              start, tile.signs, tile.full);
        // CPU encoder order: column_group, column_half, row_half.
        int row = warp * 16 + (local % 2) * 8 + pos0 / 8;
        int col = (local / 4) * 16 + ((local % 4) / 2) * 8 + pos0 % 8;
        *reinterpret_cast<uint32_t*>(&tile.output[row * 72 + col]) = uint32_t(v0) | (uint32_t(v1) << 16);
        int high = __popcll(selected);
        at.high += high;
        at.full += 64 - high;
    }
    __syncthreads();

    int global_row = (g / (k / 64)) * 64, global_col = (g % (k / 64)) * 64;
    #pragma unroll
    for (int cycle = 0; cycle < 4; ++cycle) {
        int chunk = cycle * 128 + tid;
        int row = chunk / 8, col = (chunk % 8) * 8;
        // Eight BF16 elements per vector: identical bits including all NaNs.
        *reinterpret_cast<uint4*>(output + (global_row + row) * k + global_col + col) =
            *reinterpret_cast<const uint4*>(tile.output + row * 72 + col);
    }
}
}  // namespace

cudaError_t decoder_attributes(cudaFuncAttributes* attributes) {
    return cudaFuncGetAttributes(attributes, decompress);
}

cudaError_t decode_zipserv(const uint64_t* b1, const uint64_t* b2, const uint64_t* b3,
    const uint8_t* signs, const uint16_t* full, const PayloadCounts* median,
    const PayloadCounts* global, uint16_t* output, int m, int k, int start, cudaStream_t stream) {
    decompress<<<(m / 64) * (k / 64), 128, 0, stream>>>(b1, b2, b3, signs, full,
                                                          median, global, output, k, start);
    return cudaGetLastError();
}
