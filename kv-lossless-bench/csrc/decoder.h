#pragma once
#include "encoder.h"

// ZipServ 포맷의 저장 배열만 소비한다. counts/local_offsets/CUB workspace는 쓰지 않는다.
// start는 선택 구간의 첫 지수. 모든 shape·payload는 유효한 encoder 출력이어야 한다.
// 출력은 row-major uint16 BF16 비트. 현재 stream에 단일 standalone 커널을 enqueue한다.
cudaError_t decode_zipserv(
    const uint64_t* b1, const uint64_t* b2, const uint64_t* b3,
    const uint8_t* signs, const uint16_t* full,
    const PayloadCounts* median_offsets, const PayloadCounts* global_offsets,
    uint16_t* output, int m, int k, int start, cudaStream_t stream);

// Resource query / kernel registration, outside graph capture and timing.
cudaError_t decoder_attributes(cudaFuncAttributes* attributes);
