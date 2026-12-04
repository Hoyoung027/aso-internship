#pragma once
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

// (고빈도 개수, 원본 개수) 한 쌍. 부호·가수 payload(high)와 원본 BF16 payload(full)를
// 항상 함께 세고 누적하기 위한 구조체이다. 오프셋은 모두 "원소 단위"이며
// high는 바이트(uint8), full은 uint16 원소 개수와 같다.
// int 2개가 빈틈없이 붙어 있어야 ZipServ의 [N, 2] int 배열과 같은 메모리 배치가 된다.
struct PayloadCounts {
    int high, full;
    __host__ __device__ PayloadCounts(int h = 0, int f = 0) : high(h), full(f) {}
    // 두 쌍을 원소별로 더한다. 누적(scan)과 오프셋 계산에 쓴다.
    __host__ __device__ PayloadCounts operator+(const PayloadCounts& b) const {
        return {high + b.high, full + b.full};
    }
};
static_assert(sizeof(PayloadCounts) == 2 * sizeof(int), "Packed offset pairs required");

// 글로벌 타일(64x64) 개수 globals에 대해 CUB scan이 필요로 하는 임시 공간 크기(바이트)를 구한다.
// 실제 연산은 하지 않으며, 성능 측정 전에 버퍼를 미리 할당할 때 쓴다.
cudaError_t encoder_workspace_size(int globals, size_t* bytes);

// BF16 행렬(m x k, 비트 패턴 uint16, row-major)을 ZipServ 호환 포맷으로 압축한다.
// start는 선택한 연속 7개 지수 구간의 첫 지수(s)이다. 모든 작업을 stream에 enqueue만 하고
// 동기화나 메모리 할당은 하지 않는다. 출력·workspace는 호출자가 미리 할당해서 넘긴다.
//
// 출력:
//   b1, b2, b3      : 8x8 타일별 3bit 코드의 bit plane (타일당 uint64 하나, 총 G*64개)
//   signs           : 고빈도 지수 원소의 부호(1bit)+가수(7bit), 글로벌 타일마다 16개 단위로 패딩
//   full            : 나머지 원소의 원본 BF16 비트, 글로벌 타일마다 8개 단위로 패딩
// 중간 결과(포맷 일부는 아님, workspace 성격):
//   counts          : 8x8 타일별 (고빈도, 원본) 개수. 비트맵의 popcount와 같다
//   local_offsets   : 글로벌 타일 안에서 8x8 타일별 payload 시작 오프셋(타일 내 누적)
// 출력(디코더가 사용):
//   median_offsets  : 16x64 중간 타일 4개의 시작 오프셋 (글로벌 타일 시작 기준 상대값)
//   global_offsets  : 글로벌 타일별 payload 시작 오프셋의 누적합 (G+1개, 마지막은 전체 사용량)
//   padded_counts   : 패딩을 포함한 글로벌 타일별 payload 크기 (global_offsets 계산 입력)
cudaError_t encode_zipserv(
    const uint16_t* input, int m, int k, int start,
    uint64_t* b1, uint64_t* b2, uint64_t* b3,
    uint8_t* signs, uint16_t* full,
    PayloadCounts* counts, PayloadCounts* local_offsets,
    PayloadCounts* median_offsets, PayloadCounts* padded_counts,
    PayloadCounts* global_offsets, void* workspace, size_t workspace_bytes,
    cudaStream_t stream);
