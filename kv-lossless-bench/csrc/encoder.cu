// ZipServ 호환 BF16 encoder. 모든 연산이 정수 비트 연산이라 BF16 비트가 그대로 보존된다.
//
// 용어 (ZipServ 포맷과 동일):
//   글로벌 타일 64x64 → 중간 타일 16x64 (4개) → 8x8 타일 (글로벌 타일당 64개, 중간 타일당 16개)
//   8x8 타일마다 비트맵 3개(uint64)가 있고, 원소 i의 3bit 코드는 각 비트맵의 i번째 비트이다.
//   코드 0 = 선택 구간 밖(원본 BF16을 full에 저장), 1~7 = 지수 start+코드-1 (부호·가수만 signs에 저장).
//
// 3단계 구조:
//   classify : 원소별 코드 판정 → 비트맵 3개와 8x8 타일별 개수 생성
//   offsets  : 글로벌 타일 안의 누적 오프셋 계산 + CUB scan으로 글로벌 오프셋 계산
//   pack     : 비트맵의 popcount로 각 원소의 payload 위치를 구해 signs/full에 기록
#include "encoder.h"
#include <cub/device/device_scan.cuh>

namespace {
// 글로벌 타일 g의 8x8 타일 번호 small, 그 안의 원소 번호 pos(0~63, row-major)가
// 입력 행렬(row-major, 열 개수 k)에서 몇 번째 원소인지 계산한다.
// ZipServ의 저장 순서를 그대로 따라야 비트맵·payload 순서가 CPU encoder와 일치한다.
//   small = (중간 타일 번호)*16 + (16열 묶음)*4 + (묶음 내 열 반쪽)*2 + (묶음 내 행 반쪽)
// 즉 중간 타일 안에서 2x2 8x8 타일 묶음 단위로, 묶음 안에서는 "위 → 아래 → 오른쪽 위 → 오른쪽 아래" 순서이다.
// 글로벌 타일은 행 우선(g = 타일행 * (k/64) + 타일열)이다.
__device__ int input_index(int g, int small, int pos, int k) {
    int row = (g / (k / 64)) * 64 + (small / 16) * 16
              + (small % 2) * 8 + pos / 8;
    int col = (g % (k / 64)) * 64 + ((small % 16) / 4) * 16
              + ((small % 4) / 2) * 8 + pos % 8;
    return row * k + col;
}

// BF16 비트 패턴 value의 지수(8bit)가 [start, start+6]에 속하면 코드 1~7을, 아니면 0을 반환한다.
__device__ int code_for(uint16_t value, int start) {
    int e = (value >> 7) & 255;
    return e >= start && e <= start + 6 ? e - start + 1 : 0;
}

// 1단계: 비트맵 생성. 글로벌 타일 하나당 블록 하나(128 threads = 4 warps)가 담당한다.
// warp 하나가 8x8 타일 16개를 차례로 처리한다.
// 한 8x8 타일(64원소)은 lane이 원소 lane, lane+32를 읽어 처리한다.
// __ballot_sync로 32개 lane의 비트를 모아 64bit 비트맵의 하위/상위 32bit를 만든다.
__global__ void classify(const uint16_t* input, int k, int start,
                         uint64_t* b1, uint64_t* b2, uint64_t* b3,
                         PayloadCounts* counts) {
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    int g = blockIdx.x;
    for (int small = warp; small < 64; small += 4) {
        int c0 = code_for(input[input_index(g, small, lane, k)], start);
        int c1 = code_for(input[input_index(g, small, lane + 32, k)], start);
        uint64_t words[3];
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            // p번째 bit plane: 코드의 p번째 비트가 1인 원소의 위치를 모은다.
            unsigned lo = __ballot_sync(0xffffffff, c0 & (1 << p));
            unsigned hi = __ballot_sync(0xffffffff, c1 & (1 << p));
            words[p] = uint64_t(lo) | (uint64_t(hi) << 32);
        }
        if (lane == 0) {
            int t = g * 64 + small;  // 전체에서 8x8 타일의 저장 순서 번호
            b1[t] = words[0]; b2[t] = words[1]; b3[t] = words[2];
            // 세 비트맵의 OR = 고빈도 원소 위치. 그 개수가 signs payload 개수이다.
            int high = __popcll(words[0] | words[1] | words[2]);
            counts[t] = {high, 64 - high};
        }
    }
}

// 2단계: 글로벌 타일 내부의 누적 오프셋. 글로벌 타일 하나를 스레드 하나가 처리한다(64번 순차 반복).
//   local  : 글로벌 타일 안에서 8x8 타일마다의 시작 오프셋 (exclusive 누적합)
//   median : 중간 타일(16개 8x8 타일)마다의 시작 오프셋, 글로벌 타일당 4개 = [0, c1, c2, c3]
//   padded : 글로벌 타일의 총 payload 크기. high는 16개, full은 8개 단위로 올림한다(ZipServ 패딩 규칙).
// 글로벌 타일 사이의 누적합(global offsets)은 이 커널 뒤에서 CUB scan이 계산한다.
__global__ void offsets(const PayloadCounts* counts, PayloadCounts* local,
                        PayloadCounts* median, PayloadCounts* padded, int globals) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= globals) return;
    PayloadCounts sum;
    for (int s = 0; s < 64; ++s) {
        local[g * 64 + s] = sum;
        if (s % 16 == 0) median[g * 4 + s / 16] = sum;
        sum = sum + counts[g * 64 + s];
    }
    padded[g] = {(sum.high + 15) / 16 * 16, (sum.full + 7) / 8 * 8};
    // scan의 마지막 원소(sentinel)를 0으로 두면 exclusive scan의 마지막 결과가 전체 사용량이 된다.
    if (g == 0) padded[globals] = {};
}

// 3단계: payload 기록. 1단계와 같은 스레드 구성(글로벌 타일당 블록 1개, 128 threads)이다.
// 원소의 payload 위치 = 글로벌 오프셋 + 8x8 타일 오프셋 + 같은 8x8 타일에서 앞선 같은 종류의 원소 수.
// "앞선 고빈도 원소 수"는 비트맵 popcount로, "앞선 원본 원소 수"는 pos에서 그 값을 빼서 구한다.
__global__ void pack(const uint16_t* input, int k, int start,
                     const uint64_t* b1, const uint64_t* b2, const uint64_t* b3,
                     const PayloadCounts* counts, const PayloadCounts* local,
                     const PayloadCounts* global,
                     uint8_t* signs, uint16_t* full) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, g = blockIdx.x;
    PayloadCounts base = global[g];
    for (int small = warp; small < 64; small += 4) {
        int t = g * 64 + small;
        uint64_t selected = b1[t] | b2[t] | b3[t];
        PayloadCounts at = base + local[t];
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int pos = lane + half * 32;
            // pos보다 앞(하위 비트)에 있는 고빈도 원소의 개수
            int high_before = __popcll(selected & ((uint64_t(1) << pos) - 1));
            uint16_t value = input[input_index(g, small, pos, k)];
            if (code_for(value, start))
                // 부호(bit 15)를 bit 7로 내리고 가수 7bit와 합쳐 1바이트로 저장한다.
                signs[at.high + high_before] = ((value >> 8) & 128) | (value & 127);
            else
                full[at.full + pos - high_before] = value;
        }
    }
    // 패딩 영역을 0으로 채운다. 출력 버퍼는 초기화되지 않으므로, CPU encoder와
    // 바이트 단위로 같은 결과를 만들려면 필요하다. 패딩은 최대 15바이트/7원소라 lane 하나가 하나씩 쓴다.
    if (warp == 0) {
        PayloadCounts end = base + local[g * 64 + 63] + counts[g * 64 + 63];
        if (end.high + lane < global[g + 1].high) signs[end.high + lane] = 0;
        if (end.full + lane < global[g + 1].full) full[end.full + lane] = 0;
    }
}
}  // namespace

// CUB scan(원소 globals+1개)이 필요로 하는 임시 공간 크기를 반환한다.
// 포인터를 nullptr로 주면 CUB는 연산 없이 크기만 계산한다.
cudaError_t encoder_workspace_size(int globals, size_t* bytes) {
    return cub::DeviceScan::ExclusiveSum(nullptr, *bytes,
        static_cast<PayloadCounts*>(nullptr), static_cast<PayloadCounts*>(nullptr), globals + 1);
}

// 세 커널과 CUB scan을 주어진 stream에 순서대로 enqueue한다. 동기화하지 않으며,
// 각 단계 직후 launch 오류만 확인한다. 실행 중 오류는 호출자가 이후 동기화 시점에 확인한다.
cudaError_t encode_zipserv(
    const uint16_t* input, int m, int k, int start,
    uint64_t* b1, uint64_t* b2, uint64_t* b3,
    uint8_t* signs, uint16_t* full,
    PayloadCounts* counts, PayloadCounts* local,
    PayloadCounts* median, PayloadCounts* padded,
    PayloadCounts* global, void* workspace, size_t bytes, cudaStream_t stream) {
    int globals = (m / 64) * (k / 64);  // 글로벌 타일 개수
    
    // classify : 원소별 코드 판정 → 비트맵 3개와 8x8 타일별 개수 생성
    classify<<<globals, 128, 0, stream>>>(input, k, start, b1, b2, b3, counts);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    
    // offsets : 글로벌 타일 안의 누적 오프셋 계산 + CUB scan으로 글로벌 오프셋 계산
    offsets<<<(globals + 127) / 128, 128, 0, stream>>>(counts, local, median, padded, globals);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;
    // padded(타일별 크기) → global(타일별 시작 오프셋, 마지막은 전체 사용량)
    err = cub::DeviceScan::ExclusiveSum(workspace, bytes, padded, global, globals + 1, stream);
    if (err != cudaSuccess) return err;
    
    // pack : 비트맵의 popcount로 각 원소의 payload 위치를 구해 signs/full에 기록 
    pack<<<globals, 128, 0, stream>>>(input, k, start, b1, b2, b3, counts, local, global, signs, full);
    return cudaGetLastError();
}
