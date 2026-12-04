// CUDA encoder와 standalone decoder를 PyTorch에서 호출하는 C++ extension.
// 할당·동기화는 하지 않고, 입력 검증 후 현재 CUDA stream에 작업을 enqueue만 한다.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <ATen/MemoryOverlap.h>
#include <climits>
#include "encoder.h"
#include "decoder.h"

// 글로벌 타일 개수에 필요한 CUB 임시 공간 크기(바이트). Python의 버퍼 할당에서 쓴다.
size_t workspace_size(int64_t globals) {
    TORCH_CHECK(globals > 0 && globals < INT_MAX, "Invalid global tile count");
    size_t bytes = 0;
    C10_CUDA_CHECK(encoder_workspace_size(static_cast<int>(globals), &bytes));
    return bytes;
}

// input(uint16 BF16 비트, 2D, 연속)을 start 구간으로 압축해서 미리 할당된 out 텐서 11개에 쓴다.
// out의 순서와 크기 (g = 글로벌 타일 수, n = 원소 수):
//   0~2 : bitmap1/2/3   uint64  [g*64]
//   3   : sign_mantissa uint8   [n + g*16]   (패딩 포함 최악 크기)
//   4   : compressed_full uint16 [n + g*8]   (패딩 포함 최악 크기)
//   5   : tile_counts   int32   [g*64*2]
//   6   : local_offsets int32   [g*64*2]
//   7   : median_offsets int32  [g*4*2]
//   8   : padded_counts int32   [(g+1)*2]
//   9   : global_offsets int32  [(g+1)*2]
//   10  : CUB workspace uint8
void encode_out(torch::Tensor input, int64_t start, std::vector<torch::Tensor> out) {
    TORCH_CHECK(input.is_cuda() && input.is_contiguous() && input.dim() == 2,
                "Input must be a contiguous 2D CUDA tensor");
    TORCH_CHECK(input.scalar_type() == at::kUInt16, "Input must contain uint16 BF16 bits");
    // start+6이 255를 넘으면 구간이 지수 범위를 벗어나므로 249까지만 허용한다.
    TORCH_CHECK(start >= 0 && start <= 249, "Exponent interval start must be in [0,249]");
    int64_t m = input.size(0), k = input.size(1), n = input.numel();
    TORCH_CHECK(m > 0 && k > 0 && m % 64 == 0 && k % 64 == 0,
                "Dimensions must be positive multiples of 64");
    // ZipServ의 오프셋과 주소 계산은 부호 있는 int32를 쓰므로 원소 수에 상한이 있다.
    TORCH_CHECK(n <= INT_MAX / 2, "Matrix exceeds the int32 offset/address limit");
    c10::cuda::CUDAGuard guard(input.device());
    int64_t g = n / 4096;
    TORCH_CHECK(out.size() == 11, "Expected eleven output/workspace tensors");
    int64_t sizes[] = {g*64, g*64, g*64, n+g*16, n+g*8,
                      g*64*2, g*64*2, g*4*2, (g+1)*2, (g+1)*2,
                      static_cast<int64_t>(workspace_size(g))};
    at::ScalarType types[] = {at::kUInt64, at::kUInt64, at::kUInt64,
        at::kByte, at::kUInt16, at::kInt, at::kInt, at::kInt, at::kInt, at::kInt, at::kByte};
    // 출력 버퍼가 같은 device의 1D 연속 텐서이고 기대한 dtype·크기인지, 입력이나 다른 출력과
    // 메모리가 겹치지 않는지 확인한다. (겹치면 커널이 서로의 결과를 덮어쓴다.)
    for (size_t i = 0; i < out.size(); ++i) {
        TORCH_CHECK(out[i].device() == input.device() && out[i].is_contiguous()
                    && out[i].dim() == 1 && out[i].scalar_type() == types[i]
                    && out[i].numel() == sizes[i], "Invalid output buffer ", i);
        at::assert_no_overlap(input, out[i]);
        for (size_t j = 0; j < i; ++j) at::assert_no_overlap(out[j], out[i]);
    }
    // int32 텐서를 (high, full) 쌍 배열로 해석한다.
    auto pair_ptr = [&out](int i) { return reinterpret_cast<PayloadCounts*>(out[i].data_ptr<int>()); };
    C10_CUDA_CHECK(encode_zipserv(input.data_ptr<uint16_t>(), m, k, start,
        out[0].data_ptr<uint64_t>(), out[1].data_ptr<uint64_t>(), out[2].data_ptr<uint64_t>(),
        out[3].data_ptr<uint8_t>(), out[4].data_ptr<uint16_t>(),
        pair_ptr(5), pair_ptr(6), pair_ptr(7), pair_ptr(8), pair_ptr(9),
        out[10].data_ptr<uint8_t>(), out[10].numel(),
        c10::cuda::getCurrentCUDAStream(input.get_device()).stream()));
}

// in = bitmap1/2/3, signs, full, median_offsets, global_offsets.
// Shapes/dtypes are checked without a host synchronization. Payload contents
// must be a valid ZipServ record (from our encoder or the CPU import validator).
void decode_out(std::vector<torch::Tensor> in, int64_t start, torch::Tensor output) {
    TORCH_CHECK(output.is_cuda() && output.is_contiguous() && output.dim() == 2
                && output.scalar_type() == at::kUInt16, "Output must be contiguous 2D CUDA uint16");
    int64_t m = output.size(0), k = output.size(1), n = output.numel();
    TORCH_CHECK(m > 0 && k > 0 && m % 64 == 0 && k % 64 == 0 && n <= INT_MAX / 2,
                "Invalid decoder shape or int32 address limit");
    TORCH_CHECK(start >= 0 && start <= 249, "Exponent interval start must be in [0,249]");
    TORCH_CHECK(in.size() == 7, "Expected seven compressed arrays");
    c10::cuda::CUDAGuard guard(output.device());
    TORCH_CHECK(reinterpret_cast<uintptr_t>(output.data_ptr()) % 16 == 0,
                "Decoder output must be 16-byte aligned");
    int64_t g = n / 4096;
    int64_t sizes[] = {g*64, g*64, g*64, 0, 0, g*4*2, (g+1)*2};
    at::ScalarType types[] = {at::kUInt64, at::kUInt64, at::kUInt64, at::kByte,
                              at::kUInt16, at::kInt, at::kInt};
    for (size_t i = 0; i < in.size(); ++i) {
        TORCH_CHECK(in[i].device() == output.device() && in[i].is_contiguous() && in[i].dim() == 1
                    && in[i].scalar_type() == types[i], "Invalid compressed array ", i);
        if (i != 3 && i != 4) TORCH_CHECK(in[i].numel() == sizes[i], "Invalid compressed array size ", i);
        TORCH_CHECK(in[i].numel() == 0 || reinterpret_cast<uintptr_t>(in[i].data_ptr()) % 16 == 0,
                    "Compressed arrays must be 16-byte aligned");
        at::assert_no_overlap(in[i], output);
    }
    TORCH_CHECK(in[3].numel() <= n+g*16 && in[4].numel() <= n+g*8, "Payload capacity exceeds format limit");
    C10_CUDA_CHECK(decode_zipserv(in[0].data_ptr<uint64_t>(), in[1].data_ptr<uint64_t>(),
        in[2].data_ptr<uint64_t>(), in[3].data_ptr<uint8_t>(), in[4].data_ptr<uint16_t>(),
        reinterpret_cast<const PayloadCounts*>(in[5].data_ptr<int>()),
        reinterpret_cast<const PayloadCounts*>(in[6].data_ptr<int>()), output.data_ptr<uint16_t>(),
        m, k, start, c10::cuda::getCurrentCUDAStream(output.get_device()).stream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("workspace_size", &workspace_size);
    m.def("encode_out", &encode_out);
    m.def("decode_out", &decode_out);
    m.def("decoder_resources", []() {
        cudaFuncAttributes attributes;
        C10_CUDA_CHECK(decoder_attributes(&attributes));
        pybind11::dict resources;
        resources["shared_bytes"] = attributes.sharedSizeBytes;
        resources["registers_per_thread"] = attributes.numRegs;
        resources["max_threads_per_block"] = attributes.maxThreadsPerBlock;
        return resources;
    });
}
