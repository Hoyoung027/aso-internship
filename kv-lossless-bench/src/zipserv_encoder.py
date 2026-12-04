"""PyTorch binding for the ZipServ-compatible CUDA BF16 encoder.

allocate() is outside timing; encode_out() enqueues work on the current stream.
to_cpu() synchronizes for inspection and is never part of kernel timing.
"""
# 사용 흐름: allocate(입력) → 출력 버퍼 묶음 생성(측정 밖) → encode_out(입력, start, 버퍼)를
# 반복 호출(현재 stream에 enqueue만 함) → 검증할 때만 to_cpu()로 결과를 CPU로 가져온다.
from pathlib import Path
import functools
import numpy as np
import torch


@functools.lru_cache(maxsize=1)
def extension():
    # csrc/의 CUDA·C++ 소스를 처음 호출할 때 JIT 빌드해서 불러온다. 이후에는 캐시된 모듈을 쓴다.
    # 첫 호출은 빌드에 수 분이 걸릴 수 있으므로 성능 측정 전에 미리 호출해 둔다.
    from torch.utils.cpp_extension import load
    root = Path(__file__).resolve().parents[1]
    module = load(name="kv_zipserv_encoder", sources=[str(root / "csrc/bindings.cpp"),
                str(root / "csrc/encoder.cu"), str(root / "csrc/decoder.cu")], extra_cflags=["-O3"],
                extra_cuda_cflags=["-O3", "-lineinfo"], verbose=True)
    if torch.cuda.is_available():
        module.decoder_resources()  # Register/query the kernel before graph capture or timing.
    return module


class EncoderBuffers:
    """한 입력 shape을 압축하는 데 필요한 출력·workspace 버퍼 11개를 미리 할당해 두는 묶음.

    크기는 csrc/bindings.cpp의 encode_out 주석(버퍼 번호별 의미와 크기)과 같아야 한다.
    """
    def __init__(self, shape, device):
        m, k = shape
        if m <= 0 or k <= 0 or m % 64 or k % 64:
            raise ValueError("Dimensions must be positive multiples of 64")
        n = m * k
        # ZipServ 포맷의 오프셋은 int32라서 원소 수에 상한이 있다.
        if n > (2**31 - 1) // 2:
            raise ValueError("Matrix exceeds the int32 offset/address limit")
        self.shape = (m, k)
        self.start = None  # encode_out이 마지막으로 사용한 지수 구간 시작값 (None이면 아직 압축 안 함)
        with torch.cuda.device(device):
            g = n // 4096  # 64x64 글로벌 타일 개수
            # (크기, dtype) 목록: bitmap 3개, sign_mantissa, compressed_full, tile_counts, local_offsets,
            # median_offsets, padded_counts, global_offsets, CUB workspace 순서.
            specs = [(g*64, torch.uint64)] * 3 + [(n+g*16, torch.uint8),
                     (n+g*8, torch.uint16)] + [(g*64*2, torch.int32)] * 2
            specs += [(g*4*2, torch.int32), ((g+1)*2, torch.int32),
                      ((g+1)*2, torch.int32), (extension().workspace_size(g), torch.uint8)]
            self.buffers = [torch.empty(size, dtype=dtype, device=device) for size, dtype in specs]

    @property
    def allocated_bytes(self):
        """Output capacity plus workspace, excluding input and allocator overhead."""
        return sum(t.numel() * t.element_size() for t in self.buffers)

    def to_cpu(self):
        """검증용: 결과를 CPU numpy 배열로 가져온다. GPU와 동기화하므로 시간 측정에는 쓰지 않는다."""
        if self.start is None:
            raise ValueError("Buffers have not been encoded")
        # Caller must wait for the producing stream before inspecting/reusing
        # buffers across streams. Tensor.cpu() waits for the current stream.
        arrays = [t.cpu().numpy() for t in self.buffers[:10]]  # workspace(10번)는 가져오지 않는다
        g = self.shape[0] * self.shape[1] // 4096
        global_offsets = arrays[9].reshape(g+1, 2)
        high, full = map(int, global_offsets[-1])  # 마지막 쌍 = 실제 payload 전체 크기
        padded = arrays[8].reshape(g+1, 2)
        # payload 배열은 최악 크기로 할당돼 있으므로 실제 사용한 길이(high, full)만큼만 잘라서 돌려준다.
        # max_*_count는 디코더가 shared memory 크기를 정할 때 쓰는 글로벌 타일당 최댓값(패딩 포함)이다.
        return dict(bitmap1=arrays[0], bitmap2=arrays[1], bitmap3=arrays[2],
                    sign_mantissa=arrays[3][:high].copy(), compressed_full=arrays[4][:full].copy(),
                    tile_counts=arrays[5].reshape(g*64, 2),
                    median_offsets=arrays[7].reshape(g*4, 2), global_offsets=global_offsets,
                    shape=self.shape, start=self.start, start_exp=(self.start-1) & 255,
                    max_high_freq_count=int(padded[:g, 0].max()),
                    max_full_count=int(padded[:g, 1].max()))


def _bit_tensor(input):
    # BF16 텐서를 값 변환 없이 같은 메모리의 uint16 비트 패턴으로 다시 본다. 2D 연속 GPU 텐서만 허용한다.
    if not input.is_cuda or input.ndim != 2 or not input.is_contiguous():
        raise ValueError("Expected a contiguous 2D CUDA tensor")
    if input.dtype == torch.bfloat16:
        return input.view(torch.uint16)
    if input.dtype != torch.uint16:
        raise TypeError("Expected BF16 values or uint16 BF16 bit patterns")
    return input


def allocate(input):
    """입력 shape에 맞는 출력 버퍼 묶음을 만든다. 할당 비용이 있으므로 측정 구간 밖에서 호출한다."""
    bits = _bit_tensor(input)
    return EncoderBuffers(tuple(bits.shape), bits.device)


def encode_out(input, start, output):
    """No allocation or synchronization; output is reusable for this shape.

    start is the FIRST selected exponent, not upstream's start_exp=start-1.
    Buffers may only be reused after earlier consumers have finished.
    """
    bits = _bit_tensor(input)
    # 연속 7개 지수 [start, start+6]이 255를 넘지 않도록 start는 0~249만 허용한다.
    if not isinstance(start, (int, np.integer)) or not 0 <= start <= 249:
        raise ValueError("Exponent interval start must be in [0,249]")
    if tuple(bits.shape) != output.shape:
        raise ValueError("Input shape does not match output capacity")
    # C++ binding이 현재 CUDA stream에 커널 3개 + CUB scan을 enqueue한다(동기화 없음).
    extension().encode_out(bits, int(start), output.buffers)
    output.start = int(start)
    return output


def encode(input, start):
    """Convenience call including allocation; use encode_out for timing."""
    return encode_out(input, start, allocate(input))
