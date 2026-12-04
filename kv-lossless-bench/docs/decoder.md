# ZipServ 방식의 standalone GPU decoder

[실험 B 가이드](experiment-b.md)

## 구현

`csrc/decoder.cu`는 압축 KV를 row-major BF16 행렬로 복원하는 **단일 CUDA 커널**입니다. ZipServ의 `BF16TripleBitmap_Decompress_Kernel`과 `DecompressMedianTileToSharedMemory` 구조를 참고한 독립 구현입니다. GEMM·MMA·attention·softmax 연산을 포함하지 않습니다.

- 글로벌 64×64 타일당 128 threads(4 warps).
- 비트맵 3개 및 두 payload를 shared memory에 staging. Payload는 16 B 벡터 load를 사용합니다.
- warp 하나가 16×64 중간 타일 하나를 담당합니다. ZipServ와 같은 작은 타일 순서로 복원합니다.
- lane 하나가 8×8 타일의 인접 원소 두 개를 복원합니다. 비트맵 OR의 popcount로 payload 위치를 구하고 타일 단위로 payload cursor를 누적합니다.
- BF16 비트는 정수 연산으로 조립합니다. NaN payload·signed zero를 포함해 float 변환이 없습니다.
- shared output은 64×72로 두고, BF16 8개씩 16 B 벡터 store로 global output을 기록합니다.

기존 fused fragment load나 GEMM 커널을 호출하지 않습니다. 현재 구현은 `cp.async` 대신 일반 벡터 load를 쓰고 **23,040 B의 고정 shared memory**를 예약합니다. 기존 ZipServ와 달리 payload 최대 개수를 CPU에서 읽어 shared memory 크기를 정하지 않으므로, encoder 결과를 host 동기화 없이 바로 전달할 수 있습니다. 이 선택이 기존 ZipServ 커널보다 빠르다는 주장은 하지 않으며 성능 최적화는 후속 측정으로 결정합니다.

입력은 `bitmap1/2/3`, `sign_mantissa`, `compressed_full`, `median_offsets`, `global_offsets`의 **7개 배열**과 shape·지수 시작값입니다. Encoder의 `tile_counts`, `local_offsets`, `padded_counts`, CUB workspace는 decoder가 사용하지 않습니다. 두 차원이 양의 64 배수인 행렬만 지원합니다. Python `start`는 첫 선택 지수 `s`이며, `s+code-1`로 복원하므로 지수 구간 0~6도 정상 지원합니다.

## Python API

Encoder와 decoder는 같은 JIT extension을 공유합니다. 기존 `.venv`의 Torch cu128, CUDA toolkit 12.8, `ninja`를 그대로 사용합니다.

최초 extension 로드 직후 `decoder_resources()`로 커널을 등록하고 shared memory·register 정보를 조회합니다. 이 초기화는 graph capture와 latency 측정 전에 수행하며 반복 `decode_out`에는 포함하지 않습니다. GPU 검증에서는 `CUDA_MODULE_LOADING=EAGER`도 사용합니다.

```python
import sys
sys.path.insert(0, "src")
import torch
from zipserv_encoder import encode
from zipserv_decoder import allocate, decode_out, decode

kv = torch.randn((2048, 128), dtype=torch.bfloat16, device="cuda")
compressed = encode(kv, 123)
restored = allocate(compressed)       # BF16 출력 할당: 측정 밖
decode_out(compressed, restored)     # 현재 stream에 단일 커널 enqueue
assert torch.equal(restored.view(torch.uint16), kv.view(torch.uint16))
# 편의 함수: 출력 할당 포함
restored = decode(compressed)
```

`decode_out`은 GPU 할당이나 동기화를 하지 않습니다. GPU tensor의 BF16 view를 만드는 Python 메타데이터 비용은 있습니다. 출력은 BF16 또는 uint16의 연속 2D CUDA tensor이고 16 B 정렬이 필요합니다. Shape·dtype·device·출력과 입력의 메모리 겹침을 binding에서 검사합니다. GPU 배열 내용은 **유효한 encoder 출력**이어야 하며 매 호출마다 offset 내용을 CPU로 읽지는 않습니다. Stream을 바꿔 사용할 때 producer/consumer event·wait는 caller가 보장합니다.

CPU reference 또는 기존 CPU 인코더의 배열을 별도로 올려 복원할 수도 있습니다.

```python
from zipserv_reference import encode_reference
from zipserv_decoder import DecoderInput, decode

record = encode_reference(cpu_uint16_bits, 123)
del record["tile_counts"]            # decoder에는 필요하지 않음
packed = DecoderInput.from_cpu(record)
restored_bits = decode(packed, dtype=torch.uint16)
```

`from_cpu`는 배열 타입·크기, 비트맵에서 계산한 중간/글로벌 오프셋, 패딩 및 payload 길이를 검증한 뒤 업로드합니다. 이 작업은 latency 측정 밖에서 실행합니다. `DecoderInput.from_encoder`는 GPU 복사 없는 7개 배열 view이며 지수 구간을 snapshot으로 저장합니다. Encoder를 다른 구간으로 재사용했다면 view를 새로 만들거나 `decode_out(EncoderBuffers, output)`으로 최신 구간을 읽습니다.

## 검증

```bash
sbatch slurm/validate_decoder.sbatch
```

RTX 4090 1장, CPU 4개·RAM 16G·최대 15분이며 `cs-gpu-01`은 제외합니다. 실행할 source snapshot과 환경·로그를 `results/<run_id>/`에 보관합니다.

1. 원본 ZipServ CPU 인코더와 CPU reference의 배열 호환성.
2. CPU encoder → GPU decoder: 전체 65,536 BF16 패턴, 전체 선택 구간·전체 원본·혼합, 지수 시작값 0·117·249, 여러 글로벌 행/열, 비기본 stream.
3. GPU encoder → GPU decoder: 구간 변경·버퍼 재사용, CUDA Graph encode+decode replay, 잘못된 출력 shape/dtype/alignment/alias 거부.
4. Compute Sanitizer의 `memcheck`, `racecheck`, `synccheck`. 오류가 발생하면 실패 처리합니다.
5. A의 `eval_wiki_000`에서 전체 레이어 0~31, K/V, head 0, prefill 64·128·512·2048토큰과 decode 신규 128토큰: 총 320개 실제 입력을 GPU encode/decode 후 원본 uint16 비트와 비교합니다.

`real_kv_correctness.json`에 입력별 SHA256·shape·지수 구간·검증 결과를 기록하고 모든 단계가 끝나면 `COMPLETE`를 생성합니다. 이 batch 작업은 정확성 검증이며 decoder latency benchmark는 수행하지 않습니다.

기존 B 검증 결과 파일은 사용자 요청으로 삭제했습니다. 앞으로 검증은 위 명령으로 새 결과 폴더에 기록합니다.
