# 실험 B — 추론 대비 KV codec 단독 비용 비교

[전체 계획](../README.md) · [Decoder API](decoder.md)

기존 B runner 세 개를 `src/benchmark_b.py`로 통합했습니다. 제출 스크립트는 `slurm/run_experiment_b.sbatch` 하나입니다. 과거 결과는 삭제했고, 구현 검증을 위한 소규모 실행과 최종 성능 실행은 반복 횟수·job name으로 구분합니다.

## 시나리오

| ID | 추론 시간 | Codec 시간 | 보고할 비율 |
|---|---|---|---|
| B-1 | T토큰 전체 prefill P(T) | 해당 prefill의 전체 KV 압축 E(T) | E(T)/P(T) |
| B-2 | 과거 T토큰을 가진 1-token forward+argmax S(T) | 과거 T토큰 전체 KV 복원 D(T) | D(T)/S(T) |
| B-3 | T에서 시작하는 연속 64 decode forward+argmax의 총시간 W64(T) | 그 구간의 신규 64토큰 KV만 압축 Enew64(T) | Enew64(T)/W64(T) |

B-2는 압축된 과거 KV를 매 step 복원하고 복원본을 다음 step까지 유지하지 않는 정책의 단독 비용을 봅니다. 새 토큰은 BF16 상태입니다. B-3는 신규 KV를 BF16으로 모아 완성된 64토큰 블록만 압축하는 정책입니다. Enew64(T)와 평균 step당 비용 Enew64(T)/64를 함께 기록합니다.

추론과 codec은 독립적으로 측정합니다. 복원 결과를 attention에 연결하는 통합 실험은 아닙니다. 비율을 실제 slowdown이나 그 상한으로 해석하지 않습니다.

## 공통 조건

| 항목 | 설정 |
|---|---|
| 모델 | 로컬 Llama-3.1-8B-Instruct, BF16, Transformers 직접 실행, SDPA, eval/inference_mode |
| GPU | suma_rtx4090의 RTX 4090 한 장, cs-gpu-01만 제외; 특정 노드 고정 없이 배정 |
| 입력 | data/prompts_wikitext.jsonl evaluation 문서를 순서대로 이어 토큰화; BOS + 동일 시작점의 T토큰 |
| Batch·context | Batch 1, T=512 / 1024 / 2048 / 4096 / 8192 |
| KV | 전체 32 layer × K/V × 8 KV head × head_dim 128 |
| Codec 레이아웃 | head-major [B*H_kv*tokens,128], layer/K/V별 한 호출 = 모델 전체 64회 호출 |
| 포맷 | ZipServ 8×8 → 16×64 → 64×64; 완성된 64토큰 블록 |
| 지수 구간 | A의 261005_022642_exp-a_job-2392257/analysis/calibration.json, layer별 K/V 고정 |
| 반복 | 각 component/mode/timer/trial마다 warm-up 100회, 측정 100회, trial 3회 |
| 모드 | eager/eager, graph/graph 각각 비교. 혼합 모드 비율은 계산하지 않음 |
| 시간 | GPU event span과 synchronized wall-clock, 별도 표본, median/p95 보고; 비율은 median의 비율 |

B-3에서 1회는 64-step 구간 전체입니다. Warm-up도 매번 같은 T에서 시작하는 64-step 구간입니다. 반복·mode·trial마다 같은 초기 상태로 돌아가며 decode warm-up이 context를 늘리지 않습니다.

StaticCache를 추론 두 모드 모두 사용합니다. B-1 capacity=T, B-2=T+1, B-3=T+64입니다. Decode의 미래 슬롯은 mask로 차단하지만 attention에 전달되는 저장 공간 길이는 capacity입니다. DynamicCache의 매-step torch.cat 복사 비용은 포함하지 않습니다. B-1도 KV 저장 공간을 미리 할당하고 재사용하는 prefill입니다.

Batch 1의 원본 KV는 신규 1토큰=128 KiB, 신규 64토큰=8 MiB입니다. 과거 T=512/1024/2048/4096/8192이면 64/128/256/512/1024 MiB입니다.

## 측정 범위와 검증

- GPU event span은 커널 합산 시간이 아니며, 구간 내 GPU가 다음 제출을 기다리는 간격도 포함할 수 있습니다. Wall은 호출 시작부터 stream 완료까지입니다. 각 표본 앞의 state reset·stream sync는 시간에서 제외합니다.
- GPU와 wall은 별도 표본으로 측정합니다. 모든 component에서 같은 방식으로 준비·측정합니다. Component/mode/timer 측정 순서는 trial별로 섞습니다.
- 빌드, graph capture, warm-up, codec 버퍼 할당, 검증, CPU 전송은 측정 밖입니다. 모델 forward 내부의 연산·임시 할당은 추론 시간에 포함합니다.
- Layout 변환은 preallocated destination으로 전체 KV copy를 수행하며 별도 component로 측정합니다. Codec 시간에 포함하지 않습니다.
- Codec graph 하나에 모델 전체 64회 호출을 capture합니다. 추론 graph 하나는 B-1 전체 prefill, B-2 1-step, B-3 전체 64-step입니다.
- 실제 입력의 모든 layer/head에 대해 encode/decode BF16 비트가 일치하는지 검사합니다. Graph도 eager의 생성 토큰과 전체 KV 비트를 비교합니다.
- B-2 decoder 입력은 실제 길이로 잘라 복사한 7개 압축 배열만 사용합니다. Encoder workspace를 decoder 입력으로 보유하지 않습니다.
- Graph capture/일치 검증 실패는 `graph_status.json`과 report에 기록하고 eager만 보고합니다. Eager 실패·OOM·시간 초과는 작업 실패이며 COMPLETE가 생기지 않습니다.
- 저장량은 실제 압축 배열+offset+padding입니다. Encoder가 예약한 최대 payload/workspace 크기는 `codec_allocated_bytes`로 별도 기록합니다. 저장량 절감이 실제 peak GPU 메모리 절감을 뜻하지 않습니다.

## GPU 실행 명령

로그인 노드에서 제출합니다. 사용자 요청에 따라 앞으로는 `--nodelist`로 특정 노드를 고정하지 않습니다. `suma_rtx4090`의 정상 노드 모두 사용하며, `cs-gpu-01`만 제외합니다. 각 결과의 node·GPU UUID를 기록해 노드 차이를 확인합니다. 별도 가상환경 재설치는 필요 없습니다. 기존 .venv와 CUDA 12.8을 스크립트에서 설정합니다.

```bash
cd /home/hybyun0207/aso-internship/kv-lossless-bench
```

### Codec 정확성·Sanitizer 검증

```bash
sbatch slurm/validate_decoder.sbatch
```

### 소규모 실제 모델 실행 확인 (성능 결과 제출용 아님)

```bash
for scenario in b1 b2 b3; do
  KV_SCENARIO="$scenario" KV_CONTEXT=512 \
  KV_MODES="eager graph" KV_WARMUP=1 KV_REPEATS=2 KV_TRIALS=1 \
    sbatch --job-name="kv-$scenario-smoke" \
      slurm/run_experiment_b.sbatch
done
```

### 최종 실험: 15개 작업, 두 모드

```bash
for scenario in b1 b2 b3; do
  for T in 512 1024 2048 4096 8192; do
    KV_SCENARIO="$scenario" KV_CONTEXT="$T" \
    KV_MODES="eager graph" \
    KV_WARMUP=100 KV_REPEATS=100 KV_TRIALS=3 \
      sbatch --job-name="kv-$scenario-$T" \
        slurm/run_experiment_b.sbatch
  done
done
```

전체 실행은 자동 제출하지 않습니다. B-3의 100회는 100개 구간으로, 두 timer와 두 mode가 별도 실행되고 warm-up도 반복되므로 오래 걸릴 수 있습니다. 기본 제한은 4시간입니다. 시간 초과 시 표본 수를 줄인 결과와 섞지 말고 같은 조건에 `sbatch --time=08:00:00 ...`으로 재실행합니다.

스크립트는 각 작업에서 codec 테스트와 작은 Llama 모델의 세 시나리오 end-to-end 검증을 먼저 수행합니다. 일반 문장에 대한 모델 전체 round trip도 timing 전에 수행합니다. GPU·모델·source snapshot·입력 hash·각종 버전과 측정 조건을 저장합니다.

## 결과 위치와 표

```text
results/<timestamp>_exp-b-b{1,2,3}_job-<jobid>/
  <run_id>.log
  source/                       # 실행한 소스 사본
  benchmark/run_metadata.json
  benchmark/summary.csv          # 동일 mode/timer 비율, median/p95, 저장량
  benchmark/latency_samples.csv  # component별 원시 표본
  benchmark/graph_status.json
  benchmark/report.md
  benchmark/COMPLETE
  COMPLETE                      # 스크립트까지 정상 종료
```

B-1: T / mode / timer / prefill ms / 전체 KV 압축 ms / 비율 / 저장량 절감률.

B-2: T / mode / timer / 1-step ms / 과거 KV 복원 ms / 비율.

B-3: 시작 T / mode / timer / 64-step 총 ms / 신규 KV 압축 ms / step당 상각 ms / 비율.

각 표에 layout 변환 시간을 별도 열로 표시합니다. Eager/graph 시간 차이는 실행 방식에 대한 민감도이며 CPU launch 비용만을 정확히 분리한 값은 아닙니다. Pure kernel 실행 시간을 확인하려면 별도 profiler 실행에서 GPU timeline을 확인합니다.

## 최종 결과 그래프

[최종 결과 보고서와 그림](../results/experiment-b-figures/report.md)에 15개 최종 작업을 집계했습니다. 소규모 검증 작업은 제외하고 54,000개 원시 표본을 재검산했습니다. GPU와 wall 타이머의 비율·절대 시간·graph 감소율·B-3 상각 비용, 포맷 저장량을 PNG로 제공합니다.

```bash
.venv/bin/python src/plot_experiment_b.py
```

출처는 `results/experiment-b-figures/manifest.json`, 전체 요약은 `combined_summary.csv`에 기록합니다.
