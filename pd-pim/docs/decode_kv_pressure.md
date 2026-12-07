# 실험 1. 고정 동시성(closed-loop) 부하: SWE-bench 실제 에이전트 실행 중 Decode KV 압박 측정

결과는 [실험 1 결과 리포트](report_closed_loop_c8_c64.md)에 정리했다. 별도 실험인 Poisson 도착 + KV 8 GiB 제한은 [README](../README.md#실험-2-poisson-도착--kv-8-gib-제한)에 있다.

도구 호출 이후 같은 에이전트가 돌아올 때 기존 KV가 남아 있는지, 생성 중 요청이 선점되는지, 새 요청의 입장이 지연되는지 측정한다. 각 조건에서 Muse가 명령을 생성하고 mini-SWE-agent가 과제 전용 Apptainer 컨테이너에서 실행한다. 다음 모델 호출에는 그 실행의 도구 출력이 포함된다.

| 조건 | 설정 |
|---|---|
| 과제 | SWE-bench Verified 500개 중 고정 순서(`prepare.py --limit`, 기본 150)로 고른 150개. 한 슬롯이 비면 다음 과제를 시작한다(closed-loop). 과제당 최대 250 step(모델 호출 1회 + 도구 실행)이며, 완료된 세션 수에는 step 한도(`LimitsExceeded`)나 문맥 한도(`ContextExceeded`)로 끝난 세션도 포함한다. 세션 오류가 10%를 넘을 때만 조건을 실패로 본다. 패치 정답률은 평가하지 않는다. |
| 통합형 | 같은 노드의 RTX PRO 6000 두 장에 독립 TP=1 서버를 띄운다. 세션을 번갈아 배정하고 모든 턴을 같은 서버로 보낸다. |
| 분리형 | 1P1D, 각 TP=1. 매 턴 같은 chat 입력으로 P에서 NIXL/UCX 전송 정보를 받은 뒤 D에서 실제 도구 호출 또는 응답을 생성한다. |
| 부하 | 시스템 전체 동시 세션 64·32·16·8(완료)과 128(진행 중)에서 통합형과 분리형을 한 번씩 실행한다. 모든 작업에 같은 과제 투입 순서를 사용한다. 4·2·1은 c8에서도 압박이 없어 취소했다. 모델의 행동·문맥 길이·도구 실행 시간은 조건별로 달라질 수 있다. |
| vLLM | 0.28, BF16, eager, 문맥 131,072, 생성 한도 1,024, temperature 0, prefix cache 활성, 블록 16, max-num-seqs = max(32, 동시 세션 수), hybrid KV 자동 선택, 계측 스케줄러와 동기 스케줄링. GPU 메모리 예산은 설치 버전의 기본값 0.92다. |

## 실행

150개 과제와 이미지를 준비한 환경에서는 두 번째 명령 블록부터 실행한다. 과제 준비에는 네트워크와 이미지 저장 공간이 필요하다.

```bash
cd /home/hybyun0207/aso-internship/pd-pim
root=/lustre/hybyun0207/pd-pim
"$root/envs/runner/bin/python" scripts/kv_pressure/prepare.py "$root/kv-pressure"
```

```bash
cd /home/hybyun0207/aso-internship/pd-pim
# 동시성 목록의 i/2번째 값을 쓰고, 짝수 index는 통합형, 홀수는 분리형이다.
CONCURRENCIES="64 32 16 8" sbatch --array=0-7 scripts/decode_kv_pressure.sbatch live
```

과제별 호출 한도와 문맥 상한은 제출 환경의 `AGENT_STEPS`, `MAX_MODEL_LEN`으로 조정한다. 통합형과 분리형은 별도 Slurm 작업이며, 각 작업은 독립적으로 최대 72시간을 요청한다. 작업 사이에 의존성을 두지 않고 GPU가 비는 대로 병렬로 실행했다. 실행 순서는 `scontrol update JobId=<ID> Nice=<값>`으로 조정했다. 사용자당 GPU 4장(작업 2개)이 QoS 상한이다. (`scripts/submit_kv_pressure.sh`는 초기의 afterany 순차 제출 방식이다.) 두 구성 모두 `asus_pro6000`(node55·56)과 `gigabyte_pro6000`(node57·58)을 배정 후보로 사용한다. 각 작업은 한 노드에서 RTX PRO 6000 두 장을 할당받는다. 물리 노드는 작업마다 달라질 수 있으므로 manifest의 호스트와 check.log의 GPU UUID·드라이버를 비교한다. 150개 과제를 한 작업에서 연속 실행해 KV 이력을 유지한다. 실측 실행 시간은 c8 약 5시간, c16~c64 약 2~3.5시간이다. c32 이상에서는 실행 시간을 가장 긴 세션(250 step, 1.5~2시간)이 결정한다. 동시성 c에서는 최대 c개의 쓰기 가능한 과제 sandbox(각 약 2.7 GB)가 노드 임시 공간(/tmp)을 사용하므로, c64는 CPU 16·메모리 256G, c128은 CPU 32·메모리 448G로 늘려 제출했다(기본 CPU 8·144G). 작업 도중 시간 제한에 도달하면 해당 조건을 새 서버에서 다시 측정한다.

## 결과 해석

| 질문 | 결과 파일과 판정 |
|---|---|
| 도구 대기 중 이전 KV가 회수됐나? | `pressure.json`에서 관측 가능한 대기 구간과 퇴거 구간 수를 비교한다. 해제 블록을 확인할 수 없었던 구간은 별도 집계한다. 마지막 도구 실행에서 종료한 세션은 다음 호출의 재개 TTFT 표본이 없다. |
| 어떤 요청이 영향을 받았나? | 엔진별 선점된 호출 ID, 선점을 가로지른 스트림 청크 간격, KV 할당 거절부터 다음 성공까지의 시간을 확인한다. 일반 대기열 길이만으로 KV 부족을 판정하지 않는다. |
| 실제 부하는 어땠나? | `kvp-s*.jsonl`의 호출별 usage·공통 prefix·TTFT, 도구 시작/종료·결과, 세션 종료 사유를 확인한다. P/D의 TTFT는 P 요청부터 D의 첫 토큰 청크까지다. 두 구성의 호출 수, 입력 길이, 도구 대기 시간 분포도 함께 비교한다. |
| 조건이 완주했나? | `summary.json`의 오류와 150세션 완료 여부, P/D의 NIXL 바이트와 외부 KV 적중을 확인한다. `*-engine.jsonl`의 capacity 이벤트에는 실제 hybrid 설정과 엔진 블록 수가 있다. `metrics.jsonl`은 실행 중 엔진 계수다. |

실행 결과는 `results/*-kv_pressure_live_<구성>_c<동시성>_r1-pro6000-2-job*/`에 남는다. 각 조건당 하나의 성공 폴더를 선택해 비교한다.

```bash
python scripts/kv_pressure/analyze.py --compare results/*-kv_pressure_live_*_c*_r1-pro6000-2-job*/ > results/pressure_comparison.csv
```

[실험 제출 스크립트](../scripts/decode_kv_pressure.sbatch) · [라이브 부하 생성](../scripts/kv_pressure/live.py) · [도구 실행과 모델 통신](../scripts/kv_pressure/live_agent.py)
