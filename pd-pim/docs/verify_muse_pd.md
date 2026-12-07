# Muse 1P1D 서빙의 NIXL KV 전송 검증

**목적** — Prefill GPU에서 만든 Muse-Glimmer-30B의 KV를 Decode GPU가 실제로 가져와 생성에 사용하는지 확인한다. 이 경로가 동작해야 후속 멀티세션 실험에서 Decode GPU의 KV 점유와 요청 대기를 분리해 관찰할 수 있다.

**구성** — 같은 노드의 GPU 두 장에 독립적인 vLLM 서버를 하나씩 띄운다. Prefill 서버는 KV를 제공하고, Decode 서버는 `NixlConnector`의 UCX 백엔드를 통해 KV를 가져온다. 입력은 재현 가능한 65토큰 텍스트다.

| 단계 | 수행 내용 |
|---|---|
| 1. Prefill | 클라이언트가 Decode 서버의 전송 계수를 먼저 읽는다. Prefill 서버에 65토큰을 보내 출력 토큰 1개와 원격 엔진·KV 블록 정보를 받는다. |
| 2. Decode | 클라이언트가 원래 65토큰과 KV 블록 정보를 Decode 서버에 보낸다. Decode 서버가 원격 KV를 가져와 첫 출력 토큰부터 직접 8토큰을 생성한다. |
| 3. 실제 전송 확인 | Decode 서버에서 요청 전후의 외부 KV 재사용 토큰 수와 NIXL 전송 바이트 수의 차이를 구한다. |

**성공 기준** — `result.json`에서 `decode_external_tokens > 0`이고 `nixl_bytes_transferred > 0`이어야 한다. Decode 응답의 입력 토큰 ID가 원본과 일치하고 출력이 정확히 8토큰이면 `passed`가 `true`다. 이 판정은 단일 요청의 KV 전달을 검증하며, 메모리 압박은 후속 동시 세션 실험에서 측정한다.

**관측 결과 (2026-12-05)** — RTX 4090 2장, GPU당 CPU 가중치 오프로딩 한도 42 GiB로 실행했다. Decode GPU가 65토큰 프롬프트의 KV를 65토큰 모두 재사용했다. NIXL 전송량은 4,259,840바이트 증가했고 Decode GPU가 8토큰을 생성해 `passed=true`였다. [작업 3100853 결과](../results/2026-12-05_22:30-verify_muse_pd-rtx4090-2-job3100853/result.json) · [실행 설정](../results/2026-12-05_22:30-verify_muse_pd-rtx4090-2-job3100853/check.log)

**PRO 6000 재검증** — 프로젝트 루트에서 `sbatch scripts/verify_muse_pd.sbatch`로 제출한다. 실행 기록은 `results/YYYY-MM-DD_HH:MM-verify_muse_pd-pro6000-2-job<ID>/`의 `check.log`, `prefill.log`, `decode.log`, `result.json`에서 확인한다. [제출 스크립트](../scripts/verify_muse_pd.sbatch) · [검증 코드](../scripts/verify_muse_pd.py)
