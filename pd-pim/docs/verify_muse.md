# Muse 도구 호출 왕복 검증

**목적** — 코딩 에이전트에서 도구 실행이 끝난 뒤 모델을 다시 호출하는 흐름을 재현한다. 이 흐름이 동작해야 후속 실험에서 도구 대기 구간을 정의하고, 결과가 돌아왔을 때 세션의 KV 재사용량과 첫 토큰 지연을 측정할 수 있다.

**구성** — GPU 한 장에서 vLLM으로 Muse-Glimmer-30B를 서빙한다. SWE-bench Verified의 Django 과제 이미지(`django-11099.oci`)를 사용하고, mini-SWE-agent가 호출 해석과 컨테이너 명령 실행을 맡는다.

| 단계 | Muse | 검증 클라이언트와 mini-SWE-agent |
|---|---|---|
| 1. 첫 호출 | 파일을 읽으라는 요청을 받고 `bash` 도구로 `cat`을 호출한다. | 컨테이너에 매 실행마다 새로운 무작위 값을 파일로 저장한다. 첫 요청에는 파일 경로만 알려 준다. |
| 2. 도구 실행 | | 호출 ID와 명령을 확인해 컨테이너에서 실행한다. 실제 표준 출력을 같은 호출 ID의 `tool` 메시지로 대화에 추가한다. |
| 3. 재호출 | 도구 출력을 읽고 파일 값을 최종 답변으로 반환한다. | 실제 파일 값, 표준 출력, 최종 답변을 대조한다. |

**성공 기준** — 명령이 종료 코드 0으로 끝나고, 두 번째 호출에서 Muse가 추가 도구 요청 없이 파일 값과 일치하는 답변으로 종료하면 `result.json`의 `matches`가 `true`다. `tool_call_id`, `command`, `stdout`, `reply`로 한 번의 왕복을 추적할 수 있다.

**관측 결과 (2026-12-05)** — RTX 4090 1장, GPU당 CPU 가중치 오프로딩 한도 42 GiB로 실행했다. Muse가 요청한 `cat /testbed/.muse-run-id`가 종료 코드 0으로 끝났다. 다음 응답이 실행 시 생성한 파일 값과 일치해 `matches=true`였다. 요청당 대기 한도는 1,800초, 출력 한도는 512토큰이었다. [작업 3100757 결과](../results/2026-12-05_22:14-verify_muse-rtx4090-1-job3100757/result.json) · [실행 설정](../results/2026-12-05_22:14-verify_muse-rtx4090-1-job3100757/check.log)

**PRO 6000 재검증** — 프로젝트 루트에서 `sbatch scripts/verify_muse.sbatch`로 제출한다. 실행 기록은 `results/YYYY-MM-DD_HH:MM-verify_muse-pro6000-1-job<ID>/`의 `check.log`, `server.log`, `result.json`에서 확인한다. [제출 스크립트](../scripts/verify_muse.sbatch) · [검증 코드](../scripts/verify_muse.py)
