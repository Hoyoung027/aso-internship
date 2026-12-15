# 멀티턴 P/D 분리 서빙과 선택적 Decode 오프로딩 선행연구

2026-12-14 기준 · 연구 논문 및 프리프린트 71편 · 번호는 아래 표와 실험 계획서에서 공통으로 사용한다.

**핵심 질문**은 복귀한 세션 A의 Append Prefill을 Decode GPU에서 수행하기 위해 다른 활성 요청 B의 KV와 Attention을 호스트 PIM에 맡길 때, B가 다음 턴에 부담할 복원 비용까지 감안해도 이득이 있는가이다.

## 먼저 읽을 논문과 비교할 설계

| 순서 | 읽을 논문 | 이미 다룬 문제 | 이번 연구에서 분리해 확인할 효과 |
|---|---|---|---|
| 1 | PPD 21, AMPD 22, Load-Aware Prefill Deflection 23 | 증분 Prefill 배치와 기존 Decode 보호 | 잘 조정한 GPU 스케줄러도 SLO를 지키지 못하는 부하 구간이 있는가? |
| 2 | CHIME 55, NEO 44, LibraPIM 57 | Attention 분리, 선택적 호스트 실행, 장치 부하 균형 | 같은 배치 정책에서 CPU와 PIM의 실효 처리 시간이 얼마나 다른가? |
| 3 | Adrenaline 48, DuoPD 56, DualPace 45 | P 자원 활용, 공유 HBM에서 전체 Decode 실행, CPU와 GPU 협업 | 노드 간 이동과 호스트 링크 비용을 포함하면 어떤 구성이 유리한가? |
| 4 | TraceLab 1, Copilot 2, KV Residency 3, Residency Is Not Enough 4 | 세션별 재사용, 라우팅 및 입력 변화 | 낮은 적중률 중 배치 정책으로 실제 회복할 수 있는 비중은 얼마인가? |
| 5 | Continuum 9, TripleKV 10, EfficientAgent 11 | 복귀 시점과 유휴 KV 관리 | 같은 복귀 예측기를 쓰더라도 활성 Decode 단계부터 배치를 바꾸는 것이 유리한가? |

## 연구 차별성에 대한 판단

**가장 강한 비교군은 동적 P/D 라우팅과 현재 부하 기반 선택적 오프로딩을 함께 쓰는 시스템이다.** 이 시스템과 제안 정책에 같은 GPU, PIM, KV 용량, Chunk 예산, 라우팅 규칙을 제공한다. 제안 정책만 후보 요청이 다음 턴에 GPU로 돌아올 때의 복원 비용을 배치 결정에 포함한다.

예를 들어 현재 길이와 남은 출력량이 비슷한 B와 C 중 한 요청만 호스트로 보낼 수 있다고 하자. B는 짧은 도구 호출 후 곧 복귀하고 C는 세션을 종료할 가능성이 높다. C를 선택했을 때 B의 복원 비용이 줄어드는지, 그 이득이 잘못된 예측으로 사라지는지 확인한다. 두 세션 모두 곧 돌아오거나 유휴 KV가 어차피 축출된다면 차이가 작을 수 있다.

- **정책 효과**는 동일한 장치에서 미래 복원 비용 항을 켜고 끄며 측정한다.
- **하드웨어 효과**는 동일한 선택 정책에서 호스트 저장만, CPU Attention, PIM Attention을 비교한다.
- **적용 범위**는 P의 Prefix 보유율과 P–D 링크를 바꿔 확인한다. P가 거의 모든 KV를 보유하면 D 실행의 필요성이 작아질 수 있다.
- **신규성은 검증 중이다.** 위 조합의 효과는 실험 가설이다. 우선순위 논문에서 실제 의사결정 시점, 미래 정보 사용 여부, 비용식을 원문 단위로 대조한 뒤 기여를 확정한다.

## 조사 범위와 읽는 법

학회 논문 페이지, 저자·기관 공개 자료, arXiv 초록과 공개 본문을 이용한 주제별 조사다. 일부 항목은 초록 또는 서지 정보 수준에서 선별했다. arXiv 링크는 심사 통과를 뜻하지 않는다. 표의 마지막 열은 이번 연구에 적용할 아이디어이며, 원 논문의 실험 결과를 재현했다는 의미는 없다. CHIME의 이전 제목 L3는 같은 arXiv 번호이므로 한 번만 집계했다. PNM은 메모리 근처에서 연산하는 구조를 포함하며, 각 논문의 장치와 호스트 LPDDR PIM의 성능 수치를 직접 교환할 수 없다.

## 에이전트 워크로드와 KV 재사용

| 번호 | 논문 및 원문 | 연구에 적용할 점 |
|---|---|---|
| 1 | [TraceLab](https://arxiv.org/abs/2606.30560)<br>TraceLab: Characterizing Coding Agent Workloads for LLM Serving | Claude Code와 Codex의 긴 문맥, 짧은 출력, 도구 지연 분포에서 실험 입력을 만든다. [공개 자료](https://github.com/uw-syfi/TraceLab) |
| 2 | [Agentic Coding in the Wild](https://www.microsoft.com/en-us/research/publication/agentic-coding-in-the-wild-characterizing-github-copilot-at-production-scale/)<br>Agentic Coding in the Wild: Characterizing GitHub Copilot at Production Scale | Copilot의 도구 호출 사이와 사용자 턴 사이를 구분한다. 문맥 압축과 모델 전환도 기록한다. |
| 3 | [Understanding KV Residency](https://arxiv.org/abs/2610.22863)<br>Understanding KV Residency in Production-Scale Agentic LLM Workloads | 같은 세션이 다른 배포 인스턴스로 이동한 경우를 용량 부족과 분리한다. |
| 4 | [Residency Is Not Enough](https://arxiv.org/abs/2612.11419)<br>Residency Is Not Enough: Where Agent Prompts Lose the Prefix Cache, and What the Serving Layer Can Recover | 프롬프트 재작성으로 사라진 공통 부분과 캐시 축출로 사라진 부분을 따로 센다. |
| 5 | [MAServeBench](https://arxiv.org/abs/2610.40293)<br>MAServeBench: Benchmarking Multi-Agent LLM Serving Systems with Hierarchical Collaboration Workloads | 개별 호출 지연을 줄여도 전체 작업 완료 시간이 줄지 않는 경우를 확인한다. |
| 6 | [InferCept](https://www.cs.princeton.edu/~ravian/COS597_F24/papers/infercept.pdf)<br>InferCept: Efficient Intercept Support for  Augmented Large Language Model Inference | 외부 호출로 멈춘 요청의 KV 유지, 교체, 재계산 비용을 비교한다. |
| 7 | [Autellix](https://arxiv.org/abs/2502.13965)<br>Autellix: An Efficient Serving Engine for LLM Agents as General Programs | 여러 호출을 하나의 프로그램으로 묶어 대기 시간과 완료 시간을 추적한다. |
| 8 | [ThunderAgent](https://arxiv.org/abs/2602.13692)<br>ThunderAgent: A Simple, Fast and Program-Aware Agentic Inference System | 실행 중인 에이전트 프로그램을 기준으로 동시성 제어를 검토한다. |
| 9 | [Continuum](https://arxiv.org/abs/2511.02230)<br>Continuum: Efficient and Robust Multi-Turn LLM Agent Scheduling with KV Cache Time-to-Live | 도구별 KV 보존 시간과 프로그램 스케줄링을 결합한 비교군이다. |
| 10 | [TripleKV](https://arxiv.org/abs/2611.25112)<br>TripleKV: Predict, Prefetch, Protect -- KV Cache Management for AI Agents | 복귀 시점 예측과 선제 복원을 이미 다룬다. 예측만으로 신규성을 주장하기 어렵다. |
| 11 | [EfficientAgent](https://arxiv.org/abs/2609.33762)<br>EfficientAgent: What Makes KV Cache Offloading Work for Concurrent Agents? | 호스트 용량과 실제 작업 집합 크기의 비율에 따라 오프로딩 효과를 나눠 본다. |
| 12 | [Ask the Tool, Don’t Guess](https://arxiv.org/abs/2609.18849)<br>Ask the Tool, Don't Guess: Agent Tool Calls Hold Their Progress, and the Serving System Should Read It | 도구 진행률을 볼 수 있을 때와 과거 지연만 알 때를 비교한다. |
| 13 | [Learning Agent Execution](https://arxiv.org/abs/2608.14624)<br>Learning Agent Execution for KV-Cache Management in Agentic Serving | 에이전트 실행 이력으로 KV 관리 결정을 학습하는 접근을 검토한다. |
| 14 | [Leyline](https://arxiv.org/abs/2606.01065)<br>Leyline: KV Cache Directives for Agentic Inference | 에이전트가 제공할 수 있는 KV 관리 힌트와 서버 자체 추정치를 구분한다. |
| 15 | [ReCache](https://arxiv.org/abs/2608.19662)<br>ReCache: Efficient KV Cache Reuse and Compression for Tool-Augmented LLM Agents | 반복되는 도구 설명의 재사용과 세션 전체의 연속 Prefix 재사용을 구분한다. |
| 16 | [CachedAttention](https://arxiv.org/abs/2403.19708)<br>Cost-Efficient Large Language Model Serving for Multi-turn Conversations with CachedAttention | 멀티턴 KV 계층화와 복원 경로의 기준선이다. |

## P/D 분리와 다음 턴의 실행 위치

| 번호 | 논문 및 원문 | 연구에 적용할 점 |
|---|---|---|
| 17 | [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/)<br>Splitwise: Efficient generative LLM inference using phase splitting | 일반적인 Prefill과 Decode의 하드웨어 요구 차이와 상태 전달 비용을 정리한다. |
| 18 | [DistServe](https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin)<br>DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving | TTFT와 TPOT를 동시에 충족하는 처리량을 목표로 P/D 자원을 배분한다. |
| 19 | [Mooncake](https://www.usenix.org/conference/fast25/presentation/qin)<br>Mooncake: Trading More Storage for Less Computation — A KVCache-centric Architecture for Serving LLM Chatbot | KV 중심의 분산 배치와 과부하 시 요청 수용 정책을 살펴본다. |
| 20 | [MemServe](https://arxiv.org/abs/2406.17565)<br>MemServe: Context Caching for Disaggregated LLM Serving with Elastic Memory Pool | 전역 프롬프트 트리와 캐시 지역성을 고려하는 분리형 서빙을 비교한다. |
| 21 | [PPD](https://proceedings.mlr.press/v306/li26dq.html)<br>Not All Prefills Are Equal: PPD Disaggregation for Multi-turn LLM Serving | 긴 캐시를 재사용하는 Append를 D에서 처리할 때의 간섭과 동적 라우팅을 직접 비교한다. |
| 22 | [AMPD](https://proceedings.mlr.press/v306/he26r.html)<br>Efficient Multi-round LLM Inference over Disaggregated Serving | 멀티라운드의 증분 Prefill을 어디서 어떤 순서로 실행할지 부하에 맞춰 결정한다. |
| 23 | [Load-Aware Prefill Deflection](https://arxiv.org/abs/2607.02043)<br>Towards Load-Aware Prefill Deflection for Disaggregated LLM Serving | 기존 Decode의 토큰 지연 한계 내에서 D에 배치 가능한 Chunk 크기를 찾는 강한 비교군이다. |
| 24 | [TaiChi](https://arxiv.org/abs/2508.01989)<br>Prefill-Decode Aggregation or Disaggregation? Unifying Both for Goodput-Optimized LLM Serving | TTFT와 TPOT 여유를 활용하는 통합·분리 혼합 정책을 비교한다. |
| 25 | [KVLearn](https://arxiv.org/abs/2610.28637)<br>To Keep or Not to Keep: Learning KV Cache Retention in Disaggregated LLM Serving Systems | 분리형 환경에서 재사용 가능성과 메모리 압력을 고려하는 KV 보존 정책을 검토한다. |
| 26 | [LMCache](https://arxiv.org/abs/2510.09665)<br>LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference | GPU 외부 KV 계층의 저장과 복원만으로 얻는 성능을 측정한다. |
| 27 | [KVServe](https://arxiv.org/abs/2605.13734)<br>KVServe: Service-Aware KV Cache Compression for Communication-Efficient Disaggregated LLM Serving | 전송 비용을 줄인 P 경로도 포함해 D 실행의 이점이 유지되는지 검증한다. |
| 28 | [CacheGen](https://arxiv.org/abs/2310.07240)<br>CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving | KV 압축·복원 비용과 전송 절감량을 함께 계산한다. 정밀도가 다른 결과는 별도로 보고한다. |

## Decode 스케줄링과 간섭

| 번호 | 논문 및 원문 | 연구에 적용할 점 |
|---|---|---|
| 29 | [Orca](https://www.usenix.org/conference/osdi22/presentation/yu)<br>Orca: A Distributed Serving System for Transformer-Based Generative Models | Iteration별 배치 구성 변화를 기록할 근거가 된다. |
| 30 | [PagedAttention](https://arxiv.org/abs/2309.06180)<br>Efficient Memory Management for Large Language Model Serving with PagedAttention | KV 블록 할당과 공유를 바탕으로 활성 점유량과 회수 가능량을 구분한다. |
| 31 | [SGLang](https://arxiv.org/abs/2312.07104)<br>SGLang: Efficient Execution of Structured Language Model Programs | RadixAttention의 Prefix 재사용을 바탕으로 엔진별 캐시 동작을 비교한다. |
| 32 | [SARATHI](https://arxiv.org/abs/2308.16369)<br>SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills | Chunked Prefill과 Decode를 같은 배치에 넣는 원리를 확인한다. |
| 33 | [Sarathi-Serve](https://arxiv.org/abs/2403.02310)<br>Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve | Chunk 크기를 조절한 GPU 단독 기준선을 만든다. |
| 34 | [POD-Attention](https://arxiv.org/abs/2410.18038)<br>POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference | 혼합 배치의 Prefill과 Decode Attention 커널 중첩으로 줄일 수 있는 간섭을 파악한다. |
| 35 | [Deadline-Aware Adaptive Prefill Chunking](https://arxiv.org/abs/2609.07883)<br>Deadline-Aware Adaptive Prefill Chunking for Efficient Large Language Model Serving | 고정 Chunk와 지연 목표에 맞춘 가변 Chunk를 비교한다. |
| 36 | [Nexus](https://arxiv.org/abs/2507.06608)<br>Nexus:Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving | 단일 GPU 내 자원 분할로 완화할 수 있는 간섭의 범위를 확인한다. |
| 37 | [Llumnix](https://arxiv.org/abs/2406.03243)<br>Llumnix: Dynamic Scheduling for Large Language Model Serving | 실행 중 요청의 KV 이전 비용과 부하 균형 개선을 함께 본다. |
| 38 | [FastServe](https://arxiv.org/abs/2305.05920)<br>Fast Distributed Inference Serving for Large Language Models | 선점으로 인한 대기 시간 개선과 KV 이동 비용을 비교한다. |
| 39 | [Fairness in Serving LLMs](https://arxiv.org/abs/2401.00588)<br>Fairness in Serving Large Language Models | 긴 요청이나 특정 사용자의 지연이 전체 처리량에 가려지는지 확인한다. |
| 40 | [Locality-aware Fair Scheduling](https://arxiv.org/abs/2501.14312)<br>Locality-aware Fair Scheduling in LLM Serving | 캐시 지역성 우선 정책으로 일부 요청이 오래 기다리는지 평가한다. |
| 41 | [Robust KV Cache Management](https://arxiv.org/abs/2607.16892)<br>Robust KV Cache Management for LLM Serving under Output Token Length Uncertainty | 남은 출력 길이에 대한 과소·과대 예측이 선점과 메모리 낭비에 미치는 영향을 본다. |
| 42 | [Beyond Prediction](https://arxiv.org/abs/2606.18431)<br>Beyond Prediction: Tail-Aware Scheduling for LLM Inference | 평균 예측 오차가 비슷해도 긴 꼬리 지연이 달라지는지 확인한다. |
| 43 | [HAServe](https://arxiv.org/abs/2605.08581)<br>HAServe: Horizon-Aware Scheduling and Memory Co-Design for Efficient LLM Serving | 미래 요청을 고려하는 메모리 관리와 스케줄링을 비교한다. |

## Attention 분리와 CPU·GPU 협력

| 번호 | 논문 및 원문 | 연구에 적용할 점 |
|---|---|---|
| 44 | [NEO](https://arxiv.org/abs/2411.01142)<br>NEO: Saving GPU Memory Crisis with CPU Offloading for Online LLM Inference | 일부 KV와 Attention을 호스트 CPU로 보내는 부하 인지형 비교군이다. PIM 자체의 효과를 분리한다. |
| 45 | [DualPace](https://arxiv.org/abs/2610.33501)<br>DualPace: Decoupled Scheduling and Cooperative GPU--CPU Decoding for LLM Serving | CPU에서 전체 Decode를 수행하거나 Dense 연산을 GPU에 맡기는 두 경로를 비교한다. |
| 46 | [FastDecode](https://arxiv.org/abs/2403.11421)<br>FastDecode: High-Throughput GPU-Efficient LLM Serving using Heterogeneous Pipelines | GPU와 CPU 사이의 Decode 분할 및 처리량 모델을 참고한다. |
| 47 | [Lamina](https://arxiv.org/abs/2405.01814)<br>Efficient and Economic Large Language Model Inference with Attention Offloading | Attention 오프로딩의 장치 조합과 비용 대비 처리량을 평가한다. |
| 48 | [Adrenaline](https://arxiv.org/abs/2503.20552)<br>Injecting Adrenaline into LLM Serving: Boosting Resource Utilization and Throughput via Attention Disaggregation | 여유 있는 P 자원에 Decode Attention을 맡긴다. 호스트 PIM을 쓰지 않는 대안이다. |
| 49 | [Infinite-LLM](https://arxiv.org/abs/2401.02669)<br>Infinite-LLM: Efficient LLM Service for Long Context with DistAttention and Distributed KVCache | 긴 KV를 분산 배치한 상태에서 Attention을 분할하는 방법을 검토한다. |
| 50 | [Attention-FFN Design Space](https://arxiv.org/abs/2605.28302)<br>How Far Can Disaggregation Go? A Design-Space Exploration of Attention-FFN Disaggregation for Efficient MoE LLM Serving | 모델 구조와 통신 경로가 달라질 때 연산 분리의 손익이 바뀌는지 확인한다. |
| 51 | [TriForm](https://arxiv.org/abs/2607.25498)<br>Beyond Prefill-Decode Disaggregation: Dissecting LLM Inference for Heterogeneous Platforms via Dynamic Operator Scheduling | 이기종 장치에서 단계보다 세밀한 연산 단위로 분리하는 설계를 비교한다. |
| 52 | [HGCA](https://arxiv.org/abs/2507.03153)<br>HGCA: Hybrid GPU-CPU Attention for Long Context LLM Inference | 긴 문맥에서 GPU와 CPU가 Attention을 나눠 처리하는 방식과 요청 단위 분할을 비교한다. |
| 53 | [HeadInfer](https://arxiv.org/abs/2502.12574)<br>HeadInfer: Memory-Efficient LLM Inference by Head-wise Offloading | 헤드 단위 KV 오프로딩을 요청 단위 배치와 대조한다. |
| 54 | [FlexGen](https://arxiv.org/abs/2303.06865)<br>FlexGen: High-Throughput Generative Inference of Large Language Models with a Single GPU | 오프라인 처리량 중심의 계층형 메모리 최적화다. 온라인 SLO 결과와 구분한다. |

## PIM·PNM과 성능 모델

| 번호 | 논문 및 원문 | 연구에 적용할 점 |
|---|---|---|
| 55 | [CHIME](https://arxiv.org/abs/2504.17584)<br>CHIME: A Case for Efficient Long-Context Attention-FC Disaggregated Inference with DIMM-PIM | 호스트 DIMM-PIM의 Attention과 GPU FC를 결합한다. 레이어 동기화와 통신 중첩 모델의 출발점이다. |
| 56 | [DuoPD](https://arxiv.org/abs/2610.26131)<br>A Hybrid GPU and Processing-Near-Memory Architecture with Shared DRAM for Efficient Prefill-Decode Disaggregation | 공유 HBM을 활용해 PNM에서 전체 Decode를 수행한다. 호스트 링크를 거치는 설계와 비용이 다르다. |
| 57 | [LibraPIM](https://skku-compasslab.github.io/compasslab/publications/250802-pact-librapim/)<br>LibraPIM: Dynamic Load Rebalancing to Maximize Utilization in PIM-Assisted LLM Inference Systems | xPU와 PIM의 동적 부하 재분배를 비교한다. 요청의 다음 턴 비용을 추가할 이유를 검증한다. |
| 58 | [AttAcc](https://dblp.org/rec/conf/asplos/0006CKKKKA24.html)<br>AttAcc! Unleashing the Power of PIM for Batched Transformer-based Generative Model Inference. | 배치 Attention에서 내부 KV 읽기량과 외부 전송량의 차이를 모델링한다. |
| 59 | [NeuPIMs](https://arxiv.org/abs/2403.00579)<br>NeuPIMs: NPU-PIM Heterogeneous Acceleration for Batched LLM Inferencing | NPU와 PIM의 배치 분할 및 파이프라인 중첩을 참고한다. |
| 60 | [IANUS](https://arxiv.org/abs/2410.15008)<br>IANUS: Integrated Accelerator based on NPU-PIM Unified Memory System | 통합 메모리를 쓰는 NPU-PIM 구조와 분리된 호스트 메모리의 차이를 확인한다. |
| 61 | [LoL-PIM](https://arxiv.org/abs/2412.20166)<br>LoL-PIM: Long-Context LLM Decoding with Scalable DRAM-PIM System | 긴 문맥 Decode를 여러 PIM 자원으로 확장할 때의 데이터 배치를 검토한다. |
| 62 | [PAPI](https://arxiv.org/abs/2502.15470)<br>PAPI: Exploiting Dynamic Parallelism in Large Language Model Decoding with a Processing-In-Memory-Enabled Computing System | 배치와 연산 모양에 따라 유리한 병렬화 방식이 바뀌는지 본다. |
| 63 | [PAISE](https://www.samsungsds.com/kr/publications/1289474_11655.html)<br>PAISE: PIM-Accelerated Inference Scheduling Engine for Transformer-based LLM | 모델과 장치 사양에 따른 연산별 오프로딩 결정을 참고한다. |
| 64 | [AQPIM](https://arxiv.org/abs/2604.18137)<br>AQPIM: Breaking the PIM Capacity Wall for LLMs with In-Memory Activation Quantization | 양자화로 KV 용량과 연산을 함께 줄이는 확장안이다. 같은 정밀도의 배치 실험 이후에 다룬다. |
| 65 | [RH+](https://arxiv.org/abs/2606.05511)<br>RH+: Row-Hit-Optimized Scheduling for PIM-based LLM Inference | DRAM Row Hit에 따라 실효 대역폭이 달라지는 효과를 모델에 반영한다. |
| 66 | [Heterogeneous DRAM-PIM-GPU Design](https://arxiv.org/abs/2608.04169)<br>On Design Principles for Efficient Heterogeneous DRAM-PIM-GPU Systems | GPU와 PIM을 결합할 때 장치 간 인터페이스와 병목을 점검한다. |
| 67 | [LP-Spec](https://arxiv.org/abs/2508.07227)<br>LP-Spec: Leveraging LPDDR PIM for Efficient LLM Mobile Speculative Inference with Architecture-Dataflow Co-Optimization | LPDDR PIM 설계 참고용이다. 모바일 추측 디코딩 성능을 서버에 그대로 적용할 수 없다. |
| 68 | [General-Purpose PNM](https://arxiv.org/abs/2608.03555)<br>Heterogeneous LLM Serving with General-Purpose Processing-Near-Memory for Retrieval-Based Sparse Attention | 검색 기반 희소 Attention의 메모리 근접 연산을 검토한다. Dense Attention과 구분한다. |
| 69 | [PIM Is All You Need](https://arxiv.org/abs/2502.07578)<br>PIM Is All You Need: A CXL-Enabled GPU-Free System for Large Language Model Inference | CXL 기반 GPU 없는 설계를 통해 전체 Decode를 넘기는 경우의 추가 요구사항을 본다. |
| 70 | [Vidur](https://arxiv.org/abs/2405.05465)<br>Vidur: A Large-Scale Simulation Framework For LLM Inference | GPU 프로파일을 활용한 서빙 시뮬레이션과 실측 오차 검증에 참고한다. |
| 71 | [LLMServingSim 2.0](https://arxiv.org/abs/2602.23036)<br>LLMServingSim 2.0: A Unified Simulator for Heterogeneous and Disaggregated LLM Serving Infrastructure | 분리형 이기종 시스템의 런타임과 장치 모델을 연결할 때 필요한 확장을 확인한다. |

