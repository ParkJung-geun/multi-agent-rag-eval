# 멀티 에이전트 리서치 리포트 · 트레이싱 · 평가

3~4주차 과제 **"평가 지표·트레이싱 로그 포함 멀티 에이전트 프로토타입"** 결과물입니다.
LangGraph 상태 그래프로 4개 에이전트를 오케스트레이션하고, 모든 실행을 JSONL로 트레이싱하며,
정량 지표로 v1(기준선) → v2 → v3 → v3.1 개선 실험을 측정합니다.

| 학습 키워드 | 이 저장소에서 |
|---|---|
| LangGraph 상태 기반 오케스트레이션 | `app/graph.py` — `StateGraph` + reducer 상태 + Critic 조건부 엣지(수정 루프) |
| 에이전트 트레이싱 | `app/tracing.py` — 노드 span ⊃ LLM span, 토큰·비용·지연·stop_reason → `traces/<run_id>.jsonl` |
| 자동 평가(Eval) | `eval/` — 데이터셋 + LLM-as-judge(coverage, faithfulness) + 규칙 지표(citation_rate) |
| LLMOps | 프롬프트 버전 관리(`app/prompts/v1.py` ~ `v3_1.py`, `app/config.py`의 `VERSIONS`), 모델 분리 배치, 비용·지연 모니터링, fallback·거절 처리 |
| 정량 지표 기반 성능 개선 | `reports/comparison.md` — 4개 버전 지표 비교와 실패한 개선 시도 분석 |

## 구조

```
START → Planner → Researcher ×N(병렬) → Writer → Critic ─┬─ 통과 / v1 → END
                                           ▲               │
                                           └── 미통과 (v2 이상, 최대 1회 수정)
```

| 에이전트 | 모델 | effort | 역할 |
|---|---|---|---|
| Planner | `claude-haiku-5-5` | low | 질문을 하위 질문 3~5개로 분해, v3 이상은 '꼭 다룰 포인트' 체크리스트도 생성 (structured output) |
| Researcher | `claude-haiku-5-5` | low | 하위 질문별 웹 검색(`web_search_20260318`)·요약, 병렬 실행 |
| Writer | `claude-sonnet-5-6` | medium | 출처 번호가 달린 마크다운 리포트 작성 |
| Critic | `claude-sonnet-5-6` | medium | 4개 루브릭(1~5점) 채점 → 통과/수정 판정 |
| Judge (eval) | `claude-sonnet-5-6` | medium | coverage·faithfulness 채점 |

읽기 중심 작업(계획·검색)은 저렴한 Haiku, 품질이 중요한 작성·검토는 Sonnet에 배치했습니다.
Sonnet 호출에는 서버 측 fallback(`fallbacks="default"`)을 켜고, `refusal`·`schema_enforcement_failed`·`pause_turn`을 처리합니다.

## 실행

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # ANTHROPIC_API_KEY 입력 (LangSmith는 선택)

# 에이전트 실행 (리포트 + 트레이스)
.venv/bin/python main.py "질문" --version v3_1   # v1 | v2 | v3 | v3_1
.venv/bin/python main.py --show-trace latest       # 노드별 타임라인

# 평가
.venv/bin/python -m eval.run_eval --version v1 --limit 6     # 버전별로 실행
.venv/bin/python -m eval.run_eval --compare v1 v2 v3 v3_1     # → reports/comparison.md

# 대시보드 (http://localhost:8501)
.venv/bin/streamlit run dashboard.py

# 테스트 (API 호출 없음, 가짜 클라이언트)
.venv/bin/python -m pytest tests
```

## 평가 지표

| 지표 | 방식 | 의미 |
|---|---|---|
| coverage | LLM-as-judge | 데이터셋의 핵심 포인트 중 리포트가 다룬 비율 |
| faithfulness | LLM-as-judge | 리포트의 사실 주장 중 조사 노트로 뒷받침되는 비율 |
| citation_rate | 규칙 | 본문 문단 중 유효한 출처 번호 `[n]`가 있는 비율 |
| invalid_citations | 규칙 | 출처 목록에 없는 번호를 인용한 횟수 |
| critic_pass_at_1 / final_pass | 트레이스 | 첫 초안 / 최종 리포트의 Critic 통과율 |
| latency_s · total_tokens · cost_usd | 트레이스 | 운영 지표 (LLMOps) |

## 버전

| 버전 | 바꾼 것 | 왜 |
|---|---|---|
| v1 | 기준선 (단순 지시, Critic 루프 없음) | — |
| v2 | 문단별 출처 번호 규칙, 근거 없는 내용 금지, Planner 측면 점검, Critic 수정 1회 | v1의 citation_rate가 0.37로 가장 낮음 |
| v3 | Planner가 하위 질문마다 '꼭 다룰 포인트'를 만들어 Researcher·Writer·Critic이 공유, 분량 900 → 1300단어 | v2에서 coverage 하락 |
| v3.1 | 체크리스트를 질문 전체에서 중요도 순 6~8개로 제한, 본문을 포인트 중심으로 구성 | v3 체크리스트가 문항당 11~15개로 길어 Writer가 다 담지 못함 |

## 결과 (6문항, 같은 judge로 채점)

| 지표 | v1 | v2 | v3 | v3.1 |
|---|---|---|---|---|
| **citation_rate** | 0.366 | 0.874 | 0.885 | **0.886** |
| faithfulness | 0.986 | **1.000** | 0.984 | **1.000** |
| invalid_citations | 0 | 0 | 0 | 0 |
| **coverage** | **0.861** | 0.750 | 0.750 | 0.750 |
| 누락된 핵심 포인트 (6문항 합계) | **5** | 9 | 9 | 9 |
| latency_s (평균) | 61.3 | 142.1 | 160.9 | 126.8 |
| cost_usd (문항당) | 0.272 | 0.516 | 0.565 | 0.472 |

전체 표: [`reports/comparison.md`](reports/comparison.md) · 문항별: [`reports/eval_v1.md`](reports/eval_v1.md) · [`v2`](reports/eval_v2.md) · [`v3`](reports/eval_v3.md) · [`v3_1`](reports/eval_v3_1.md)

**잘 된 것: 인용과 근거**
- v1의 가장 약한 지표였던 citation_rate가 v2에서 0.37 → 0.87로 **2.4배** 올랐고, v3·v3.1에서도 유지됐습니다. 근거 없는 주장(faithfulness)도 거의 0건입니다.
- v3.1은 v2와 품질은 같으면서 **비용 −9%, 지연 −11%** 입니다. 체크리스트 덕분에 첫 초안이 Critic을 통과하는 경우가 생겨(수정 0.83회) 추가 호출이 줄었습니다.

**안 된 것: coverage 회복 → 원인은 프롬프트가 아니라 검색 도구였음**
- v2부터 coverage가 0.86 → 0.75로 떨어졌고, 프롬프트로 고치려 한 v3·v3.1 두 번의 시도 모두 **0.75에서 움직이지 않았습니다.**
- v3.1의 q06 리포트에 *"기술 원리(포집·수송·저장)는 근거 자료를 확보하지 못해 답하기 어렵다"*는 문장이 있어 조사 노트를 열어 보니,
  Researcher가 *"웹 검색 도구의 사용 한도가 초과되어 자료를 찾지 못했다"*고 써 놓고 있었습니다. 그런데 그 노트에는 출처가 8개 붙어 있었습니다.
- 같은 요청을 다시 보내 응답 블록을 보니, Haiku 5.5가 `web_search_20260318`의 **동적 필터링(코드 실행 안에서 검색)** 을 쓰면서
  한 번의 코드 블록으로 검색 4번을 몰아 돌려 `max_uses=4`를 다 쓰고, 다음 코드 블록에서 한도 초과가 나자
  **이미 받은 검색 결과 36건을 버리고 "자료 없음"이라고 답하는** 경우가 있었습니다.
  이 오류는 암호화된 코드 실행 결과 안에 있어서 트레이스의 `tool_errors`에도 잡히지 않았습니다.
- 이런 "검색 실패" 노트는 모든 버전에서 하위 질문의 약 1/3(v1 8/27, v2 12/30, v3 10/30, v3.1 11/30)에 있었습니다.
  v1의 Writer는 빈 부분을 일반 지식으로 채웠지만, v2부터는 "노트에 없는 내용은 쓰지 말 것" 규칙 때문에 그 부분이 그대로 빠졌습니다.
  **그래서 v2 이후 coverage가 떨어졌고, 프롬프트를 바꿔도 회복되지 않은 것으로 보입니다.**
- 확인: 코드 실행이 없는 기본 검색 도구 `web_search_20250305`로 같은 요청을 보내면 Haiku 5.5가 검색 2번으로 정상 요약했습니다.
- 참고로 문항별 점수는 버전마다 크게 흔들립니다(같은 문항의 버전 간 표준편차 평균 0.14, 핵심 포인트 하나가 0.17점). 6문항으로는 작은 차이를 노이즈와 구분하기 어렵습니다.

**다음 실험 (v4 후보)**
1. Researcher 검색 도구를 `web_search_20250305`(코드 실행 없음)로 바꾸고 `max_uses`를 여유 있게 잡는다. v3.1 프롬프트는 그대로 둬서 도구 변경 효과만 본다.
2. 노트가 "자료 없음"인데 검색 결과가 있으면 한 번 다시 요약하게 하는 가드를 넣고, 트레이스에 `failed_notes`를 기록해 이런 실패를 지표로 잡는다.
3. 12문항 전체, 버전당 2회 실행으로 편차를 함께 보고한다.

## 트레이싱으로 잡은 하네스 버그 (LLMOps 사례)

첫 v1 eval에서 citation_rate가 0.18로 나와 리포트를 열어 보니 *"웹 검색이 오류와 호출 한도 초과를 겪었다"*는 문장이 있었습니다.
트레이스를 보니 하위 질문의 약 40%가 `web_searches=0`이었고, 직접 호출해 보니 Haiku 5.5가 검색 입력을 가끔 `{"params": {"query": ...}}`로 감싸 `invalid_tool_input`이 나고 그 실패가 `max_uses=2`를 소진하고 있었습니다.
서버 도구 오류는 예외가 아니라 결과 블록 안의 오류 객체로 오기 때문에 코드가 놓치고 있었습니다.

수정: `max_uses` 2 → 4, 입력 형식 명시, 트레이스에 `tool_errors` 필드 추가.
→ 재실행 후 검색 오류 0건, 출처 없는 노트 0건, v1 citation_rate 0.18 → 0.37. 버그가 있던 결과는 [`reports/archive/`](reports/archive/)에 남겨 두었고, 위 비교는 수정 후 같은 조건에서 다시 돌린 v1 기준입니다.

## 화면

| ① 에이전트 실행 | ② 트레이스 뷰어 |
|---|---|
| ![run](submission/01_run.png) | ![trace](submission/02_trace.png) |
| **③ 평가 결과 (v1 ~ v3.1)** | **④ 아키텍처** |
| ![eval](submission/03_eval.png) | ![arch](submission/04_architecture.png) |

## 트레이스 형식

`traces/<run_id>.jsonl` — 한 줄에 레코드 하나:

```json
{"type": "run_start", "run_id": "...", "meta": {"question": "...", "version": "v2"}}
{"type": "span", "kind": "llm", "name": "researcher", "parent_id": "<노드 span>", "model": "claude-haiku-5-5",
 "input_tokens": 32505, "output_tokens": 3453, "web_searches": 2, "cost_usd": 0.025, "stop_reason": "end_turn", "duration_s": 18.0}
{"type": "span", "kind": "node", "name": "researcher", "duration_s": 31.2, "output": {...}}
{"type": "run_end", "summary": {"latency_s": 120.4, "llm_calls": 9, "cost_usd": 0.31, ...}}
```

`LANGSMITH_API_KEY`와 `LANGSMITH_TRACING=true`를 넣으면 `langsmith.wrappers.wrap_anthropic`으로 LangSmith 트레이싱도 함께 켜집니다(선택).
