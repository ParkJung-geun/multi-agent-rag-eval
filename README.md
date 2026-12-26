# 멀티 에이전트 리서치 리포트 · 트레이싱 · 평가

3~4주차 과제 **"평가 지표·트레이싱 로그 포함 멀티 에이전트 프로토타입"** 결과물입니다.
LangGraph 상태 그래프로 4개 에이전트를 오케스트레이션하고, 모든 실행을 JSONL로 트레이싱하며,
정량 지표로 v1(기준선) → v2 → v3 → v3.1 → v4 개선 실험을 측정합니다.
최종 v4는 v1 대비 **coverage 0.86 → 0.94, citation_rate 0.37 → 0.91**이고, 비용은 문항당 $0.31로 v1($0.27)과 비슷합니다.

| 학습 키워드 | 이 저장소에서 |
|---|---|
| LangGraph 상태 기반 오케스트레이션 | `app/graph.py` — `StateGraph` + reducer 상태 + Critic 조건부 엣지(수정 루프) |
| 에이전트 트레이싱 | `app/tracing.py` — 노드 span ⊃ LLM span, 토큰·비용·지연·stop_reason → `traces/<run_id>.jsonl` |
| 자동 평가(Eval) | `eval/` — 데이터셋 + LLM-as-judge(coverage, faithfulness) + 규칙 지표(citation_rate) |
| LLMOps | 프롬프트·도구 버전 관리(`app/prompts/v1.py` ~ `v4.py`, `app/config.py`의 `VERSIONS`), 모델 분리 배치, 비용·지연 모니터링, fallback·거절 처리 |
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
| Researcher | `claude-haiku-5-5` | low | 하위 질문별 웹 검색·요약, 병렬 실행 (v4는 `web_search_20250305`, 이전 버전은 `web_search_20260318`) |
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
.venv/bin/python main.py "질문" --version v4     # v1 | v2 | v3 | v3_1 | v4
.venv/bin/python main.py --show-trace latest       # 노드별 타임라인

# 평가
.venv/bin/python -m eval.run_eval --version v1 --limit 6     # 버전별로 실행
.venv/bin/python -m eval.run_eval --compare v1 v2 v3 v3_1 v4  # → reports/comparison.md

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
| failed_notes | 규칙 | Researcher가 "검색 실패"라고 쓴 노트 수 (요약 첫 200자에 `한도`·`찾지 못했`가 있으면 실패로 셈) |
| latency_s · total_tokens · cost_usd | 트레이스 | 운영 지표 (LLMOps) |

## 버전

| 버전 | 바꾼 것 | 왜 |
|---|---|---|
| v1 | 기준선 (단순 지시, Critic 루프 없음) | — |
| v2 | 문단별 출처 번호 규칙, 근거 없는 내용 금지, Planner 측면 점검, Critic 수정 1회 | v1의 citation_rate가 0.37로 가장 낮음 |
| v3 | Planner가 하위 질문마다 '꼭 다룰 포인트'를 만들어 Researcher·Writer·Critic이 공유, 분량 900 → 1300단어 | v2에서 coverage 하락 |
| v3.1 | 체크리스트를 질문 전체에서 중요도 순 6~8개로 제한, 본문을 포인트 중심으로 구성 | v3 체크리스트가 문항당 11~15개로 길어 Writer가 다 담지 못함 |
| **v4** | v3.1과 프롬프트 동일, **검색 도구만** `web_search_20260318` → `web_search_20250305` | 동적 필터링 검색이 하위 질문의 약 1/3에서 결과를 버리고 "자료 없음"으로 끝남 |

## 결과 (6문항, 같은 judge로 채점)

| 지표 | v1 | v2 | v3 | v3.1 | **v4** |
|---|---|---|---|---|---|
| **coverage** | 0.861 | 0.750 | 0.750 | 0.750 | **0.944** |
| 누락된 핵심 포인트 (6문항 합계) | 5 | 9 | 9 | 9 | **2** |
| **citation_rate** | 0.366 | 0.874 | 0.885 | 0.886 | **0.906** |
| faithfulness | 0.986 | 1.000 | 0.984 | 1.000 | 0.996 |
| invalid_citations | 0 | 0 | 0 | 0 | 0 |
| 검색 실패 노트 (failed_notes 합계) | 8/27 | 12/30 | 10/30 | 11/30 | **0/30** |
| 웹 검색 횟수 (문항당) | — | — | — | 16.2 | 11.0 |
| Critic 수정 횟수 (평균) | 0 | 1.0 | 1.0 | 0.83 | 0.17 |
| latency_s (평균) | 61.3 | 142.1 | 160.9 | 126.8 | 84.9 |
| cost_usd (문항당) | 0.272 | 0.516 | 0.565 | 0.472 | **0.314** |

전체 표: [`reports/comparison.md`](reports/comparison.md) · 문항별: [`v1`](reports/eval_v1.md) · [`v2`](reports/eval_v2.md) · [`v3`](reports/eval_v3.md) · [`v3_1`](reports/eval_v3_1.md) · [`v4`](reports/eval_v4.md)

문항별 coverage (v1 / v2 / v3 / v3.1 / **v4**):
q01 1.00 / 0.67 / 0.83 / 1.00 / **1.00** · q02 1.00 / 0.83 / 0.83 / 1.00 / **1.00** · q03 1.00 / 1.00 / 0.67 / 0.67 / **1.00** ·
q04 0.67 / 1.00 / 0.67 / 0.67 / **0.83** · q05 0.67 / 0.33 / 0.67 / 0.67 / **0.83** · q06 0.83 / 0.67 / 0.83 / 0.50 / **1.00**

### 무엇이 효과가 있었나

**1. 인용 규칙 (v2): citation_rate 0.37 → 0.87**
"문단마다 출처 번호" 규칙과 Critic 수정 루프로 인용이 2.4배가 됐고, 이후 버전에서도 유지됐습니다.

**2. 프롬프트로 coverage 고치기 (v3, v3.1): 효과 없음**
v2부터 coverage가 0.86 → 0.75로 떨어져 체크리스트(v3), 체크리스트 축소(v3.1)를 시도했지만 두 번 다 0.75 그대로였습니다.

**3. 검색 도구 교체 (v4): coverage 0.75 → 0.94**
- v3.1의 q06 리포트에 *"기술 원리(포집·수송·저장)는 근거 자료를 확보하지 못해 답하기 어렵다"*는 문장이 있어 조사 노트를 보니,
  Researcher가 *"웹 검색 도구의 사용 한도가 초과되어 자료를 찾지 못했다"*고 써 놓았는데 그 노트에 출처가 8개 붙어 있었습니다.
- 같은 요청을 다시 보내 보니, Haiku 5.5가 `web_search_20260318`의 동적 필터링(코드 실행 안에서 검색)으로 검색 4번을 한 번에 돌려
  `max_uses=4`를 다 쓰고, 다음 시도에서 한도 초과가 나자 **이미 받은 결과 36건을 버리고 "자료 없음"이라고 답하는** 경우가 있었습니다.
  이 오류는 암호화된 코드 실행 결과 안에 있어 트레이스의 `tool_errors`로도 보이지 않았습니다.
- 이 실패는 모든 버전에서 하위 질문의 약 1/3에 있었습니다. v1은 빈 부분을 일반 지식으로 채웠지만, v2부터는 "노트에 없는 내용은 쓰지 말 것" 규칙 때문에 그대로 빠졌습니다.
- v4는 프롬프트를 v3.1 그대로 두고 **검색 도구만** 코드 실행이 없는 `web_search_20250305`로 바꿨습니다.
  결과: 검색 실패 노트 11 → **0**, 누락 포인트 9 → **2**, coverage **0.944**. 6문항 모두 v3.1과 같거나 올랐습니다.
- 덤으로 비용도 내려갔습니다. 자료가 충실해지자 첫 초안이 Critic을 통과하는 비율이 올라(수정 0.83 → 0.17회) Sonnet 호출이 줄었고,
  검색 횟수도 문항당 16 → 11회로 줄어 **문항당 $0.47 → $0.31 (−33%)**, 지연 127초 → 85초입니다.

**교훈**: 품질 지표가 프롬프트 변경에 반응하지 않으면 프롬프트가 아니라 파이프라인 앞단(도구·데이터)을 의심해야 합니다.
이번에는 리포트 본문 한 문장 → 조사 노트 → 원시 응답 블록 순서로 트레이스를 거슬러 올라가서 원인을 찾았습니다.

### 한계와 다음 단계
- 표본이 6문항입니다. 문항별 점수는 실행마다 흔들립니다(같은 문항의 버전 간 표준편차 평균 0.14). v4의 개선은 6문항 모두에서 같은 방향이라 신호로 보지만, 12문항 전체와 버전당 2회 실행으로 다시 확인하는 것이 좋습니다.
- `critic_*` 지표는 버전마다 Critic 프롬프트가 달라 참고용입니다(v4는 v3.1과 Critic 프롬프트가 같아 이 둘끼리는 비교할 수 있음: 첫 통과율 0.17 → 0.83).
- `failed_notes`는 문구 기반 휴리스틱입니다. 도구 응답 블록을 직접 검사하는 방식으로 바꾸면 더 정확합니다.
- 남은 누락 2건(q04 "수거·운송·안전 문제", q05 "환각·안전성 관리")은 모두 '안전' 관련이라, Planner 체크리스트에 위험·안전 측면을 명시하는 것이 다음 후보입니다.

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
| **③ 평가 결과 (v1 ~ v4)** | **④ 아키텍처** |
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
