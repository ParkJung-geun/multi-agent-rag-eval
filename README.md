# 멀티 에이전트 리서치 리포트 · 트레이싱 · 평가

3~4주차 과제 **"평가 지표·트레이싱 로그 포함 멀티 에이전트 프로토타입"** 결과물입니다.
LangGraph 상태 그래프로 4개 에이전트를 오케스트레이션하고, 모든 실행을 JSONL로 트레이싱하며,
정량 지표로 v1(기준선) → v2(개선판) 성능 개선을 측정합니다.

| 학습 키워드 | 이 저장소에서 |
|---|---|
| LangGraph 상태 기반 오케스트레이션 | `app/graph.py` — `StateGraph` + reducer 상태 + Critic 조건부 엣지(수정 루프) |
| 에이전트 트레이싱 | `app/tracing.py` — 노드 span ⊃ LLM span, 토큰·비용·지연·stop_reason → `traces/<run_id>.jsonl` |
| 자동 평가(Eval) | `eval/` — 데이터셋 + LLM-as-judge(coverage, faithfulness) + 규칙 지표(citation_rate) |
| LLMOps | 프롬프트 버전 관리(`app/prompts/v1.py`, `v2.py`), 모델 분리 배치, 비용·지연 모니터링, fallback·거절 처리 |
| 정량 지표 기반 성능 개선 | `reports/comparison.md` — v1 vs v2 지표 비교 |

## 구조

```
START → Planner → Researcher ×N(병렬) → Writer → Critic ─┬─ 통과 / v1 → END
                                           ▲               │
                                           └── 미통과 (v2, 최대 1회 수정)
```

| 에이전트 | 모델 | effort | 역할 |
|---|---|---|---|
| Planner | `claude-haiku-5-5` | low | 질문을 하위 질문 3~5개로 분해 (structured output) |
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
.venv/bin/python main.py "질문" --version v2
.venv/bin/python main.py --show-trace latest       # 노드별 타임라인

# 평가
.venv/bin/python -m eval.run_eval --version v1 --limit 6
.venv/bin/python -m eval.run_eval --version v2 --limit 6
.venv/bin/python -m eval.run_eval --compare v1 v2  # → reports/comparison.md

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

## 결과: v1 → v2 (6문항, 같은 judge로 채점)

| 지표 | v1 (기준선) | v2 (개선판) | 변화 |
|---|---|---|---|
| **citation_rate** | 0.366 | **0.874** | **+0.508** ✅ |
| faithfulness | 0.986 | 1.000 | +0.014 ✅ |
| invalid_citations | 0 | 0 | 동일 |
| coverage | **0.861** | 0.750 | −0.111 ⚠️ |
| latency_s (평균) | 61.3 | 142.1 | +80.8 ⚠️ |
| cost_usd (문항당) | 0.272 | 0.516 | +0.244 ⚠️ |

전체 표: [`reports/comparison.md`](reports/comparison.md) · 문항별: [`reports/eval_v1.md`](reports/eval_v1.md), [`reports/eval_v2.md`](reports/eval_v2.md)

**해석**
- v1의 가장 약한 지표는 citation_rate(0.37)였습니다. v2에서 "문단마다 출처 번호" 규칙과 Critic 수정 루프를 넣자 **0.87로 2.4배** 올랐고, 근거 없는 주장(faithfulness)도 0건이 되었습니다.
- 대신 **coverage가 0.86 → 0.75로 떨어졌습니다.** 특히 q05(MLOps vs LLMOps)가 0.67 → 0.33으로 하락했습니다. "근거 없는 내용은 쓰지 말 것" + 본문 900단어 제한 때문에, 검색 자료로 확인되지 않은 측면(예: "토큰 비용·지연 모니터링")을 Writer가 빼 버린 것으로 보입니다. 엄격한 근거 규칙과 넓은 범위 사이의 트레이드오프입니다.
- 비용·지연은 Critic 수정 1회(Writer + Critic Sonnet 호출 2회 추가) 때문에 약 2배가 되었습니다.
- `critic_*` 지표는 v2의 Critic 프롬프트가 더 엄격해 버전 간 비교 대상에서 제외했습니다(참고용).

**다음 개선 후보 (v3)**: Planner가 만든 하위 질문마다 Researcher가 자료를 못 찾으면 재검색하도록 하고, Writer 분량 제한을 하위 질문 수에 비례하게 바꿔 coverage를 회복한다. Critic 수정은 coverage·citation 점수가 낮을 때만 돌려 비용을 줄인다.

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
| **③ 평가 결과 (v1 vs v2)** | **④ 아키텍처** |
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
