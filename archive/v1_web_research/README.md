> **보관본 (1차 시도).** 웹 검색 리서치 파이프라인으로 만든 첫 버전입니다. 1·2주차(다중 LLM, 문서 RAG)를 합치지 않았고,
> Writer가 출처 번호를 추정해 붙여 citation 지표를 믿을 수 없다는 점이 드러나 저장소 루트의 RAG 멀티 에이전트로 다시 만들었습니다.
> 코드는 `app.*` 경로가 바뀌어 그대로 실행되지 않으며, 결과·트레이스·캡처를 기록으로 남겨 둔 것입니다.

# 멀티 에이전트 리서치 리포트 · 트레이싱 · 평가

3~4주차 과제 **"평가 지표·트레이싱 로그 포함 멀티 에이전트 프로토타입"** 결과물입니다.
LangGraph 상태 그래프로 4개 에이전트를 오케스트레이션하고, 모든 실행을 JSONL로 트레이싱하며,
정량 지표로 v1(기준선) → v2 → v3 → v3.1 → v4 개선 실험을 측정합니다.
최종 v4는 검색 실패 노트를 약 37% → 3% 이하로 줄여 v2~v3.1의 coverage 하락(0.75)을 되돌렸고(12문항 0.86), citation_rate는 v1 0.37 → 0.91입니다.
같은 v4를 다시 돌리면 coverage·비용·Critic 통과율이 크게 흔들려서, 이 편차까지 측정해 [LLMOps](#llmops) 절에 정리했습니다.

| 학습 키워드 | 이 저장소에서 |
|---|---|
| LangGraph 상태 기반 오케스트레이션 | `app/graph.py` — `StateGraph` + reducer 상태 + Critic 조건부 엣지(수정 루프) |
| 에이전트 트레이싱 | `app/tracing.py` — 노드 span ⊃ LLM span, 토큰·비용·지연·stop_reason → `traces/<run_id>.jsonl` |
| 자동 평가(Eval) | `eval/` — 데이터셋 + LLM-as-judge(coverage, faithfulness) + 규칙 지표(citation_rate) |
| LLMOps | 버전 관리·모델 라우팅·비용 추적·회귀 게이트(`eval/gate.py`)·장애 처리 — [LLMOps](#llmops) 절 참고 |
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
.venv/bin/python -m eval.run_eval --version v4 --suffix _12q  # → reports/eval_v4_12q.* (재실행 결과를 따로 저장)
.venv/bin/python -m eval.run_eval --compare v1 v2 v3 v3_1 v4  # → reports/comparison.md

# 회귀 게이트 (API 호출 없음, 실패 시 exit 1) → reports/gate_<기준>_vs_<후보>.md
.venv/bin/python -m eval.gate --baseline v3_1 --candidate v4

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

### v4 재실행: 12문항 전체 ([`reports/eval_v4_12q.md`](reports/eval_v4_12q.md))

| 지표 | v4 1회차 (6문항) | v4 2회차 (같은 6문항) | v4 2회차 (12문항) |
|---|---|---|---|
| coverage | 0.944 | 0.861 | **0.861** |
| citation_rate | 0.906 | 0.881 | 0.906 |
| faithfulness | 0.996 | 1.000 | 0.996 |
| 검색 실패 노트 비율 | 0% | 3.3% | 약 3% (평균 0.17개/문항) |
| Critic 첫 통과율 | 0.83 | 0.17 | 0.08 |
| Critic 수정 횟수 (평균) | 0.17 | 0.83 | 0.92 |
| latency_s (평균) | 84.9 | 122.4 | 128.0 |
| cost_usd (문항당) | 0.314 | 0.429 | 0.439 |

**코드·프롬프트가 같은데도** 같은 6문항에서 coverage가 0.083 내려가고, Critic이 첫 초안을 거의 통과시키지 않아 수정이 늘면서 비용이 +36%, 지연이 +44% 늘었습니다.
그래서 결론을 다음처럼 고칩니다.

- **확실한 것**: 검색 실패 수정(실패 노트 약 37% → 3% 이하), v2~v3.1 대비 coverage 상승(0.75 → 0.86~0.94), citation_rate 약 0.9 유지, invalid_citations 0.
- **우연이었던 것**: 1회차의 "비용 −33%"와 "Critic 첫 통과율 상승". Critic 판정은 실행마다 흔들리고, 비용은 수정 횟수를 따라갑니다.
- **v1 대비 coverage**: 12문항 기준 v4 0.861로, v1(6문항 0.861)보다 높다고 말할 수 없습니다. v1은 빈 부분을 일반 지식으로 채우는 대신 인용률이 0.37입니다.

### 무엇이 효과가 있었나

**1. 인용 규칙 (v2): citation_rate 0.37 → 0.87**
"문단마다 출처 번호" 규칙과 Critic 수정 루프로 인용이 2.4배가 됐고, 이후 버전에서도 유지됐습니다.

**2. 프롬프트로 coverage 고치기 (v3, v3.1): 효과 없음**
v2부터 coverage가 0.86 → 0.75로 떨어져 체크리스트(v3), 체크리스트 축소(v3.1)를 시도했지만 두 번 다 0.75 그대로였습니다.

**3. 검색 도구 교체 (v4): coverage 0.75 → 0.86~0.94 (실행에 따라)**
- v3.1의 q06 리포트에 *"기술 원리(포집·수송·저장)는 근거 자료를 확보하지 못해 답하기 어렵다"*는 문장이 있어 조사 노트를 보니,
  Researcher가 *"웹 검색 도구의 사용 한도가 초과되어 자료를 찾지 못했다"*고 써 놓았는데 그 노트에 출처가 8개 붙어 있었습니다.
- 같은 요청을 다시 보내 보니, Haiku 5.5가 `web_search_20260318`의 동적 필터링(코드 실행 안에서 검색)으로 검색 4번을 한 번에 돌려
  `max_uses=4`를 다 쓰고, 다음 시도에서 한도 초과가 나자 **이미 받은 결과 36건을 버리고 "자료 없음"이라고 답하는** 경우가 있었습니다.
  이 오류는 암호화된 코드 실행 결과 안에 있어 트레이스의 `tool_errors`로도 보이지 않았습니다.
- 이 실패는 모든 버전에서 하위 질문의 약 1/3에 있었습니다. v1은 빈 부분을 일반 지식으로 채웠지만, v2부터는 "노트에 없는 내용은 쓰지 말 것" 규칙 때문에 그대로 빠졌습니다.
- v4는 프롬프트를 v3.1 그대로 두고 **검색 도구만** 코드 실행이 없는 `web_search_20250305`로 바꿨습니다.
  결과: 검색 실패 노트 11 → **0**, 누락 포인트 9 → **2**, coverage **0.944**. 6문항 모두 v3.1과 같거나 올랐습니다.
- 1회차에서는 비용도 문항당 $0.47 → $0.31로 내려갔지만, 재실행에서는 $0.43이었습니다. 비용은 Critic 수정 횟수에 따라 크게 달라지므로 v4의 비용 절감은 확인되지 않았습니다(위 재실행 표).

**교훈**: 품질 지표가 프롬프트 변경에 반응하지 않으면 프롬프트가 아니라 파이프라인 앞단(도구·데이터)을 의심해야 합니다.
이번에는 리포트 본문 한 문장 → 조사 노트 → 원시 응답 블록 순서로 트레이스를 거슬러 올라가서 원인을 찾았습니다.

### 한계와 다음 단계
- 버전 비교는 6문항·버전당 1회 실행입니다. v4 재실행에서 같은 문항의 coverage가 0.08 움직였으므로, 0.1 미만의 버전 간 차이는 잡음일 수 있습니다. 나머지 버전도 12문항 × 2회 이상으로 다시 돌려야 확실해집니다.
- `critic_*` 지표는 버전마다 Critic 프롬프트가 다르고, 같은 버전에서도 첫 통과율이 0.83 → 0.17로 흔들려 참고용입니다.
- `failed_notes`는 문구 기반 휴리스틱입니다. 도구 응답 블록을 직접 검사하는 방식으로 바꾸면 더 정확합니다.
- 남은 누락 2건(q04 "수거·운송·안전 문제", q05 "환각·안전성 관리")은 모두 '안전' 관련이라, Planner 체크리스트에 위험·안전 측면을 명시하는 것이 다음 후보입니다.

## LLMOps

과제 키워드 'LLMOps 기초'가 이 저장소의 어디에 있는지 정리했습니다.

| LLMOps 요소 | 구현 | 위치 |
|---|---|---|
| 프롬프트·설정 버전 관리 | 버전마다 프롬프트 모듈과 `PipelineVersion`(루프·분량·체크리스트·검색 도구)을 두고, 모든 실행과 eval 결과에 버전 이름을 남김 | `app/prompts/`, `app/config.py`의 `VERSIONS` |
| 모델 라우팅·비용 | 계획·검색은 Haiku 5.5, 작성·검토·채점은 Sonnet 5.6. 호출마다 토큰으로 비용 계산 | `app/config.py`의 `PRICES`·`cost_usd()` |
| 트레이싱 | 노드 span ⊃ LLM span, 토큰·비용·지연·stop_reason·`tool_errors`를 JSONL로 기록 | `app/tracing.py`, `traces/` |
| 평가 기반 의사결정 | 버전마다 같은 데이터셋·같은 judge로 채점하고, 지표가 움직이지 않으면 트레이스로 원인 추적 | `eval/run_eval.py`, `reports/comparison.md` |
| 운영 지표 | 문항별 latency·tokens·cost, 검색 횟수, 검색 실패 노트 비율 | `reports/eval_*.md`, 대시보드 ③ |
| **회귀 게이트** | 새 버전 결과를 기준 버전과 비교해 품질 하락·비용/지연 증가·오류가 기준을 넘으면 실패(exit 1) | `eval/gate.py`, `reports/gate_*.md` |
| 장애 처리 | Sonnet 서버 측 fallback, `refusal`·`schema_enforcement_failed` 감지, 스키마 실패 1회 재시도, `pause_turn` 이어 받기, 서버 도구 오류 수집 | `app/llm.py` |
| 사고 분석 | 트레이스로 찾은 하네스 버그 2건 (아래 절, "무엇이 효과가 있었나" 3번) | `reports/archive/` |

### 회귀 게이트 (`eval/gate.py`)

두 eval 결과에서 **공통 문항만** 짝지어 비교합니다. API를 호출하지 않으므로 CI에서 돌릴 수 있습니다.

| 종류 | 검사 | 기준 |
|---|---|---|
| 품질 하락 | coverage / faithfulness / citation_rate | 0.05 / 0.02 / 0.05 이하 |
| 운영 증가 | cost_usd / latency_s | +20% / +30% 이하 |
| 절대 | error_rate / invalid_citations / 검색 실패 노트 비율 | 0 / 0.5 / 10% 이하 |
| 표본 | 공통 문항 수 | 5개 이상 |

| 실행 | 결과 | 의미 |
|---|---|---|
| [`v3_1 → v4`](reports/gate_v3_1_vs_v4.md) | ✅ 통과 | 모든 검사 통과 |
| [`v1 → v2`](reports/gate_v1_vs_v2.md) | ❌ 실패 | coverage −0.111, 비용 +90%, 지연 +132%, 검색 실패 노트 40% — 당시 게이트가 있었다면 v2의 coverage 하락을 바로 잡았을 것 |
| [`v4 → v4_12q`](reports/gate_v4_vs_v4_12q.md) | ❌ 실패 | **같은 버전 재실행**인데 coverage −0.083, 비용 +36.5%, 지연 +44% |

마지막 결과가 이번 실험에서 얻은 가장 중요한 교훈입니다. 6문항·1회 실행의 잡음이 게이트 기준보다 커서, 지금 기준으로는 변경이 없어도 게이트가 실패할 수 있습니다.
게이트를 실제로 쓰려면 ① 같은 버전을 여러 번 돌려 잡음 폭을 재고 그보다 넓게 기준을 잡거나, ② 문항 수와 반복 횟수를 늘려 평균의 흔들림을 줄여야 합니다.

### 아직 없는 것
- 시간에 따른 모니터링·알림 (지금은 eval을 돌릴 때만 지표가 생김)
- 프롬프트 캐싱 (Writer 수정 단계에서 같은 노트를 다시 보내므로 다음 비용 절감 후보)
- 게이트 기준 자동 보정 (반복 실행으로 잰 잡음 폭을 기준에 반영)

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
