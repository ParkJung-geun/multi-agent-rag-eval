# 도로교통 AI 상담: 다중 LLM · 문서 RAG · 멀티 에이전트 교차 검증

1~4주차 과제를 하나의 서비스로 합친 프로토타입입니다. 도로교통 자료에 대해 질문하면 여러 회사의 모델이 같은 근거로 답하고, 서로 다른 AI가 답변의 주장을 교차 검증합니다.

- 서비스: https://multi-agent-rag-eval.vercel.app
- 기획: [docs/기획.md](docs/기획.md)

![세 모델의 답변과 교차 검증](submission/02_verification.png)

## 과제 항목과 구현

| 주차 | 항목 | 구현 |
|---|---|---|
| 1 | 기획 | [docs/기획.md](docs/기획.md) |
| 1 | 다중 LLM API (OpenAI·Claude·Llama) | 화면에서 Claude Sonnet 5.6 / Haiku 5.5, Llama 3.1 8B, GPT-5 mini를 골라 나란히 비교 |
| 1 | 프롬프트 실습 | "근거 인용 규칙"과 "단순 지시" 전환 (`app/prompts.py`) |
| 2 | OCR·NLP 전처리 | 공공데이터 CSV 요약(`app/rag/preprocess.py`), 이미지·PDF를 Claude로 읽기(`app/rag/ocr.py`) |
| 2 | 벡터DB | SQLite + 임베딩, 문서 13개 462청크 (`app/rag/store.py`) |
| 2 | Tool Calling·구조화 출력 | 검색 에이전트의 `search_docs` 도구 호출, Pydantic·JSON 스키마 |
| 3~4 | 상태 기반 오케스트레이션 | LangGraph (`app/graph.py`) |
| 3~4 | 트레이싱 | 답변마다 단계별 시간·토큰·비용 표시, JSONL 저장 (`app/tracing.py`) |
| 3~4 | 자동 평가·LLMOps | 20문항 데이터셋, 지표, 회귀 게이트, 버셀 배포 |

## 에이전트 흐름

```
질문 → Router ─┬→ DocRetriever (벡터DB 도구 호출) ─┐
               ├→ WebResearcher (웹 검색)          ┼→ Answerer → 검증자 A(Llama) ∥ 검증자 B(Claude Haiku)
               └→ 근거 없음                        ┘      ▲              │ 엇갈리면 Claude Sonnet 판정
                                                          └─ 근거 없는 주장이 있으면 1회 수정
```

여러 모델을 고르면 분류와 검색은 한 번만 하고, 같은 근거로 모델마다 답변과 검증을 합니다.

## 사용자 등급과 문서 등급

| 사용자 | 검색하는 문서 | 접근 |
|---|---|---|
| 일반 | 공개 | 제한 없음 |
| 직원 | 공개 + 내부 | 접근 코드 |
| 관리자 | 공개 + 내부 + 대외비 | 접근 코드 |

- 검색 단계에서 서버가 걸러내므로 등급 밖 문서는 모델에도 전달되지 않습니다. 문서 목록에도 나오지 않습니다.
- 분류하지 않은 문서는 대외비로 취급합니다 (`app/access.py`).
- "가상_"으로 시작하는 내부·대외비 문서는 등급 시연용 가짜 자료입니다. **이 저장소는 공개이므로 그 내용도 공개되어 있습니다.** 실제 내부 문서를 넣으려면 저장소와 분리해야 합니다.
- 접근 코드는 환경변수 `ACCESS_CODE_STAFF`, `ACCESS_CODE_ADMIN`에만 둡니다.

![관리자 등급](submission/04_grade_admin.png)

## 실행

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements-local.txt
cp .env.example .env                 # ANTHROPIC_API_KEY 입력
ollama pull llama3.1:8b              # Ollama 앱이 켜져 있어야 합니다
.venv/bin/python -m app.rag.store --reset
.venv/bin/uvicorn web.server:app --port 8700     # http://127.0.0.1:8700
.venv/bin/python -m pytest tests     # API 호출 없이 35개
```

로컬에서 OpenAI 모델까지 쓰려면 `vercel env pull`로 AI Gateway 토큰을 받습니다.

## 배포 (Vercel)

| 항목 | 로컬 | 배포판 |
|---|---|---|
| Claude | Anthropic API | Anthropic API |
| Llama 3.1 8B | Ollama | Vercel AI Gateway |
| OpenAI | AI Gateway | AI Gateway |
| 임베딩 | multilingual-e5-small | Google multilingual embedding (`rag/rag_cloud.db`) |

- 문서를 바꾸면 `LLM_BACKEND=gateway`로 `rag/rag_cloud.db`를 다시 만든 뒤 `vercel deploy --prod` 합니다.
- 공개 접속이라 하루 질문 상한(60)을 둡니다. 서버 인스턴스별 집계라 정확한 상한은 아닙니다.
- **알려진 한계:** AI Gateway 무료 등급은 요청 속도 제한(429)이 있어, 배포판은 응답이 3분 넘게 걸리거나 실패할 수 있습니다.

## 트레이싱 로그

`traces/`에 실제 실행 로그 표본이 있습니다. 한 줄이 한 단계이고 모델, 토큰, 시간, 비용이 기록됩니다. 같은 질문을 모델별로 실행한 기록과 등급별 실행 기록을 담았습니다.

## 평가 (Eval)

- 데이터셋: `eval/dataset.jsonl` 20문항 (문서 12, 웹 2, 문서+웹 2, 답할 수 없음 4)
- 지표: 라우팅 정확도, 검색 재현율, 정답성·인용 정밀도(LLM judge), 답불가 거절률, 두 검증자 일치율, 지연·비용
- 실험: 기준선 2회, 프롬프트 v1, 답변 모델 교체(Haiku·Llama), 검증 끔
- 회귀 게이트: `python -m eval.gate --baseline base --candidate prompt_v1 --noise base base_r2`

**현재 구조의 전체 평가는 아직 실행하지 않았습니다.** 따라서 지표 값과 개선 효과는 제시하지 않습니다. 확인한 것은 버셀용 검색에서 정답 문서가 있는 14문항 모두 정답 문서가 검색됐다는 점과, 아래의 개별 실행 관찰입니다.

```bash
.venv/bin/python -m eval.run_eval --version base     # → reports/eval_base.*
```

## 개별 실행에서 관찰한 것 (각 1회, 통계 아님)

- 초등학생 사망자 합산 질문: Claude와 GPT-5 mini는 7명(정답), Llama 8B는 한 번은 13명(오답), 한 번은 "답할 수 없다"고 답했습니다.
- 관리자 질문: Llama 8B가 금액은 맞혔지만 근거 번호를 잘못 달아 교차 검증에서 "근거 확인 필요"로 표시됐습니다.

## 만들면서 잡은 문제 (LLMOps)

| 증상 | 원인 | 조치 |
|---|---|---|
| Llama 호출이 300초 타임아웃 | JSON 스키마를 강제하면 설명 칸에서 특수 공백(U+202F)을 끝없이 반복 | 설명 칸 제거, 출력 길이 상한, 호출 직렬화 |
| Llama의 틀린 답이 검증 없이 나감 | 주장 목록을 본문에 섞어 써서 주장 0개 → 검증 건너뜀 | 답변 문장에서 주장을 뽑아 반드시 검증 |
| 배포판 Llama 400 오류 | Gateway의 Llama는 JSON 스키마 옵션 미지원 | 옵션 제거, 형식이 깨진 판정 복구 |
| 관리자가 대외비 질문에 답을 못 받음 | 분류 에이전트가 "대외비" 표시를 보고 스스로 검색을 거절 | 목록의 문서는 권한 확인이 끝난 것이라고 지시 |

## 저장소 구성

```
app/     에이전트, 검색, 등급, 모델 연결, 트레이싱
web/     서버(FastAPI)와 화면
eval/    데이터셋, 지표, 회귀 게이트
rag/     문서와 벡터DB
tests/   테스트 35개
archive/ 1차 시도(웹 검색 리서치 파이프라인)와 그 평가 결과
dashboard.py  로컬 개발용 Streamlit 트레이스·평가 화면
```
