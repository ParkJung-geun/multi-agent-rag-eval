"""모델 배치와 실험 설정."""
from dataclasses import dataclass, replace

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-6"
OPENAI = "openai/gpt-5-mini"  # 배포판(AI Gateway)에서만
LLAMA = "llama3.1:8b"  # 로컬 Ollama (http://localhost:11434), 비용 0

OLLAMA_URL = "http://localhost:11434"

# 1M 토큰당 달러 (input, output)
PRICES = {
    HAIKU: (0.10, 0.50),
    SONNET: (2.00, 10.00),
    LLAMA: (0.0, 0.0),
}
WEB_SEARCH_PRICE = 10.0 / 1000  # 검색 1회당 달러

# Sonnet 5.6은 서버 측 fallback을 지원한다. Haiku 5.5는 지원하지 않는다.
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = {SONNET}


@dataclass(frozen=True)
class AgentConfig:
    model: str
    effort: str
    max_tokens: int

    @property
    def local(self) -> bool:
        return self.model in (LLAMA, OPENAI)


ROUTER = AgentConfig(HAIKU, "low", 4000)
DOC_AGENT = AgentConfig(HAIKU, "low", 8000)
WEB_AGENT = AgentConfig(HAIKU, "low", 16000)
ANSWERER = AgentConfig(SONNET, "medium", 8000)
VERIFIER_LOCAL = AgentConfig(LLAMA, "-", 4000)
VERIFIER_CLAUDE = AgentConfig(HAIKU, "low", 8000)
ADJUDICATOR = AgentConfig(SONNET, "medium", 8000)
JUDGE = AgentConfig(SONNET, "medium", 8000)

DOC_TOP_K = 4            # search_docs 1회당 청크 수
MAX_DOC_TOOL_ROUNDS = 3  # DocRetriever의 도구 호출 라운드 상한
MAX_EVIDENCE_DOCS = 12   # Answerer에 넘기는 문서 청크 상한
MAX_WEB_SEARCHES = 3


@dataclass(frozen=True)
class PipelineVersion:
    """eval 실험 단위. 한 번에 하나만 바꾼다."""
    name: str
    answer_prompt: str = "v2"        # 1주차 프롬프트 비교: v1(단순) / v2(주장 단위 인용 규칙)
    answer_model: str = SONNET       # 1주차 다중 LLM 비교: Sonnet / Haiku / Llama
    verify: bool = True              # AI 교차 검증 켜기/끄기
    max_revisions: int = 1

    def answerer(self) -> AgentConfig:
        if self.answer_model == SONNET:
            return ANSWERER
        if self.answer_model == HAIKU:
            return replace(ANSWERER, model=HAIKU, effort="low")
        return replace(ANSWERER, model=self.answer_model, effort="-")


VERSIONS = {
    "base": PipelineVersion("base"),
    "prompt_v1": PipelineVersion("prompt_v1", answer_prompt="v1"),
    "ans_haiku": PipelineVersion("ans_haiku", answer_model=HAIKU),
    "ans_llama": PipelineVersion("ans_llama", answer_model=LLAMA),
    "no_verify": PipelineVersion("no_verify", verify=False, max_revisions=0),
    "prompt_v1_no_verify": PipelineVersion("prompt_v1_no_verify", answer_prompt="v1", verify=False, max_revisions=0),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int, searches: int = 0) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout + searches * WEB_SEARCH_PRICE
