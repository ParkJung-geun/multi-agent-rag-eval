"""모델 배치와 실행 설정."""
from dataclasses import dataclass

HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-6"

# 1M 토큰당 달러 (input, output)
PRICES = {
    HAIKU: (0.10, 0.50),
    SONNET: (2.00, 10.00),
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


PLANNER = AgentConfig(HAIKU, "low", 8000)
RESEARCHER = AgentConfig(HAIKU, "low", 16000)
WRITER = AgentConfig(SONNET, "medium", 16000)
CRITIC = AgentConfig(SONNET, "medium", 8000)
JUDGE = AgentConfig(SONNET, "medium", 8000)

MAX_SEARCHES_PER_QUESTION = 4  # 잘못된 입력으로 실패한 호출도 한도에 포함된다
CRITIC_PASS_SCORE = 4  # 1~5점 평균이 이 값 이상이면 통과


@dataclass(frozen=True)
class PipelineVersion:
    name: str
    critic_loop: bool  # False면 Critic은 점수만 매기고 되돌리지 않는다
    max_revisions: int
    checklist: bool = False  # Planner가 '꼭 다룰 포인트'를 만들고 Researcher·Writer·Critic이 공유
    report_words: int = 900
    ranked_checklist: bool = False  # v3.1: 체크리스트를 중요도 순 최대 8개로 제한
    # web_search_20260318은 동적 필터링(코드 실행 안에서 검색)을 쓴다. v4는 코드 실행이 없는 기본 도구를 쓴다.
    search_tool: str = "web_search_20260318"


VERSIONS = {
    "v1": PipelineVersion("v1", critic_loop=False, max_revisions=0),
    "v2": PipelineVersion("v2", critic_loop=True, max_revisions=1),
    "v3": PipelineVersion("v3", critic_loop=True, max_revisions=1, checklist=True, report_words=1300),
    "v3_1": PipelineVersion("v3_1", critic_loop=True, max_revisions=1, checklist=True, report_words=1300,
                            ranked_checklist=True),
    "v4": PipelineVersion("v4", critic_loop=True, max_revisions=1, checklist=True, report_words=1300,
                          ranked_checklist=True, search_tool="web_search_20250305"),
}
MAX_KEY_POINTS = 8


def cost_usd(model: str, input_tokens: int, output_tokens: int, searches: int = 0) -> float:
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return input_tokens / 1e6 * pin + output_tokens / 1e6 * pout + searches * WEB_SEARCH_PRICE
