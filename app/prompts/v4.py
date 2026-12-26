"""v4: 프롬프트는 v3.1과 같다. 바뀐 것은 Researcher의 검색 도구뿐이다 (app/config.py의 search_tool).

v3.1까지 쓴 web_search_20260318은 Haiku 5.5가 코드 실행 안에서 검색을 몰아 돌려 max_uses를 다 쓰고,
한도 초과가 나면 이미 받은 결과를 버리고 "자료 없음"이라고 답하는 경우가 하위 질문의 약 1/3에서 있었다.
v4는 코드 실행이 없는 web_search_20250305를 써서 도구 변경 효과만 측정한다.
"""
from .v3_1 import CRITIC, PLANNER, RESEARCHER, WRITER  # noqa: F401
