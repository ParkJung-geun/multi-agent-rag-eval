"""사용자 등급과 문서 등급. 검색 단계에서 서버가 걸러내므로 등급 밖 문서는 모델에도 전달되지 않는다."""
from __future__ import annotations

import hmac
import os

PUBLIC, STAFF, ADMIN = 1, 2, 3
USER_GRADES = {PUBLIC: "일반", STAFF: "직원", ADMIN: "관리자"}
DOC_GRADES = {PUBLIC: "공개", STAFF: "내부", ADMIN: "대외비"}
CODE_ENV = {STAFF: "ACCESS_CODE_STAFF", ADMIN: "ACCESS_CODE_ADMIN"}

# 목록에 없는 문서는 가장 높은 등급으로 본다 (분류를 빠뜨려도 새지 않게).
DOC_LEVELS = {
    "교통사고_12세이하어린이_2025.txt": PUBLIC,
    "교통사고_가해피해차종별_2025.txt": PUBLIC,
    "교통사고_사고유형별_2025.txt": PUBLIC,
    "교통수단별이용량_2025_시군구요약.txt": PUBLIC,
    "국토교통부_ITS정책.csv": PUBLIC,
    "노선별평균이용량_2025_시군구요약.txt": PUBLIC,
    "대중교통이용인원_2025_시군구요약.txt": PUBLIC,
    "도로교통법_주요조항_요약.txt": PUBLIC,
    "시간대별이용량_2025_시군구요약.txt": PUBLIC,
    "정류장평균이용량_2025_시군구요약.txt": PUBLIC,
    "휴게소_전기차충전소_2026.txt": PUBLIC,
    "가상_교통사고다발구간_현장점검_매뉴얼.txt": STAFF,
    "가상_무인단속장비_운영계획.txt": ADMIN,
}


def doc_level(name: str) -> int:
    return DOC_LEVELS.get(name, ADMIN)


def grade_allowed(grade: int, code: str) -> bool:
    """일반 등급은 누구나, 직원·관리자는 서버에 설정된 접근 코드가 맞아야 한다."""
    if grade == PUBLIC:
        return True
    expected = os.getenv(CODE_ENV.get(grade, ""), "")
    return bool(expected) and hmac.compare_digest(expected.encode(), (code or "").encode())
