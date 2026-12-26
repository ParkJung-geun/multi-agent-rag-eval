"""등급별 문서 접근 (모델 호출 없음)."""
import numpy as np

from app import access
from app.rag import store as store_mod
from app.rag.store import Chunk, VectorStore


def make_store(monkeypatch):
    s = VectorStore.__new__(VectorStore)
    names = ["도로교통법_주요조항_요약.txt", "가상_교통사고다발구간_현장점검_매뉴얼.txt",
             "가상_무인단속장비_운영계획.txt", "분류_안_된_새_문서.txt"]
    s.chunks = [Chunk(i + 1, n, f"{n} 본문") for i, n in enumerate(names)]
    s.matrix = np.ones((4, 2), dtype=np.float32)
    monkeypatch.setattr(store_mod, "embed", lambda texts, kind: np.ones((1, 2), dtype=np.float32))
    return s


def test_search_and_catalog_hide_higher_grade_documents(monkeypatch):
    s = make_store(monkeypatch)
    docs = lambda level: {c.doc for c, _ in s.search("q", 8, max_level=level)}
    assert docs(access.PUBLIC) == {"도로교통법_주요조항_요약.txt"}
    assert len(docs(access.STAFF)) == 2 and len(docs(access.ADMIN)) == 4
    assert not any("가상" in line for line in s.catalog(access.PUBLIC))


def test_higher_grades_need_the_right_code(monkeypatch):
    monkeypatch.setenv("ACCESS_CODE_ADMIN", "secret-1")
    monkeypatch.delenv("ACCESS_CODE_STAFF", raising=False)
    assert access.grade_allowed(access.PUBLIC, "")
    assert access.grade_allowed(access.ADMIN, "secret-1")
    assert not access.grade_allowed(access.ADMIN, "wrong")
    assert not access.grade_allowed(access.STAFF, "")  # 코드가 설정되지 않으면 열리지 않는다
