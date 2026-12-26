"""웹 API: 등급, 상한, 모델 비교 (실제 호출 없음)."""
from fastapi.testclient import TestClient

from web import server

client = TestClient(server.app)


def test_docs_are_filtered_by_grade_and_need_a_code(monkeypatch):
    monkeypatch.setenv("ACCESS_CODE_ADMIN", "admin-test")
    public = [d["name"] for d in client.post("/api/docs", json={}).json()]
    assert public and not any(n.startswith("가상") for n in public)
    assert client.post("/api/docs", json={"grade": 3, "code": "nope"}).status_code == 403
    admin = client.post("/api/docs", json={"grade": 3, "code": "admin-test"}).json()
    assert len(admin) == len(public) + 2


def test_chat_checks_grade_before_spending(monkeypatch):
    server._used.clear()
    assert client.post("/api/chat", json={"question": "q", "grade": 3, "code": "x"}).status_code == 403
    assert not server._used
    monkeypatch.setattr(server, "DAILY_LIMIT", 1)
    body = {"question": "q", "models": ["sonnet", "llama"]}
    assert client.post("/api/chat", json=body).status_code == 429


def test_rejects_too_long_question():
    assert client.post("/api/chat", json={"question": "가" * 501}).status_code == 422
