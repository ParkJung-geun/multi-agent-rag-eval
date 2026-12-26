"""로컬 Llama 호출: 출력 폭주 방지와 직렬화 (Ollama 없이)."""
import json
import threading
import time

import httpx

from app import llm
from app.config import VERIFIER_LOCAL
from app.nodes import Verdicts


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        content = json.dumps({"verdicts": [{"claim_index": 0, "supported": True}]})
        return {"message": {"content": content}, "prompt_eval_count": 1, "eval_count": 1, "done_reason": "stop"}


def test_ollama_request_caps_output_and_drops_free_text_reason(monkeypatch):
    sent = {}
    monkeypatch.setattr(httpx, "post", lambda url, **kw: sent.update(kw["json"]) or FakeResponse())
    parsed, _ = llm.call_ollama("llama", VERIFIER_LOCAL, "s", "u", Verdicts)
    assert 0 < sent["options"]["num_predict"] <= 1500
    assert "reason" not in sent["format"]["$defs"]["Verdict"]["properties"]
    assert parsed.verdicts[0].supported and parsed.verdicts[0].reason == ""


def test_ollama_calls_run_one_at_a_time(monkeypatch):
    running, peak = [0], [0]

    def slow_post(url, **kw):
        running[0] += 1
        peak[0] = max(peak[0], running[0])
        time.sleep(0.05)
        running[0] -= 1
        return FakeResponse()

    monkeypatch.setattr(httpx, "post", slow_post)
    threads = [threading.Thread(target=llm.call_ollama, args=("llama", VERIFIER_LOCAL, "s", "u", Verdicts))
               for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 1


def test_gateway_llama_sends_no_schema_option_and_accepts_plain_answer(monkeypatch):
    from app import gateway
    from app.nodes import Answer

    sent = []

    def fake_chat(model, messages, max_tokens=1500, schema=None):
        sent.append(schema)
        return "사망자는 7명입니다 [D3].", 10, 5

    monkeypatch.setenv("LLM_BACKEND", "gateway")
    monkeypatch.setattr(gateway, "chat", fake_chat)
    parsed, _ = llm.call_ollama("answerer", VERIFIER_LOCAL, "s", "u", Answer)
    assert parsed.answer == "사망자는 7명입니다 [D3]." and parsed.claims == []
    assert set(sent) == {None}


def test_gateway_verdicts_without_wrapper_are_recovered(monkeypatch):
    """Gateway의 Llama가 바깥 {"verdicts": [...]} 없이 항목만 나열해도 판정을 살린다."""
    from app import gateway

    broken = '{"claim_index": 0, "supported": true},\n {"claim_index": 1, "supported": false}'
    monkeypatch.setenv("LLM_BACKEND", "gateway")
    monkeypatch.setattr(gateway, "chat", lambda *a, **k: (broken, 10, 5))
    parsed, _ = llm.call_ollama("llama", VERIFIER_LOCAL, "s", "u", Verdicts)
    assert [(v.claim_index, v.supported) for v in parsed.verdicts] == [(0, True), (1, False)]
