"""2주차 OCR: 이미지·스캔 PDF를 Claude에게 읽혀 rag/data/의 텍스트 문서로 만든다.

    .venv/bin/python -m app.rag.ocr 스캔파일.png --name 문서이름
"""
from __future__ import annotations

import argparse
import base64
from pathlib import Path

from dotenv import load_dotenv

from .. import llm
from ..config import HAIKU, AgentConfig
from .store import DATA_DIR

TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".pdf": "application/pdf"}
SYSTEM = ("문서 이미지의 글자를 그대로 옮겨 적으세요. 첫 줄은 문서 제목, 이후 한 항목을 한 줄로 씁니다. "
          "설명을 덧붙이지 말고, 읽을 수 없는 글자는 [?]로 표시하세요.")


def extract_text(path: Path) -> str:
    media = TYPES[path.suffix.lower()]
    block = {"type": "document" if media == "application/pdf" else "image",
             "source": {"type": "base64", "media_type": media,
                        "data": base64.standard_b64encode(path.read_bytes()).decode()}}
    resp, _, _ = llm.call_text("ocr", AgentConfig(HAIKU, "low", 8000), SYSTEM,
                               [{"role": "user", "content": [block, {"type": "text", "text": "글자를 옮겨 적어 주세요."}]}])
    return llm.text_of(resp)


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    ap = argparse.ArgumentParser()
    ap.add_argument("file", type=Path)
    ap.add_argument("--name", required=True)
    a = ap.parse_args()
    out = DATA_DIR / f"{a.name}.txt"
    out.write_text(extract_text(a.file) + "\n", encoding="utf-8")
    print(f"저장: {out} (등급을 app/access.py의 DOC_LEVELS에 추가하세요. 없으면 대외비)")
