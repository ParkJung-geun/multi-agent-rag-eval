"""문서 벡터 저장소 (2주차 RAG를 옮겨 와 개선).

- 청킹: 2주차는 문자 500자 슬라이딩 윈도우라 한 지역의 기록이 중간에 잘렸다.
  여기서는 **줄(기록) 단위로 묶어** 500자 안팎으로 채우고, 각 청크 앞에 문서 제목 줄을 붙인다.
- 임베딩: intfloat/multilingual-e5-small (로컬), 저장: SQLite(rag/rag.db), 검색: 코사인 유사도.

사용법:
    .venv/bin/python -m app.rag.store --reset          # rag/data/ 전체 적재
    .venv/bin/python -m app.rag.store --query "질문"    # 검색 시험
"""
from __future__ import annotations

import argparse
import csv
import io
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .. import gateway
from ..access import ADMIN, DOC_GRADES, doc_level

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "rag" / "data"
DB_PATH = ROOT / "rag" / "rag.db"
EMBED_MODEL = "intfloat/multilingual-e5-small"
CLOUD_DB_PATH = ROOT / "rag" / "rag_cloud.db"  # 배포판: AI Gateway 임베딩
CHUNK_CHARS = 500
SUPPORTED = {".txt", ".md", ".csv"}


@dataclass(frozen=True)
class Chunk:
    id: int          # 전역 청크 번호 → 답변에서 [D<id>]로 인용
    doc: str         # 문서 파일명
    text: str        # 문서 제목 줄 + 본문


def default_db() -> Path:
    return CLOUD_DB_PATH if gateway.enabled() else DB_PATH


def read_records(path: Path) -> tuple[str, list[str]]:
    """문서를 (제목 줄, 기록 목록)으로 나눈다. CSV는 한 행을 한 기록으로 만든다."""
    raw = path.read_text(encoding="utf-8-sig", errors="ignore")
    if path.suffix.lower() == ".csv":
        rows = list(csv.DictReader(io.StringIO(raw)))
        title = f"{path.stem} (CSV, {len(rows)}건)"
        records = [" / ".join(f"{k}: {' '.join((v or '').split())}" for k, v in r.items() if k) for r in rows]
        return title, [r for r in records if r.strip()]
    lines = [ln.strip() for ln in raw.splitlines()]
    lines = [ln for ln in lines if ln]
    return (lines[0] if lines else path.stem), lines[1:]


def chunk_records(title: str, records: list[str], size: int = CHUNK_CHARS) -> list[str]:
    """기록을 자르지 않고 size자 안팎으로 묶는다. 한 기록이 size보다 길면 그 기록만 잘라 나눈다."""
    chunks, buf = [], ""
    for rec in records:
        pieces = [rec[i:i + size] for i in range(0, len(rec), size)] or [rec]
        for p in pieces:
            if buf and len(buf) + len(p) + 1 > size:
                chunks.append(buf)
                buf = ""
            buf = f"{buf}\n{p}" if buf else p
    if buf:
        chunks.append(buf)
    return [f"{title}\n{c}" for c in chunks]


_model = None
_model_lock = threading.Lock()


def embedder():
    global _model
    with _model_lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer
            _model = SentenceTransformer(EMBED_MODEL)
    return _model


def embed(texts: list[str], kind: str) -> np.ndarray:
    if gateway.enabled():
        v = np.array(gateway.embed(texts), dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    # e5 계열은 문서에 "passage: ", 질문에 "query: " 접두어를 붙인다.
    return embedder().encode([f"{kind}: {t}" for t in texts], normalize_embeddings=True,
                             batch_size=32, show_progress_bar=False).astype(np.float32)


def ingest(reset: bool = False, data_dir: Path = DATA_DIR, db_path: Path | None = None) -> int:
    db_path = db_path or default_db()
    if reset and db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY, doc TEXT NOT NULL, text TEXT NOT NULL, embedding BLOB NOT NULL);
    """)
    total = 0
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() not in SUPPORTED:
            continue
        if conn.execute("SELECT 1 FROM chunks WHERE doc = ? LIMIT 1", (path.name,)).fetchone():
            continue
        title, records = read_records(path)
        chunks = chunk_records(title, records)
        vecs = embed(chunks, "passage")
        conn.executemany("INSERT INTO chunks (doc, text, embedding) VALUES (?, ?, ?)",
                         [(path.name, c, v.tobytes()) for c, v in zip(chunks, vecs)])
        conn.commit()
        total += len(chunks)
        print(f"[ok] {path.name}: 청크 {len(chunks)}개")
    conn.close()
    return total


class VectorStore:
    def __init__(self, db_path: Path | None = None):
        db_path = db_path or default_db()
        conn = sqlite3.connect(db_path)
        rows = conn.execute("SELECT id, doc, text, embedding FROM chunks ORDER BY id").fetchall()
        conn.close()
        if not rows:
            raise RuntimeError(f"벡터DB가 비어 있습니다: {db_path} (python -m app.rag.store --reset)")
        self.chunks = [Chunk(r[0], r[1], r[2]) for r in rows]
        self.by_id = {c.id: c for c in self.chunks}
        self.matrix = np.vstack([np.frombuffer(r[3], dtype=np.float32) for r in rows])

    def search(self, query: str, k: int = 4, max_level: int = ADMIN) -> list[tuple[Chunk, float]]:
        q = embed([query], "query")[0]
        scores = self.matrix @ q
        allowed = [i for i in np.argsort(-scores) if doc_level(self.chunks[i].doc) <= max_level]
        return [(self.chunks[i], float(scores[i])) for i in allowed[:k]]

    def docs(self) -> list[str]:
        return sorted({c.doc for c in self.chunks})

    def catalog(self, max_level: int = ADMIN) -> list[str]:
        """Router에 보여 줄 문서 목록: '파일명: 첫 청크의 제목 줄'."""
        first: dict[str, str] = {}
        for c in self.chunks:
            if doc_level(c.doc) <= max_level:
                first.setdefault(c.doc, c.text.split("\n", 1)[0])
        return [f"{d} ({DOC_GRADES[doc_level(d)]}): {first[d]}" for d in sorted(first)]


_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def set_store(store) -> None:
    """테스트에서 가짜 저장소를 주입할 때 쓴다."""
    global _store
    _store = store


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--query")
    ap.add_argument("-k", type=int, default=4)
    a = ap.parse_args()
    if a.query:
        for c, s in VectorStore().search(a.query, a.k):
            print(f"[D{c.id}] {s:.3f} {c.doc}\n  {c.text[:160]!r}")
    else:
        print(f"완료: 청크 {ingest(reset=a.reset)}개 추가 → {default_db()}")
