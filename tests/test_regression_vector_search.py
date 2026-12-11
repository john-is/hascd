# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Strict Regression Suite: summary embeddings, model/size switching, and vector + hybrid search."""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, ClassVar

import pytest

from hascd.embeddings import (
    MOCK_EMBED_DIMS,
    MOCK_EMBED_MODEL,
    EmbeddingError,
    HashEmbeddingClient,
    OllamaEmbeddingClient,
    code_chunks,
    embedding_coverage,
    node_embedding_texts,
    reciprocal_rank_fusion,
    vector_search,
)
from hascd.main import main
from hascd.storage_db import DigestDatabase

SOURCE = "\n".join(
    ["import os", "class Billing:"]
    + [
        line
        for i in range(1, 8)
        for line in (
            f"    def charge_{i}(self, amount: int) -> int:",
            f"        if amount > {i * 10} and os.environ.get('BILLING_{i}'):",
            f"            return amount * {i}",
            "        return amount",
            "",
        )
    ]
)


@pytest.fixture
def digested(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[Path, Path]:
    src = tmp_path / "billing.py"
    src.write_text(SOURCE, encoding="utf-8")
    db_file = tmp_path / "d.sqlite"
    assert main(["digest", str(src), "--mock-llm", "--max-active-tokens", "60", "--db", str(db_file)]) == 0
    capsys.readouterr()
    return src, db_file


def _settings(db_file: Path) -> tuple[str, int] | None:
    db = DigestDatabase(str(db_file))
    try:
        return db.get_embedding_settings()
    finally:
        db.close()


def _vector_keys(db_file: Path) -> set[tuple[str, int]]:
    conn = sqlite3.connect(db_file)
    try:
        return {(m, d) for m, d in conn.execute("SELECT DISTINCT model, dims FROM node_embeddings")}
    finally:
        conn.close()


def _vector_count(db_file: Path, model: str, dims: int) -> int:
    conn = sqlite3.connect(db_file)
    try:
        return int(conn.execute("SELECT COUNT(*) FROM node_embeddings WHERE model = ? AND dims = ?", (model, dims)).fetchone()[0])
    finally:
        conn.close()


def test_digest_embeds_every_summary_and_code_chunk_automatically(digested: tuple[Path, Path]) -> None:
    _, db_file = digested
    assert _settings(db_file) == (MOCK_EMBED_MODEL, MOCK_EMBED_DIMS)
    db = DigestDatabase(str(db_file))
    try:
        sources = db.embedding_sources(db.preferred_snapshot_ids())
        embedded, total = embedding_coverage(db, MOCK_EMBED_MODEL, MOCK_EMBED_DIMS, db.preferred_snapshot_ids())
    finally:
        db.close()
    assert total == len(sources) > 0
    assert embedded == total
    kinds = {kind for node in sources for kind, _ in node_embedding_texts(node)}
    assert kinds == {"summary", "code"}
    # Every L1 block has code, so there are more vectors than distinct summaries.
    assert _vector_count(db_file, MOCK_EMBED_MODEL, MOCK_EMBED_DIMS) > len({n["summary_intent"] for n in sources})


def test_redigest_reuses_vectors(digested: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    src, db_file = digested
    assert main(["digest", str(src), "--mock-llm", "--force", "--max-active-tokens", "60", "--db", str(db_file)]) == 0
    assert "Embeddings       : 0 new vector(s)" in capsys.readouterr().out


def test_no_embed_flag_skips_embedding(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "billing.py"
    src.write_text(SOURCE, encoding="utf-8")
    db_file = tmp_path / "d.sqlite"
    assert main(["digest", str(src), "--mock-llm", "--no-embed", "--db", str(db_file)]) == 0
    assert "Embeddings" not in capsys.readouterr().out
    assert _settings(db_file) is None


def test_vector_and_hybrid_search(digested: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    _, db_file = digested
    # Only the mock root summary says "orchestrates domain operations"; "billing" appears in no summary.
    assert main(["search", "billing orchestrates domain operations", "--mode", "vector", "--limit", "1", "--db", str(db_file)]) == 0
    out = capsys.readouterr().out
    assert "Vector Matches (1):" in out
    assert "Workflow: orchestrates" in out
    assert "[summary " in out

    assert main(["search", "BILLING_3", "--db", str(db_file)]) == 0
    out = capsys.readouterr().out
    assert "Hybrid (FTS5 + vector) Matches" in out
    assert "[text" in out

    assert main(["search", "BILLING_3", "--mode", "fts", "--db", str(db_file)]) == 0
    out = capsys.readouterr().out
    assert "FTS5 Matches" in out
    assert "[text" not in out
    assert "[meaning" not in out


def test_vector_search_finds_code_the_summary_never_mentions(digested: tuple[Path, Path]) -> None:
    _, db_file = digested
    db = DigestDatabase(str(db_file))
    try:
        # Mock summaries never mention "amount" or "environ"; only the code does.
        hits = vector_search(db, HashEmbeddingClient(), "amount environ return", db.preferred_snapshot_ids(), 3)
    finally:
        db.close()
    assert hits
    assert hits[0]["match"] == "code"
    assert hits[0]["level"] == 1
    assert "amount" not in hits[0]["summary_intent"]


def test_code_chunks_split_on_lines_and_keep_everything() -> None:
    code = "\n".join(f"line_{i} = {i}" for i in range(400))
    chunks = code_chunks(code, max_chars=200)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    assert "\n".join(chunks) == code
    long_line = "x" * 450
    assert code_chunks(long_line, max_chars=200) == ["x" * 200, "x" * 200, "x" * 50]
    assert code_chunks("  \n\n") == []
    assert node_embedding_texts({"summary_intent": "", "code_text": ""}) == []


def test_reciprocal_rank_fusion_prefers_nodes_found_by_both() -> None:
    def hit(uid: int, **extra: Any) -> dict[str, Any]:
        return {"node_uid": uid, "file_path": "f.py", "line_start": uid, **extra}

    fused = reciprocal_rank_fusion([[hit(1), hit(2), hit(3)], [hit(3, similarity=0.9), hit(4, similarity=0.8)]], limit=3)
    assert [h["node_uid"] for h in fused] == [3, 1, 2]
    assert fused[0]["similarity"] == 0.9


def test_embed_switches_model_size_and_prunes(digested: tuple[Path, Path], capsys: pytest.CaptureFixture[str]) -> None:
    _, db_file = digested
    assert main(["embed", "--model", MOCK_EMBED_MODEL, "--dims", "32", "--db", str(db_file)]) == 0
    out = capsys.readouterr().out
    assert "32 dims" in out
    assert "Search now uses" in out
    assert _settings(db_file) == (MOCK_EMBED_MODEL, 32)
    assert _vector_keys(db_file) == {(MOCK_EMBED_MODEL, 32), (MOCK_EMBED_MODEL, MOCK_EMBED_DIMS)}
    # The switch re-vectorized code chunks as well as summaries.
    assert _vector_count(db_file, MOCK_EMBED_MODEL, 32) == _vector_count(db_file, MOCK_EMBED_MODEL, MOCK_EMBED_DIMS)

    assert main(["embed", "--prune", "--db", str(db_file)]) == 0
    assert "Embedded 0 new" in capsys.readouterr().out
    assert _vector_keys(db_file) == {(MOCK_EMBED_MODEL, 32)}
    db = DigestDatabase(str(db_file))
    try:
        embedded, total = embedding_coverage(db, MOCK_EMBED_MODEL, 32, db.preferred_snapshot_ids())
    finally:
        db.close()
    assert embedded == total  # pruning kept every code and summary vector still in use

    assert main(["search", "orchestrates", "--mode", "vector", "--db", str(db_file)]) == 0
    assert "Vector Matches" in capsys.readouterr().out


def test_unreachable_embedder_never_fails_digest_or_search(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "billing.py"
    src.write_text(SOURCE, encoding="utf-8")
    db_file = tmp_path / "d.sqlite"
    db = DigestDatabase(str(db_file))
    db.set_embedding_settings("some-embedder", 0)
    db.close()
    dead_url = "http://127.0.0.1:9/api/embed"

    assert main(["digest", str(src), "--mock-llm", "--embed-url", dead_url, "--db", str(db_file)]) == 0
    captured = capsys.readouterr()
    assert "summaries were saved but not embedded" in captured.err
    assert "Root Intent Summary" in captured.out

    assert main(["search", "BILLING_3", "--embed-url", dead_url, "--db", str(db_file)]) == 0
    captured = capsys.readouterr()
    assert "showing full-text matches only" in captured.err
    assert "FTS5 Matches" in captured.out

    assert main(["search", "BILLING_3", "--mode", "vector", "--embed-url", dead_url, "--db", str(db_file)]) == 1
    assert main(["embed", "--embed-url", dead_url, "--db", str(db_file)]) == 1
    assert "Search keeps using some-embedder" in capsys.readouterr().err


def test_search_without_embeddings_falls_back_to_fts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "billing.py"
    src.write_text(SOURCE, encoding="utf-8")
    db_file = tmp_path / "d.sqlite"
    assert main(["digest", str(src), "--mock-llm", "--no-embed", "--db", str(db_file)]) == 0
    capsys.readouterr()
    assert main(["search", "BILLING_3", "--db", str(db_file)]) == 0
    captured = capsys.readouterr()
    assert "no embeddings yet" in captured.err
    assert "FTS5 Matches" in captured.out


class _FakeOllama(BaseHTTPRequestHandler):
    requests: ClassVar[list[dict[str, Any]]] = []

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeOllama.requests.append(body)
        if body["model"] == "missing":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b'{"error":"model \\"missing\\" not found"}')
            return
        size = body.get("dimensions", 3)
        payload = {"embeddings": [[float(i + 1)] * size for i, _ in enumerate(body["input"])]}
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode())

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def fake_ollama() -> Iterator[str]:
    _FakeOllama.requests = []
    server = HTTPServer(("127.0.0.1", 0), _FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/api/embed"
    finally:
        server.shutdown()


def test_ollama_client_sends_batch_and_dimensions(fake_ollama: str) -> None:
    vectors = OllamaEmbeddingClient("emb", dims=5, url=fake_ollama).embed(["a", "b"])
    assert [len(v) for v in vectors] == [5, 5]
    assert _FakeOllama.requests[-1] == {"model": "emb", "input": ["a", "b"], "dimensions": 5}

    OllamaEmbeddingClient("emb", url=fake_ollama).embed(["a"])
    assert "dimensions" not in _FakeOllama.requests[-1]

    with pytest.raises(EmbeddingError, match="ollama pull missing"):
        OllamaEmbeddingClient("missing", url=fake_ollama).embed(["a"])


def test_hash_embedder_is_deterministic() -> None:
    client = HashEmbeddingClient()
    assert client.embed(["charge the card"]) == client.embed(["charge the card"])
    assert len(client.embed(["x"])[0]) == MOCK_EMBED_DIMS
