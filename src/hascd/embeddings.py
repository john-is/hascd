# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Embedding clients, vector storage helpers, and vector/hybrid search for HASCD digests.

Embeddings come from a dedicated local embedding model (Ollama `/api/embed` by default), separate from the
LLM that writes the summaries. Each node's `summary_intent` and each chunk of its code are embedded once per
(text, model, dims) and the vectors live in the digest database (`node_embeddings`), so switching the model
or the vector size only re-embeds; it never re-runs the summaries.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from array import array
from collections.abc import Sequence
from operator import mul
from typing import Any, Protocol

from hascd.storage_db import DigestDatabase, embedding_text_hash

DEFAULT_EMBED_URL = "http://127.0.0.1:11434/api/embed"
# Small (639MB), 32K context, and supports user-defined output dimensions in Ollama.
DEFAULT_EMBED_MODEL = "qwen3-embedding:0.6b"
DEFAULT_EMBED_TIMEOUT = 120
# Deterministic offline embedder used with --mock-llm and in tests.
MOCK_EMBED_MODEL = "hascd-mock-embed"
MOCK_EMBED_DIMS = 64
EMBED_BATCH_SIZE = 32
# Code is embedded in line-aligned chunks of this many characters (~500-700 tokens), small enough for
# embedding models with a 2K-token context; a block scores its best-matching chunk.
CODE_CHUNK_CHARS = 2000
# Reciprocal rank fusion constant (the usual value from the RRF paper).
RRF_K = 60


class EmbeddingError(RuntimeError):
    """Raised when the embedding model cannot produce usable vectors."""


class EmbeddingClient(Protocol):
    model_name: str
    # Requested vector size; 0 means the model's native size.
    dims: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class OllamaEmbeddingClient:
    """Client for Ollama's native `/api/embed` endpoint (batch input, optional output `dimensions`)."""

    def __init__(
        self,
        model_name: str,
        dims: int = 0,
        url: str | None = None,
        timeout: int = DEFAULT_EMBED_TIMEOUT,
    ) -> None:
        self.model_name = model_name
        self.dims = dims
        self.url = url or os.environ.get("HASCD_EMBED_URL") or DEFAULT_EMBED_URL
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        payload: dict[str, Any] = {"model": self.model_name, "input": list(texts)}
        if self.dims:
            payload["dimensions"] = self.dims
        host = (urllib.parse.urlparse(self.url).hostname or "").lower()
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.build_opener()
        )
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener.open(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            detail = err.read().decode("utf-8", "replace").strip()
            raise EmbeddingError(
                f"{self.url} rejected model '{self.model_name}' (HTTP {err.code}: {detail or err.reason}). "
                f"If it is not installed, run `ollama pull {self.model_name}`."
            ) from err
        except (OSError, json.JSONDecodeError) as err:
            raise EmbeddingError(f"cannot reach embedding endpoint {self.url}: {err}") from err
        vectors = data.get("embeddings") if isinstance(data, dict) else None
        if not isinstance(vectors, list) or len(vectors) != len(texts):
            raise EmbeddingError(f"embedding endpoint returned {type(vectors).__name__} for {len(texts)} input(s)")
        return [[float(x) for x in v] for v in vectors]


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


class HashEmbeddingClient:
    """Deterministic bag-of-words embedder: texts that share words get similar vectors. Offline and test use."""

    def __init__(self, dims: int = MOCK_EMBED_DIMS) -> None:
        self.model_name = MOCK_EMBED_MODEL
        self.dims = dims or MOCK_EMBED_DIMS

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dims
            for tok in _TOKEN_RE.findall(text.lower()):
                digest = hashlib.sha256(tok.encode("utf-8")).digest()
                vec[int.from_bytes(digest[:4], "big") % self.dims] += 1.0 if digest[4] & 1 else -1.0
            out.append(vec)
        return out


def build_embedding_client(model: str, dims: int = 0, url: str | None = None) -> EmbeddingClient:
    if model == MOCK_EMBED_MODEL:
        return HashEmbeddingClient(dims)
    return OllamaEmbeddingClient(model, dims=dims, url=url)


def pack_vector(vec: Sequence[float]) -> bytes:
    """L2-normalize and pack as float32, so cosine similarity becomes a plain dot product."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        raise EmbeddingError("embedding model returned an all-zero vector")
    return array("f", (x / norm for x in vec)).tobytes()


def unpack_vector(blob: bytes) -> array[float]:
    vec = array("f")
    vec.frombytes(blob)
    return vec


def code_chunks(code: str, max_chars: int = CODE_CHUNK_CHARS) -> list[str]:
    """Split a block's code into line-aligned chunks of at most max_chars (longer single lines are cut).

    Chunking instead of truncating keeps code at the end of a long block searchable, and keeps each input
    well inside small embedding models' context windows.
    """
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for line in code.splitlines():
        pieces = [line[i : i + max_chars] for i in range(0, len(line), max_chars)] or [""]
        for piece in pieces:
            if current and size + len(piece) + 1 > max_chars:
                chunks.append("\n".join(current))
                current, size = [], 0
            current.append(piece)
            size += len(piece) + 1
    if current:
        chunks.append("\n".join(current))
    return [c for c in chunks if c.strip()]


def node_embedding_texts(node: dict[str, Any]) -> list[tuple[str, str]]:
    """The (kind, text) inputs embedded for one node: its summary, then each chunk of its code."""
    texts: list[tuple[str, str]] = []
    if (node.get("summary_intent") or "").strip():
        texts.append(("summary", node["summary_intent"]))
    texts.extend(("code", chunk) for chunk in code_chunks(node.get("code_text") or ""))
    return texts


def embed_snapshots(
    db: DigestDatabase,
    client: EmbeddingClient,
    snapshot_ids: Sequence[int],
    batch_size: int = EMBED_BATCH_SIZE,
) -> int:
    """Embed every summary and code chunk in snapshot_ids that has no vector for (client model, dims) yet.

    Returns the number of new vectors. Vectors are keyed by the hash of the embedded text, so unchanged
    summaries and code in a re-digested file, or the same text in another file, are never embedded twice.
    """
    stored = db.stored_embedding_hashes(client.model_name, client.dims)
    pending: dict[str, str] = {}
    for node in db.embedding_sources(snapshot_ids):
        for _, text in node_embedding_texts(node):
            text_hash = embedding_text_hash(text)
            if text_hash not in stored:
                pending[text_hash] = text
    items = sorted(pending.items())
    expected_len: int | None = db.embedding_vector_length(client.model_name, client.dims)
    added = 0
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        vectors = client.embed([text for _, text in batch])
        rows: list[tuple[str, bytes]] = []
        for (text_hash, _), vec in zip(batch, vectors, strict=True):
            if client.dims and len(vec) != client.dims:
                raise EmbeddingError(
                    f"model '{client.model_name}' returned {len(vec)}-dimensional vectors, not the requested "
                    f"{client.dims}; it may not support custom dimensions"
                )
            if expected_len is None:
                expected_len = len(vec)
            elif len(vec) != expected_len:
                raise EmbeddingError(
                    f"model '{client.model_name}' returned {len(vec)}-dimensional vectors but the stored ones "
                    f"have {expected_len}; the model has probably changed. Delete the old vectors with "
                    "`hascd embed --model <another model> --prune`, then switch back"
                )
            rows.append((text_hash, pack_vector(vec)))
        db.save_embeddings(client.model_name, client.dims, rows)
        added += len(rows)
    return added


def embedding_coverage(db: DigestDatabase, model: str, dims: int, snapshot_ids: Sequence[int]) -> tuple[int, int]:
    """(nodes whose summary and code chunks all have a vector for (model, dims), nodes with anything to embed)."""
    stored = db.stored_embedding_hashes(model, dims)
    covered = total = 0
    for node in db.embedding_sources(snapshot_ids):
        hashes = [embedding_text_hash(text) for _, text in node_embedding_texts(node)]
        if hashes:
            total += 1
            covered += all(h in stored for h in hashes)
    return covered, total


def referenced_embedding_hashes(db: DigestDatabase) -> set[str]:
    """Hashes of every summary and code chunk any stored snapshot would embed (what --prune must keep)."""
    return {
        embedding_text_hash(text)
        for node in db.embedding_sources(db.all_snapshot_ids())
        for _, text in node_embedding_texts(node)
    }


def vector_search(
    db: DigestDatabase,
    client: EmbeddingClient,
    query: str,
    snapshot_ids: Sequence[int],
    limit: int,
) -> list[dict[str, Any]]:
    """Rank nodes in snapshot_ids by cosine similarity to the query (brute force over stored vectors).

    A node scores the best similarity among its summary and its code chunks; `match` says which one won.
    """
    if not query.strip():
        return []
    query_vec = unpack_vector(pack_vector(client.embed([query])[0]))
    vectors = db.load_embeddings(client.model_name, client.dims)
    best: dict[int, tuple[float, str]] = {}
    for node in db.embedding_sources(snapshot_ids):
        for kind, text in node_embedding_texts(node):
            blob = vectors.get(embedding_text_hash(text))
            if blob is None:
                continue
            vec = unpack_vector(blob)
            if len(vec) != len(query_vec):
                continue
            sim = sum(map(mul, query_vec, vec))
            uid = int(node["node_uid"])
            if uid not in best or sim > best[uid][0]:
                best[uid] = (sim, kind)
    rows = db.nodes_with_files(list(best))
    for uid, (sim, kind) in best.items():
        rows[uid].update(similarity=sim, match=kind)
    ranked = sorted(rows.values(), key=lambda r: (-r["similarity"], r["file_path"], r["level"], r["line_start"]))
    return ranked[:limit]


def reciprocal_rank_fusion(ranked_lists: Sequence[Sequence[dict[str, Any]]], limit: int, k: int = RRF_K) -> list[dict[str, Any]]:
    """Merge ranked hit lists by summing 1 / (k + rank); a node found by both searches rises to the top."""
    scores: dict[int, float] = {}
    rows: dict[int, dict[str, Any]] = {}
    for hits in ranked_lists:
        for rank, hit in enumerate(hits, start=1):
            uid = int(hit["node_uid"])
            scores[uid] = scores.get(uid, 0.0) + 1.0 / (k + rank)
            merged = rows.setdefault(uid, {})
            for key, value in hit.items():
                merged.setdefault(key, value)
    order = sorted(scores, key=lambda uid: (-scores[uid], rows[uid]["file_path"], rows[uid]["line_start"]))
    return [{**rows[uid], "rrf_score": scores[uid]} for uid in order[:limit]]
