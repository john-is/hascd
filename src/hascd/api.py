# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Query API for HASCD: functions over a digest database that return plain, JSON-ready dicts and never print.

The CLI renders these results as text, or prints them unchanged with --json. Problems the caller should see
are returned in each result's "warnings" list; failures raise HascdError, whose code is stable for scripts.
Results never contain code: they carry file paths and line ranges, so the caller reads the exact lines itself.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from hascd.digester_loop import DEFECT_LABELS
from hascd.embeddings import (
    EmbeddingError,
    build_embedding_client,
    embed_snapshots,
    embedding_coverage,
    reciprocal_rank_fusion,
    referenced_embedding_hashes,
    vector_search,
)
from hascd.language_profiles import get_parser_and_profile
from hascd.storage_db import AmbiguousFileError, DigestDatabase
from hascd.symbol_indexer import extract_file_symbols

# Bump when a field is removed or changes meaning; adding fields does not need a bump.
SCHEMA_VERSION = 1

SEARCH_MODES = ("hybrid", "fts", "vector")
# Each search fetches this many times `limit` candidates per method before fusing them.
HYBRID_CANDIDATE_FACTOR = 4


class HascdError(Exception):
    """A failure reported to the caller. code is stable (for scripts and agents); message is for people."""

    def __init__(self, code: str, message: str, *, exit_code: int = 1, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.exit_code = exit_code
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **self.details}


# ---------------------------------------------------------------------------------------------------------
# Shared shapes
# ---------------------------------------------------------------------------------------------------------


def quality_warning(flags: str | None) -> str:
    """One-line warning for a summary whose defects survived the corrective retry ("" when it has none)."""
    keys = _flag_keys(flags)
    if not keys:
        return ""
    return "Unreliable summary: " + "; ".join(DEFECT_LABELS.get(k, k) for k in keys) + "."


def _flag_keys(flags: str | None) -> list[str]:
    return [f for f in (flags or "").split(",") if f]


def quality_info(flags: str | None) -> dict[str, Any]:
    keys = _flag_keys(flags)
    return {"unreliable": bool(keys), "quality_flags": keys, "quality_warning": quality_warning(flags) or None}


def node_info(node: dict[str, Any]) -> dict[str, Any]:
    """The fields of a stored node that every result shows."""
    return {
        "block_id": node["block_id"],
        "level": int(node["level"]),
        "is_root": bool(node.get("is_root")),
        "line_start": int(node["line_start"]),
        "line_end": int(node["line_end"]),
        "summary": node["summary_intent"],
        "last_modified_commit": node.get("last_modified_commit"),
        "last_modified_time": node.get("last_modified_time"),
        **quality_info(node.get("quality_flags")),
    }


def snapshot_info(snap: dict[str, Any]) -> dict[str, Any]:
    return {
        "snapshot_id": int(snap["snapshot_id"]),
        "file_path": snap["file_path"],
        "language": snap.get("language"),
        "git_commit_hash": snap.get("git_commit_hash"),
        "git_is_dirty": bool(snap.get("git_is_dirty")),
        "stale": bool(snap.get("is_stale")),
    }


def open_database(db_path: str) -> DigestDatabase:
    """Open an existing digest database; never creates one."""
    if not Path(db_path).is_file():
        raise HascdError(
            "no_database", f"No digest database found at '{db_path}'. Run `hascd digest <path>` first.", db=db_path
        )
    return DigestDatabase(db_path)


def resolve_snapshot(db: DigestDatabase, file_arg: str, warnings: list[str]) -> dict[str, Any]:
    """The latest snapshot of a digested file; appends a warning when the file changed since it was digested."""
    try:
        snap = db.resolve_snapshot_for_file(file_arg)
    except AmbiguousFileError as err:
        raise HascdError(
            "ambiguous_file",
            f"'{err.query}' matches multiple digested files; pass a longer path.",
            file=err.query,
            candidates=list(err.candidates),
        ) from err
    if not snap:
        raise HascdError(
            "not_digested", f"No snapshot found for '{file_arg}'. Run `hascd digest {file_arg}` first.", file=file_arg
        )
    if snap.get("is_stale"):
        warnings.append(
            f"'{file_arg}' has changed since it was digested (snapshot #{snap['snapshot_id']}); "
            f"line numbers and summaries may not match the file. Run `hascd digest {file_arg}` to refresh."
        )
    return snap


def _result(command: str, warnings: list[str], **fields: Any) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "command": command, **fields, "warnings": warnings}


# ---------------------------------------------------------------------------------------------------------
# Queries
# ---------------------------------------------------------------------------------------------------------


def overview(db: DigestDatabase, file: str | None = None) -> dict[str, Any]:
    """Without file: every digested file with its root summary. With file: its root and next-level blocks."""
    warnings: list[str] = []
    if not file:
        files = [
            {
                "file_path": s["file_path"],
                "language": s["language"],
                "max_level": s["max_level"],
                "node_count": s["node_count"],
                "git_commit_hash": s["git_commit_hash"],
                "root_summary": (s["root_summary"] or "").strip() or None,
                **quality_info(s.get("root_quality_flags")),
            }
            for s in db.list_latest_snapshots()
        ]
        return _result("overview", warnings, files=files)

    snap = resolve_snapshot(db, file, warnings)
    snap_id = int(snap["snapshot_id"])
    max_level = db.get_max_level(snap_id)
    root = db.get_root_summary(snap_id)
    drill_level = max(1, max_level - 1)
    return _result(
        "overview",
        warnings,
        file=snapshot_info(snap),
        max_level=max_level,
        root=node_info(root) if root else None,
        complete=root is not None,
        breakdown_level=drill_level,
        blocks=[node_info(n) for n in db.get_nodes_by_level(snap_id, drill_level)],
    )


DETAIL_COLUMNS = (
    ("preconditions", "preconditions_json"),
    ("inputs_and_state_reads", "inputs_reads_json"),
    ("mutations_and_side_effects", "mutations_effects_json"),
    ("cross_references", "cross_refs_json"),
)


def inspect(db: DigestDatabase, file: str, block_id: str) -> dict[str, Any]:
    """One block with its structured details and its direct children."""
    warnings: list[str] = []
    snap = resolve_snapshot(db, file, warnings)
    snap_id = int(snap["snapshot_id"])
    node = db.get_node(snap_id, block_id)
    if not node:
        raise HascdError(
            "block_not_found",
            f"Block '{block_id}' not found in snapshot #{snap_id} ({snap['file_path']}).",
            file=snap["file_path"],
            block_id=block_id,
        )
    block = node_info(node)
    for key, col in DETAIL_COLUMNS:
        block[key] = json.loads(node[col] or "[]")
    children = [node_info(c) for c in db.get_children(snap_id, node["block_id"])]
    return _result("inspect", warnings, file=snapshot_info(snap), block=block, children=children)


def line(db: DigestDatabase, file: str, line_number: int) -> dict[str, Any]:
    """The chain of blocks containing a line, from Level 1 up to the root."""
    warnings: list[str] = []
    snap = resolve_snapshot(db, file, warnings)
    snap_id = int(snap["snapshot_id"])
    chain = db.find_nodes_by_line(snap_id, line_number)
    if not chain:
        root = db.get_root_summary(snap_id)
        covered = f" (the digest covers lines {root['line_start']}-{root['line_end']})" if root else ""
        raise HascdError(
            "line_not_covered",
            f"No digested blocks cover line {line_number} in '{snap['file_path']}'{covered}.",
            file=snap["file_path"],
            line=line_number,
            covered_lines=[root["line_start"], root["line_end"]] if root else None,
        )

    # Explain chains that look incomplete or duplicated.
    notes: list[str] = []
    if chain[0]["level"] > 1:
        notes.append(
            f"no Level 1 block contains line {line_number}; it is outside every code block "
            f"(e.g. a blank line, comment, or file header), so only the enclosing levels are shown."
        )
    by_level: dict[int, list[str]] = {}
    for n in chain:
        by_level.setdefault(int(n["level"]), []).append(n["block_id"])
    for level, ids in sorted(by_level.items()):
        if len(ids) > 1:
            notes.append(
                f"line {line_number} is shared by {len(ids)} Level {level} blocks ({', '.join(ids)}): "
                f"one block ends and the next begins on this line."
            )
    return _result(
        "line", warnings, file=snapshot_info(snap), line=line_number, chain=[node_info(n) for n in chain], notes=notes
    )


def _vector_hits(
    db: DigestDatabase, query: str, snapshot_ids: list[int], limit: int, embed_url: str | None, warnings: list[str]
) -> tuple[list[dict[str, Any]], str]:
    """Vector hits with the database's embedding model, or ([], reason) when vector search is unavailable."""
    settings = db.get_embedding_settings()
    if settings is None:
        return [], "this database has no embeddings yet; run `hascd embed` to create them"
    model, dims = settings
    embedder = build_embedding_client(model, dims, url=embed_url)
    try:
        hits = vector_search(db, embedder, query, snapshot_ids, limit)
    except EmbeddingError as err:
        return [], str(err)
    embedded, total = embedding_coverage(db, model, dims, snapshot_ids)
    if embedded < total:
        warnings.append(
            f"{total - embedded} of {total} blocks are not fully embedded with {model} yet, so vector "
            "search may miss them; run `hascd embed`."
        )
    return hits, ""


def search(
    db: DigestDatabase,
    query: str,
    *,
    file: str | None = None,
    limit: int = 8,
    mode: str = "hybrid",
    embed_url: str | None = None,
) -> dict[str, Any]:
    """Search summaries, state reads, mutations and cross-references (full text, vectors, or both fused).

    mode in the result is the mode actually used: hybrid falls back to fts (with a warning) when vector search
    is unavailable.
    """
    if mode not in SEARCH_MODES:
        raise HascdError("bad_argument", f"Unknown search mode {mode!r}; use one of {', '.join(SEARCH_MODES)}.", exit_code=2)
    warnings: list[str] = []
    snap_id: int | None = None
    file_info = None
    if file:
        snap = resolve_snapshot(db, file, warnings)
        snap_id = int(snap["snapshot_id"])
        file_info = snapshot_info(snap)

    used = mode
    pool = limit if mode == "fts" else limit * HYBRID_CANDIDATE_FACTOR
    fts_hits = [] if mode == "vector" else db.search_global_fts(query, snapshot_id=snap_id, limit=pool)
    vec_hits: list[dict[str, Any]] = []
    if mode != "fts":
        snapshot_ids = [snap_id] if snap_id is not None else db.preferred_snapshot_ids()
        vec_hits, problem = _vector_hits(db, query, snapshot_ids, pool, embed_url, warnings)
        if problem and mode == "vector":
            raise HascdError("vector_unavailable", f"vector search unavailable: {problem}")
        if problem:
            warnings.append(f"vector search unavailable ({problem}); showing full-text matches only.")
            used = "fts"

    if used == "hybrid":
        hits = reciprocal_rank_fusion([fts_hits, vec_hits], limit=limit)
    else:
        hits = (fts_hits or vec_hits)[:limit]

    fts_uids = {int(h["node_uid"]) for h in fts_hits}
    results = [
        {
            "file_path": h["file_path"],
            **node_info(h),
            "text_match": int(h["node_uid"]) in fts_uids,
            "vector_match": h.get("match", "summary") if "similarity" in h else None,
            "similarity": round(float(h["similarity"]), 4) if "similarity" in h else None,
        }
        for h in hits
    ]
    return _result(
        "search", warnings, query=query, requested_mode=mode, mode=used, limit=limit, file=file_info, hits=results
    )


def symbols(
    db: DigestDatabase | None, file: str, *, symbol_type: str | None = None, lang: str | None = None
) -> dict[str, Any]:
    """Static symbols of a file: from its digest when current, else extracted from the file on the fly.

    db may be None (no database yet). lang forces on-the-fly extraction with that language profile.
    """
    syms: list[dict[str, Any]] = []
    source = file
    from_digest = False
    path = Path(file)
    if db is not None and not lang:
        try:
            snap = db.resolve_snapshot_for_file(file)
        except AmbiguousFileError as err:
            if not path.is_file():
                raise HascdError(
                    "ambiguous_file",
                    f"'{err.query}' matches multiple digested files; pass a longer path.",
                    file=err.query,
                    candidates=list(err.candidates),
                ) from err
            snap = None  # The local file exists: extract from it directly below.
        # Ignore the stored snapshot when the file on disk has changed since it was digested.
        if snap and not snap.get("is_stale"):
            source = snap["file_path"]
            syms = db.get_file_symbols(int(snap["snapshot_id"]), symbol_type=symbol_type)
            from_digest = bool(syms)

    if not syms:
        if not path.is_file():
            raise HascdError("file_not_found", f"Target file not found: {file}", file=file)
        raw = path.read_bytes()
        try:
            parser, profile = get_parser_and_profile(str(path), override_lang=lang)
        except ValueError as err:
            raise HascdError("unsupported_language", str(err), file=file) from err
        syms = extract_file_symbols(raw, parser.parse(raw).root_node, profile)
        if symbol_type:
            syms = [s for s in syms if s["symbol_type"] == symbol_type]

    return _result(
        "symbols",
        [],
        file_path=source,
        from_digest=from_digest,
        symbol_type=symbol_type,
        symbols=[
            {
                "symbol_type": s["symbol_type"],
                "symbol_name": s["symbol_name"],
                "line_start": s.get("line_start"),
                "line_end": s.get("line_end"),
            }
            for s in syms
        ],
    )


# ---------------------------------------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------------------------------------


def embed(
    db: DigestDatabase,
    *,
    model: str | None,
    dims: int | None,
    default_model: str,
    default_dims: int,
    prune: bool = False,
    embed_url: str | None = None,
) -> dict[str, Any]:
    """Embed every digested summary that lacks a vector; a new model or size switches search to it.

    default_model/default_dims: used when the database has no embedding settings yet. KeyboardInterrupt is
    left to the caller; vectors finished before it are saved.
    """
    if dims is not None and dims < 0:
        raise HascdError("bad_argument", "--dims must be 0 (model default) or positive.", exit_code=2)
    current = db.get_embedding_settings()
    base_model, base_dims = current or (default_model, default_dims)
    use_model = model or base_model
    if dims is not None:
        use_dims = dims
    else:
        use_dims = base_dims if use_model == base_model else 0
    embedder = build_embedding_client(use_model, use_dims, url=embed_url)
    snapshot_ids = db.preferred_snapshot_ids()
    try:
        added = embed_snapshots(db, embedder, snapshot_ids)
    except EmbeddingError as err:
        kept = f" Search keeps using {current[0]}." if current else ""
        raise HascdError(
            "embedding_failed", f"embedding failed: {err}\nVectors finished so far are saved.{kept}"
        ) from err
    new_settings = (embedder.model_name, embedder.dims)
    db.set_embedding_settings(*new_settings)
    embedded, total = embedding_coverage(db, *new_settings, snapshot_ids)
    pruned = db.prune_embeddings(*new_settings, referenced_embedding_hashes(db)) if prune else None
    return _result(
        "embed",
        [],
        added=added,
        model=embedder.model_name,
        dims=embedder.dims,
        embedded=embedded,
        total=total,
        previous={"model": current[0], "dims": current[1]} if current and current != new_settings else None,
        pruned=pruned,
    )
