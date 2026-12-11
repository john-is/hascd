# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint, query subcommands, execution reporter, and Markdown hierarchy exporter for HASCD."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from hascd import __version__
from hascd.digester_loop import (
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_URL,
    DEFECT_LABELS,
    LLMClient,
    MockLLMClient,
    OpenAILLMClient,
    StaticOnlyLLMClient,
)
from hascd.embeddings import (
    DEFAULT_EMBED_MODEL,
    DEFAULT_EMBED_URL,
    MOCK_EMBED_MODEL,
    EmbeddingClient,
    EmbeddingError,
    build_embedding_client,
    embed_snapshots,
    embedding_coverage,
    reciprocal_rank_fusion,
    referenced_embedding_hashes,
    vector_search,
)
from hascd.incremental_sync import (
    NoCodeToDigestError,
    run_pipeline_with_incremental_cache,
)
from hascd.language_profiles import PROFILES, get_parser_and_profile, is_supported_file
from hascd.storage_db import AmbiguousFileError, DigestDatabase
from hascd.symbol_indexer import extract_file_symbols

DEFAULT_DB_PATH = ".generated/hascd/code_digests.sqlite"
SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".generated", "dist", "build", ".pytest_cache"}
DB_HELP = "Path to SQLite database"
FILE_HELP = "Target file path"
# Directory digests skip files shorter than this unless --min-lines says otherwise.
DEFAULT_DIR_MIN_LINES = 300
SUBCOMMANDS = {"digest", "overview", "inspect", "line", "search", "symbols", "embed"}
EMBED_URL_HELP = f"Ollama /api/embed URL (default: $HASCD_EMBED_URL or {DEFAULT_EMBED_URL})"
# Each search fetches this many times --limit candidates per method before fusing them.
HYBRID_CANDIDATE_FACTOR = 4


def _resolve_default_db() -> str:
    return os.environ.get("HASCD_DB") or DEFAULT_DB_PATH


def _print_ambiguous(err: AmbiguousFileError) -> None:
    print(f"Error: '{err.query}' matches multiple digested files; pass a longer path:", file=sys.stderr)
    for cand in err.candidates:
        print(f"  - {cand}", file=sys.stderr)


def _resolve_snapshot_or_report(db: DigestDatabase, file_arg: str) -> dict[str, Any] | None:
    """Resolve a snapshot for a CLI file argument, printing an error to stderr when none (or several) match."""
    try:
        snap = db.resolve_snapshot_for_file(file_arg)
    except AmbiguousFileError as err:
        _print_ambiguous(err)
        return None
    if not snap:
        print(f"No snapshot found for '{file_arg}'. Run `hascd digest {file_arg}` first.", file=sys.stderr)
    elif snap.get("is_stale"):
        print(
            f"Warning: '{file_arg}' has changed since it was digested (snapshot #{snap['snapshot_id']}); "
            f"line numbers and summaries may not match the file. Run `hascd digest {file_arg}` to refresh.",
            file=sys.stderr,
        )
    return snap


def _quality_warning(flags: str | None) -> str:
    """One-line warning for a summary whose defects survived the corrective retry ("" when it has none)."""
    keys = [f for f in (flags or "").split(",") if f]
    if not keys:
        return ""
    return "Unreliable summary: " + "; ".join(DEFECT_LABELS.get(k, k) for k in keys) + "."


def export_markdown_report(db: DigestDatabase, snapshot_id: int, output_path: str) -> None:
    """Export human-readable Markdown hierarchy report from SQLite."""
    snap = db.conn.execute("SELECT * FROM file_snapshots WHERE snapshot_id = ?", (snapshot_id,)).fetchone()
    if not snap:
        return

    all_nodes = db.get_all_nodes(snapshot_id)
    root = db.get_root_summary(snapshot_id)

    lines: list[str] = [
        f"# HASCD Code Digest: `{snap['file_path']}`\n",
        f"- **Language**: `{snap['language']}`",
        f"- **File SHA-256**: `{snap['file_sha256']}`",
        f"- **Git Commit**: `{snap['git_commit_hash']}` (`{snap['git_commit_time']}`)",
        f"- **Git Dirty**: `{'Yes' if snap['git_is_dirty'] else 'Clean'}`",
        f"- **Digested At**: `{snap['digested_at']}`\n",
    ]

    if root:
        lines.append("## Root Business Objective\n")
        lines.append(f"> {root['summary_intent']}\n")
        if warning := _quality_warning(root.get("quality_flags")):
            lines.append(f"> **Warning**: {warning}\n")

    lines.append("## Hierarchical Node Tree\n")

    levels = sorted({n["level"] for n in all_nodes}, reverse=True)
    for lvl in levels:
        lines.append(f"### Level {lvl}\n")
        lvl_nodes = [n for n in all_nodes if n["level"] == lvl]
        for node in lvl_nodes:
            is_r = " **(ROOT)**" if node["is_root"] else ""
            lines.append(f"#### `{node['block_id']}` [Lines {node['line_start']}-{node['line_end']}]{is_r}")
            lines.append(f"- **Summary**: {node['summary_intent']}")
            if warning := _quality_warning(node.get("quality_flags")):
                lines.append(f"- **Warning**: {warning}")

            preconds = json.loads(node["preconditions_json"])
            if preconds:
                lines.append(f"- **Preconditions**: {', '.join(preconds)}")

            reads = json.loads(node["inputs_reads_json"])
            if reads:
                lines.append(f"- **Reads / Inputs**: {', '.join(reads)}")

            muts = json.loads(node["mutations_effects_json"])
            if muts:
                lines.append(f"- **Mutations / Effects**: {', '.join(muts)}")

            refs = json.loads(node["cross_refs_json"])
            if refs:
                lines.append(f"- **Cross-References**: {', '.join(refs)}")

            children = db.get_children(snapshot_id, node["block_id"])
            if children:
                child_ids = [c["block_id"] for c in children]
                lines.append(f"- **Child Blocks**: {', '.join(child_ids)}")

            lines.append("")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")


def _build_llm_client(args: argparse.Namespace) -> LLMClient:
    if getattr(args, "mock_llm", False):
        return MockLLMClient()
    if getattr(args, "static_only", False):
        return StaticOnlyLLMClient()
    if getattr(args, "ollama", False):
        url = args.llm_url or os.environ.get("HASCD_LLM_URL") or DEFAULT_OLLAMA_URL
        model = args.llm_model or os.environ.get("HASCD_LLM_MODEL") or DEFAULT_OLLAMA_MODEL
        return OpenAILLMClient(base_url=url, model_name=model, timeout=_llm_timeout(args))
    url = args.llm_url or os.environ.get("HASCD_LLM_URL") or DEFAULT_OPENAI_URL
    model = args.llm_model or os.environ.get("HASCD_LLM_MODEL") or DEFAULT_LLM_MODEL
    return OpenAILLMClient(base_url=url, model_name=model, timeout=_llm_timeout(args))


def _llm_timeout(args: argparse.Namespace) -> int:
    value = getattr(args, "llm_timeout", None) or os.environ.get("HASCD_LLM_TIMEOUT") or DEFAULT_LLM_TIMEOUT
    timeout = int(value)
    if timeout <= 0:
        raise ValueError(f"LLM timeout must be a positive number of seconds, got {timeout}")
    return timeout


def _discover_target_files(target: Path, min_lines: int, override_lang: str | None) -> list[Path]:
    if target.is_file():
        return [target]
    if not target.is_dir():
        raise FileNotFoundError(f"Target path not found: {target}")

    found: list[Path] = []
    for root, dirs, files in os.walk(target):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("."))
        for fname in sorted(files):
            fpath = Path(root) / fname
            if not (override_lang or is_supported_file(str(fpath))):
                continue
            try:
                line_cnt = fpath.read_bytes().count(b"\n") + 1
            except OSError:
                continue
            if line_cnt >= min_lines:
                found.append(fpath)
    return found


def _print_single_digest_report(file_path: str, telemetry: dict[str, Any]) -> None:
    prov = telemetry["provenance"]
    print("=" * 70)
    print(" HASCD Code Digestion Report")
    print("=" * 70)
    print(f"File Path        : {file_path}")
    print(f"Language         : {telemetry['language']}")
    print(f"File SHA-256     : {prov['file_sha256']}")
    print(f"Git Commit Hash  : {prov['git_commit_hash']}")
    print(f"Commit Time      : {prov['git_commit_time']}")
    print(f"Git Dirty Flag   : {prov['git_is_dirty']}")
    print("-" * 70)
    print(f"Level 1 Cache    : {telemetry['l1_hits']} hits, {telemetry['l1_misses']} LLM calls")
    print(f"Higher Levels    : {telemetry['higher_hits']} hits, {telemetry['higher_misses']} LLM calls")
    print(
        f"Summary Retries  : {telemetry.get('summary_retries', 0)} (defective summaries regenerated); "
        f"{telemetry.get('unreliable_summaries', 0)} still unreliable"
    )
    print(f"Max Hierarchy    : Level {telemetry['max_level']}")
    print("-" * 70)
    print("Root Intent Summary:")
    print(f"  {telemetry['root_summary']}")
    print("=" * 70)


def _configured_embedding() -> tuple[str, int]:
    """Embedding model and size for a database that has none recorded yet (env, else the defaults)."""
    model = os.environ.get("HASCD_EMBED_MODEL") or DEFAULT_EMBED_MODEL
    dims = int(os.environ.get("HASCD_EMBED_DIMS") or 0)
    if dims < 0:
        raise ValueError(f"embedding dimensions must be 0 (model default) or positive, got {dims}")
    return model, dims


def _digest_embedder(args: argparse.Namespace, db: DigestDatabase) -> EmbeddingClient | None:
    """Embedder for the vectors written after each digested file; None when embedding is off for this run.

    The database's recorded model wins over the environment so one database never mixes models;
    `hascd embed --model` is the way to switch.
    """
    if args.no_embed or args.static_only:
        return None
    settings = db.get_embedding_settings()
    if settings is not None:
        model, dims = settings
    elif args.mock_llm:
        model, dims = MOCK_EMBED_MODEL, 0
    else:
        model, dims = _configured_embedding()
    return build_embedding_client(model, dims, url=args.embed_url)


def _embed_digested_file(db: DigestDatabase, embedder: EmbeddingClient, snapshot_id: int) -> bool:
    """Embed one digested file's summaries. Returns False (after a warning) when the embedder failed."""
    try:
        added = embed_snapshots(db, embedder, [snapshot_id])
    except EmbeddingError as err:
        print(
            f"Warning: summaries were saved but not embedded: {err}\n"
            "Vector search skips them until you run `hascd embed`. Embedding is off for the rest of this run.",
            file=sys.stderr,
        )
        return False
    if db.get_embedding_settings() is None:
        db.set_embedding_settings(embedder.model_name, embedder.dims)
    size = f", {embedder.dims} dims" if embedder.dims else ""
    print(f"Embeddings       : {added} new vector(s) ({embedder.model_name}{size})")
    return True


def _cmd_digest(args: argparse.Namespace) -> int:
    target_str = args.path or args.file
    if not target_str:
        print("Error: specify a target file or directory path (e.g. `hascd digest <path>`).", file=sys.stderr)
        return 2

    target_path = Path(target_str)
    if not target_path.exists():
        print(f"Error: target path not found: {target_str}", file=sys.stderr)
        return 1

    if args.min_lines is not None:
        eff_min_lines = args.min_lines
    elif target_path.is_dir():
        eff_min_lines = DEFAULT_DIR_MIN_LINES
    else:
        eff_min_lines = 0
    files = _discover_target_files(target_path, min_lines=eff_min_lines, override_lang=args.lang)
    if not files:
        print(f"No qualifying source files (>= {eff_min_lines} lines) found under: {target_str}")
        return 0

    db = DigestDatabase(args.db)
    client = _build_llm_client(args)
    embedder = _digest_embedder(args, db)
    failures: list[tuple[Path, BaseException]] = []
    skipped: list[Path] = []
    digested = 0
    not_attempted = 0
    resume_hint = "Every block finished so far is saved; rerun the same command to resume."
    try:
        for idx, fpath in enumerate(files):
            try:
                telemetry = run_pipeline_with_incremental_cache(
                    file_path=str(fpath),
                    db=db,
                    llm_client=client,
                    domain_hint=args.hint,
                    max_active_tokens=args.max_active_tokens,
                    force=args.force,
                    override_lang=args.lang,
                )
            except KeyboardInterrupt:
                print(f"\nInterrupted while digesting {fpath}. {resume_hint}", file=sys.stderr)
                return 130
            except NoCodeToDigestError:
                if not target_path.is_dir():
                    print(f"Error: no code to digest in {fpath} (only comments or blank lines).", file=sys.stderr)
                    return 1
                # Found by a directory walk: nothing to summarize is not a failure.
                skipped.append(fpath)
                print(f"Skipped {fpath}: no code to digest (only comments or blank lines).", file=sys.stderr)
                continue
            except Exception as exc:  # noqa: BLE001 - one bad file must not abort a directory digest
                failures.append((fpath, exc))
                print(f"Error digesting {fpath}: {type(exc).__name__}: {exc}", file=sys.stderr)
                if args.fail_fast:
                    not_attempted = len(files) - idx - 1
                    if not_attempted:
                        print(f"Stopping (--fail-fast); {not_attempted} file(s) not attempted.", file=sys.stderr)
                    break
                continue
            digested += 1
            _print_single_digest_report(str(fpath), telemetry)
            try:
                if embedder is not None and not _embed_digested_file(db, embedder, telemetry["snapshot_id"]):
                    embedder = None
            except KeyboardInterrupt:
                print(f"\nInterrupted while embedding {fpath}. Run `hascd embed` to finish.", file=sys.stderr)
                return 130
            if args.export_md and len(files) == 1:
                export_markdown_report(db, telemetry["snapshot_id"], args.export_md)
                print(f"Exported Markdown report to: {args.export_md}")
    finally:
        db.close()

    if len(files) > 1 and (failures or skipped):
        parts = [f"{len(failures)} failed"] if failures else []
        if skipped:
            parts.append(f"{len(skipped)} skipped (no code)")
        if not_attempted:
            parts.append(f"{not_attempted} not attempted")
        print(f"\nDigested {digested} of {len(files)} file(s); {', '.join(parts)}.", file=sys.stderr)
        for failed_path, err in failures:
            print(f"  - {failed_path}: {type(err).__name__}: {err}", file=sys.stderr)
    if failures:
        # ValueErrors are input problems (unknown language, unparseable content) that recur on every run;
        # anything else (LLM server down, invalid responses after retries) is worth retrying.
        if any(not isinstance(err, ValueError) for _, err in failures):
            print(f"{resume_hint} Fix the cause first (e.g. start the LLM server).", file=sys.stderr)
        return 1
    return 0


def _cmd_overview(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.db):
        print(f"No digest database found at '{args.db}'. Run `hascd digest <path>` first.", file=sys.stderr)
        return 1

    db = DigestDatabase(args.db)
    try:
        if not args.file:
            snaps = db.list_latest_snapshots()
            if not snaps:
                print("No digested file snapshots found in database.")
                return 0
            print(f"Digested Files ({len(snaps)}):")
            for s in snaps:
                summary = (s["root_summary"] or "").strip()
                print(
                    f"- {s['file_path']} [{s['language']}] "
                    f"(Max Level: L{s['max_level']}, Nodes: {s['node_count']}, Commit: {str(s['git_commit_hash'])[:10]})"
                )
                if summary:
                    print(f"    Root: {summary}")
                if warning := _quality_warning(s.get("root_quality_flags")):
                    print(f"    [!] {warning}")
            return 0

        snap = _resolve_snapshot_or_report(db, args.file)
        if not snap:
            return 1

        snap_id = int(snap["snapshot_id"])
        max_lvl = db.get_max_level(snap_id)
        root = db.get_root_summary(snap_id)

        print(f"File       : {snap['file_path']} [{snap['language']}]")
        print(f"Snapshot   : #{snap_id} | Commit: {snap['git_commit_hash']} (Dirty: {snap['git_is_dirty']})")
        print(f"Max Level  : L{max_lvl}")
        if root:
            print(f"Root [{root['block_id']} L{root['line_start']}-L{root['line_end']}]: {root['summary_intent']}")
            if warning := _quality_warning(root.get("quality_flags")):
                print(f"  [!] {warning}")
        else:
            print("Root       : (incomplete digest; no root node - rerun `hascd digest` to finish it)")

        drill_lvl = max(1, max_lvl - 1)
        lvl_nodes = db.get_nodes_by_level(snap_id, drill_lvl)
        print(f"\nLevel {drill_lvl} Breakdown ({len(lvl_nodes)} blocks):")
        for n in lvl_nodes:
            print(f"  - {n['block_id']} [L{n['line_start']}-L{n['line_end']}]: {n['summary_intent']}")
            if warning := _quality_warning(n.get("quality_flags")):
                print(f"      [!] {warning}")
        return 0
    finally:
        db.close()


def _cmd_inspect(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.db):
        print(f"No digest database found at '{args.db}'.", file=sys.stderr)
        return 1

    db = DigestDatabase(args.db)
    try:
        snap = _resolve_snapshot_or_report(db, args.file)
        if not snap:
            return 1

        snap_id = int(snap["snapshot_id"])
        node = db.get_node(snap_id, args.block_id)
        if not node:
            print(f"Block '{args.block_id}' not found in snapshot #{snap_id} ({snap['file_path']}).", file=sys.stderr)
            return 1

        is_r = " (ROOT)" if node["is_root"] else ""
        print(f"Block         : {node['block_id']} (Level {node['level']}){is_r}")
        print(f"File & Lines  : {snap['file_path']} [L{node['line_start']}-L{node['line_end']}]")
        print(f"Last Modified : {node['last_modified_commit']} ({node['last_modified_time']})")
        print(f"Summary       : {node['summary_intent']}")
        if warning := _quality_warning(node.get("quality_flags")):
            print(f"Quality       : {warning}")

        for label, col in (
            ("Preconditions", "preconditions_json"),
            ("Inputs/Reads ", "inputs_reads_json"),
            ("Mutations    ", "mutations_effects_json"),
            ("Cross-Refs   ", "cross_refs_json"),
        ):
            items = json.loads(node[col])
            if items:
                print(f"{label} : {', '.join(items)}")

        children = db.get_children(snap_id, node["block_id"])
        if children:
            print(f"\nDirect Children ({len(children)}):")
            for c in children:
                print(f"  - {c['block_id']} [L{c['line_start']}-L{c['line_end']}]: {c['summary_intent']}")
        return 0
    finally:
        db.close()


def _cmd_line(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.db):
        print(f"No digest database found at '{args.db}'.", file=sys.stderr)
        return 1

    db = DigestDatabase(args.db)
    try:
        snap = _resolve_snapshot_or_report(db, args.file)
        if not snap:
            return 1

        snap_id = int(snap["snapshot_id"])
        line_no = args.line_number
        chain = db.find_nodes_by_line(snap_id, line_no)
        if not chain:
            root = db.get_root_summary(snap_id)
            covered = f" (the digest covers lines {root['line_start']}-{root['line_end']})" if root else ""
            print(f"No digested blocks cover line {line_no} in '{snap['file_path']}'{covered}.", file=sys.stderr)
            return 1

        print(f"Semantic Lineage for {snap['file_path']}:{line_no}:")
        for n in chain:
            root_tag = " [ROOT]" if n["is_root"] else ""
            commit_short = str(n["last_modified_commit"] or "")[:10]
            print(
                f"  [Level {n['level']}]{root_tag} {n['block_id']} (L{n['line_start']}-L{n['line_end']}, commit {commit_short}): "
                f"{n['summary_intent']}"
            )
            if warning := _quality_warning(n.get("quality_flags")):
                print(f"      [!] {warning}")

        # Explain chains that look incomplete or duplicated.
        if chain[0]["level"] > 1:
            print(
                f"  Note: no Level 1 block contains line {line_no}; it is outside every code block "
                f"(e.g. a blank line, comment, or file header), so only the enclosing levels are shown."
            )
        by_level: dict[int, list[str]] = {}
        for n in chain:
            by_level.setdefault(int(n["level"]), []).append(n["block_id"])
        for level, ids in sorted(by_level.items()):
            if len(ids) > 1:
                print(
                    f"  Note: line {line_no} is shared by {len(ids)} Level {level} blocks ({', '.join(ids)}): "
                    f"one block ends and the next begins on this line."
                )
        return 0
    finally:
        db.close()


def _search_vectors(
    db: DigestDatabase, args: argparse.Namespace, snapshot_ids: list[int], limit: int
) -> tuple[list[dict[str, Any]], str]:
    """Vector hits for args.query with the database's embedding model, or ([], reason) when unavailable."""
    settings = db.get_embedding_settings()
    if settings is None:
        return [], "this database has no embeddings yet; run `hascd embed` to create them"
    model, dims = settings
    embedder = build_embedding_client(model, dims, url=args.embed_url)
    try:
        hits = vector_search(db, embedder, args.query, snapshot_ids, limit)
    except EmbeddingError as err:
        return [], str(err)
    embedded, total = embedding_coverage(db, model, dims, snapshot_ids)
    if embedded < total:
        print(
            f"Note: {total - embedded} of {total} blocks are not fully embedded with {model} yet, so vector "
            "search may miss them; run `hascd embed`.",
            file=sys.stderr,
        )
    return hits, ""


def _hit_source(hit: dict[str, Any], fts_uids: set[int]) -> str:
    parts = ["text"] if int(hit["node_uid"]) in fts_uids else []
    if "similarity" in hit:
        parts.append(f"{hit.get('match', 'summary')} {hit['similarity']:.2f}")
    return " + ".join(parts)


def _cmd_search(args: argparse.Namespace) -> int:
    if not os.path.isfile(args.db):
        print(f"No digest database found at '{args.db}'.", file=sys.stderr)
        return 1

    db = DigestDatabase(args.db)
    try:
        snap_id: int | None = None
        if args.file:
            snap = _resolve_snapshot_or_report(db, args.file)
            if not snap:
                return 1
            snap_id = int(snap["snapshot_id"])

        mode = args.mode
        pool = args.limit if mode == "fts" else args.limit * HYBRID_CANDIDATE_FACTOR
        fts_hits = [] if mode == "vector" else db.search_global_fts(args.query, snapshot_id=snap_id, limit=pool)
        vec_hits: list[dict[str, Any]] = []
        if mode != "fts":
            snapshot_ids = [snap_id] if snap_id is not None else db.preferred_snapshot_ids()
            vec_hits, problem = _search_vectors(db, args, snapshot_ids, pool)
            if problem and mode == "vector":
                print(f"Error: vector search unavailable: {problem}", file=sys.stderr)
                return 1
            if problem:
                print(f"Note: vector search unavailable ({problem}); showing full-text matches only.", file=sys.stderr)
                mode = "fts"

        if mode == "hybrid":
            hits = reciprocal_rank_fusion([fts_hits, vec_hits], limit=args.limit)
        else:
            hits = (fts_hits or vec_hits)[: args.limit]
        if not hits:
            print(f"No matches found for query: {args.query!r}")
            return 0

        fts_uids = {int(h["node_uid"]) for h in fts_hits}
        label = {"fts": "FTS5", "vector": "Vector", "hybrid": "Hybrid (FTS5 + vector)"}[mode]
        print(f"{label} Matches ({len(hits)}):")
        for h in hits:
            source = f" [{_hit_source(h, fts_uids)}]" if mode != "fts" else ""
            print(
                f"- {h['file_path']} :: {h['block_id']} (L{h['level']}, Lines {h['line_start']}-{h['line_end']})"
                f"{source}: {h['summary_intent']}"
            )
            if warning := _quality_warning(h.get("quality_flags")):
                print(f"    [!] {warning}")
        return 0
    finally:
        db.close()


def _cmd_embed(args: argparse.Namespace) -> int:
    """Embed every digested summary that lacks a vector; with --model/--dims, switch search to that model."""
    if not os.path.isfile(args.db):
        print(f"No digest database found at '{args.db}'.", file=sys.stderr)
        return 1
    if args.dims is not None and args.dims < 0:
        print("Error: --dims must be 0 (model default) or positive.", file=sys.stderr)
        return 2

    db = DigestDatabase(args.db)
    try:
        current = db.get_embedding_settings()
        default_model, default_dims = current or _configured_embedding()
        model = args.model or default_model
        if args.dims is not None:
            dims = args.dims
        else:
            dims = default_dims if model == default_model else 0
        embedder = build_embedding_client(model, dims, url=args.embed_url)
        snapshot_ids = db.preferred_snapshot_ids()
        try:
            added = embed_snapshots(db, embedder, snapshot_ids)
        except EmbeddingError as err:
            kept = f" Search keeps using {current[0]}." if current else ""
            print(f"Error: embedding failed: {err}\nVectors finished so far are saved.{kept}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nInterrupted. Vectors finished so far are saved; rerun to continue.", file=sys.stderr)
            return 130
        new_settings = (embedder.model_name, embedder.dims)
        db.set_embedding_settings(*new_settings)
        embedded, total = embedding_coverage(db, *new_settings, snapshot_ids)
        size = f"{embedder.dims} dims" if embedder.dims else "native size"
        print(f"Embedded {added} new text(s) (summaries and code chunks) with {embedder.model_name} ({size}); {embedded}/{total} covered.")
        if current and current != new_settings:
            print(f"Search now uses {embedder.model_name} (was {current[0]}, dims {current[1] or 'native'}).")
        if args.prune:
            pruned = db.prune_embeddings(*new_settings, referenced_embedding_hashes(db))
            print(f"Pruned {pruned} vector(s) of other models or sizes, or of text no digest still contains.")
        return 0
    finally:
        db.close()


def _cmd_symbols(args: argparse.Namespace) -> int:
    syms: list[dict[str, Any]] = []
    source_label = args.file
    p = Path(args.file)

    # Prefer DB if snapshot exists and no explicit --lang override was requested
    if os.path.isfile(args.db) and not args.lang:
        db = DigestDatabase(args.db)
        try:
            try:
                snap = db.resolve_snapshot_for_file(args.file)
            except AmbiguousFileError as err:
                if not p.is_file():
                    _print_ambiguous(err)
                    return 1
                snap = None  # The local file exists: extract from it directly below.
            # Ignore the stored snapshot when the file on disk has changed since it was digested.
            if snap and snap.get("is_stale"):
                snap = None
            if snap:
                source_label = snap["file_path"]
                syms = db.get_file_symbols(int(snap["snapshot_id"]), symbol_type=args.type)
        finally:
            db.close()

    # On-the-fly zero-LLM static CST extraction if not yet in DB (or the DB copy is stale)
    if not syms:
        if not p.is_file():
            print(f"Target file not found: {args.file}", file=sys.stderr)
            return 1
        raw_bytes = p.read_bytes()
        parser, profile = get_parser_and_profile(str(p), override_lang=args.lang)
        tree = parser.parse(raw_bytes)
        syms = extract_file_symbols(raw_bytes, tree.root_node, profile)
        if args.type:
            syms = [s for s in syms if s["symbol_type"] == args.type]

    print(f"Static Symbols for {source_label} ({len(syms)}):")
    for s in syms:
        print(f"  [{s['symbol_type']}] L{s.get('line_start')}-L{s.get('line_end')}: {s['symbol_name']}")
    return 0


def _add_digest_arguments(p: argparse.ArgumentParser, legacy_mode: bool = False) -> None:
    lang_choices = sorted(PROFILES.keys())
    if not legacy_mode:
        p.add_argument("path", nargs="?", help="Target source file or directory to digest")
    p.add_argument("--file", required=legacy_mode, help="Path to target source file to digest")
    p.add_argument("--lang", choices=lang_choices, help="Override language profile")
    p.add_argument("--db", default=_resolve_default_db(), help=f"{DB_HELP} (default: {DEFAULT_DB_PATH})")
    p.add_argument("--hint", default="", help="Optional 1-2 sentence domain compass hint")
    p.add_argument("--max-active-tokens", type=int, default=900, help="Maximum tokens per active CST slice")
    p.add_argument("--min-lines", type=int, default=None, help=f"Minimum file line count when digesting a directory (default: {DEFAULT_DIR_MIN_LINES})")
    p.add_argument("--ollama", action="store_true", help=f"Use local Ollama endpoint ({DEFAULT_OLLAMA_URL})")
    p.add_argument("--llm-url", default=None, help="OpenAI-compatible chat completions URL")
    p.add_argument("--llm-model", default=None, help="LLM model name")
    p.add_argument(
        "--llm-timeout",
        type=int,
        default=None,
        help=f"Seconds to wait for one LLM reply (default: $HASCD_LLM_TIMEOUT or {DEFAULT_LLM_TIMEOUT})",
    )
    p.add_argument("--mock-llm", action="store_true", help="Use deterministic MockLLMClient for offline testing")
    p.add_argument("--static-only", action="store_true", help="Build static CST + symbol digest tree offline without calling an LLM")
    p.add_argument("--force", action="store_true", help="Bypass incremental cache and force full re-digestion")
    p.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first file that fails (default: report the error and continue with the next file)",
    )
    p.add_argument("--export-md", help="Optional path to output Markdown hierarchy report")
    p.add_argument("--no-embed", action="store_true", help="Skip embedding the new summaries for vector search")
    p.add_argument("--embed-url", default=None, help=EMBED_URL_HELP)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hascd",
        description="Hierarchical AST-Spine Code Digester (HASCD)",
    )
    parser.add_argument("--version", action="version", version=f"hascd {__version__}")
    subparsers = parser.add_subparsers(dest="subcommand")

    # 1. digest
    p_digest = subparsers.add_parser("digest", help="Digest a monolithic file or directory into SQLite + FTS5")
    _add_digest_arguments(p_digest, legacy_mode=False)

    # 2. overview
    p_overview = subparsers.add_parser("overview", help="Show digested repository index or top-level summary of a file")
    p_overview.add_argument("file", nargs="?", help="Optional file path to summarize")
    p_overview.add_argument("--db", default=_resolve_default_db(), help=DB_HELP)

    # 3. inspect
    p_inspect = subparsers.add_parser("inspect", help="Drill down into a specific block ID and its direct children")
    p_inspect.add_argument("file", help=FILE_HELP)
    p_inspect.add_argument("block_id", help="Block ID (e.g. L3_B001, L2_B002, L1_B005)")
    p_inspect.add_argument("--db", default=_resolve_default_db(), help=DB_HELP)

    # 4. line
    p_line = subparsers.add_parser("line", help="Trace bottom-up L1 -> Root business intent and Git provenance for a line")
    p_line.add_argument("file", help=FILE_HELP)
    p_line.add_argument("line_number", type=int, help="1-based source line number")
    p_line.add_argument("--db", default=_resolve_default_db(), help=DB_HELP)

    # 5. search
    p_search = subparsers.add_parser("search", help="Search digested intents, state reads, mutations, and cross-refs via FTS5")
    p_search.add_argument("query", help="Search query terms, state variables, or endpoint paths")
    p_search.add_argument("--file", default=None, help="Optional file filter")
    p_search.add_argument("--limit", type=int, default=8, help="Maximum hits to return (default: 8)")
    p_search.add_argument(
        "--mode",
        choices=["hybrid", "fts", "vector"],
        default="hybrid",
        help=(
            "hybrid: full-text and vector results fused by rank (default); fts: exact words only; "
            "vector: similarity to each block's summary or code, whichever matches better"
        ),
    )
    p_search.add_argument("--embed-url", default=None, help=EMBED_URL_HELP)
    p_search.add_argument("--db", default=_resolve_default_db(), help=DB_HELP)

    # 6. symbols
    p_symbols = subparsers.add_parser("symbols", help="Extract or query static symbols and cross-language JS/AJAX bridges")
    p_symbols.add_argument("file", help=FILE_HELP)
    p_symbols.add_argument("--type", choices=["function", "class", "state_access", "js_bridge"], default=None, help="Filter by symbol type")
    p_symbols.add_argument("--lang", choices=sorted(PROFILES.keys()), default=None, help="Override language profile")
    p_symbols.add_argument("--db", default=_resolve_default_db(), help=DB_HELP)

    # 7. embed
    p_embed = subparsers.add_parser(
        "embed",
        help="Create missing summary vectors; with --model/--dims, re-vectorize everything and switch search to it",
    )
    p_embed.add_argument(
        "--model",
        default=None,
        help=f"Ollama embedding model (default: the database's current one, else $HASCD_EMBED_MODEL or {DEFAULT_EMBED_MODEL})",
    )
    p_embed.add_argument(
        "--dims",
        type=int,
        default=None,
        help="Vector size for models that support custom dimensions (0 = model default; also $HASCD_EMBED_DIMS)",
    )
    p_embed.add_argument("--prune", action="store_true", help="Delete vectors of other models/sizes and of replaced summaries")
    p_embed.add_argument("--embed-url", default=None, help=EMBED_URL_HELP)
    p_embed.add_argument("--db", default=_resolve_default_db(), help=DB_HELP)

    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint supporting both subcommands and legacy flat `--file` invocations."""
    raw_args = list(sys.argv[1:] if argv is None else argv)

    # Backwards-compatibility shim for legacy flat CLI invocations: `hascd --file foo.php ...`
    if (
        raw_args
        and raw_args[0] not in SUBCOMMANDS
        and raw_args[0] not in ("-h", "--help", "--version")
        and "--file" in raw_args
    ):
        legacy_parser = argparse.ArgumentParser(prog="hascd", description="Hierarchical AST-Spine Code Digester (HASCD)")
        _add_digest_arguments(legacy_parser, legacy_mode=True)
        l_args = legacy_parser.parse_args(raw_args)
        l_args.path = None
        return _cmd_digest(l_args)

    parser = build_arg_parser()
    args = parser.parse_args(raw_args)

    if args.subcommand == "digest":
        return _cmd_digest(args)
    if args.subcommand == "overview":
        return _cmd_overview(args)
    if args.subcommand == "inspect":
        return _cmd_inspect(args)
    if args.subcommand == "line":
        return _cmd_line(args)
    if args.subcommand == "search":
        return _cmd_search(args)
    if args.subcommand == "symbols":
        return _cmd_symbols(args)
    if args.subcommand == "embed":
        return _cmd_embed(args)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
