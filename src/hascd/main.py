# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""CLI entrypoint, query subcommands, execution reporter, and Markdown hierarchy exporter for HASCD."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from hascd import __version__, api
from hascd.api import HascdError
from hascd.digester_loop import (
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_TIMEOUT,
    DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_URL,
    DEFAULT_OPENAI_URL,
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
)
from hascd.incremental_sync import (
    NoCodeToDigestError,
    run_pipeline_with_incremental_cache,
)
from hascd.language_profiles import PROFILES, is_supported_file
from hascd.storage_db import DigestDatabase

DEFAULT_DB_PATH = ".generated/hascd/code_digests.sqlite"
SKIP_DIRS = {".git", ".hg", ".svn", ".venv", "venv", "node_modules", "__pycache__", ".generated", "dist", "build", ".pytest_cache"}
DB_HELP = "Path to SQLite database"
FILE_HELP = "Target file path"
JSON_HELP = "Print the result as one JSON object on stdout (errors too); diagnostics stay on stderr"
# Directory digests skip files shorter than this unless --min-lines says otherwise.
DEFAULT_DIR_MIN_LINES = 300
SUBCOMMANDS = {"digest", "overview", "inspect", "line", "search", "symbols", "embed"}
EMBED_URL_HELP = f"Ollama /api/embed URL (default: $HASCD_EMBED_URL or {DEFAULT_EMBED_URL})"


def _resolve_default_db() -> str:
    return os.environ.get("HASCD_DB") or DEFAULT_DB_PATH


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
        if warning := api.quality_warning(root.get("quality_flags")):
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
            if warning := api.quality_warning(node.get("quality_flags")):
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
    if telemetry.get("summary_reviews"):
        print(
            f"Summary Reviews  : {telemetry['summary_reviews']} reviewed against their source; "
            f"{telemetry.get('summary_corrections', 0)} corrected"
        )
    for kind, use in (telemetry.get("llm_usage") or {}).items():
        if use["calls"]:
            print(
                f"LLM {kind.title():<13}: {use['calls']} calls, {use['prompt_tokens']} tokens in, "
                f"{use['completion_tokens']} out, {use['seconds']:.0f} s"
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


def _embed_digested_file(
    db: DigestDatabase, embedder: EmbeddingClient, snapshot_id: int, quiet: bool = False
) -> int | None:
    """Embed one digested file's summaries; return the number of new vectors, or None (after a warning) when
    the embedder failed."""
    try:
        added = embed_snapshots(db, embedder, [snapshot_id])
    except EmbeddingError as err:
        print(
            f"Warning: summaries were saved but not embedded: {err}\n"
            "Vector search skips them until you run `hascd embed`. Embedding is off for the rest of this run.",
            file=sys.stderr,
        )
        return None
    if db.get_embedding_settings() is None:
        db.set_embedding_settings(embedder.model_name, embedder.dims)
    if not quiet:
        size = f", {embedder.dims} dims" if embedder.dims else ""
        print(f"Embeddings       : {added} new vector(s) ({embedder.model_name}{size})")
    return added


def _digest_json_result(path: Path, telemetry: dict[str, Any]) -> dict[str, Any]:
    return {"file_path": str(path), "status": "digested", **telemetry}


def _cmd_digest(args: argparse.Namespace) -> int:
    as_json = getattr(args, "json", False)
    report: dict[str, Any] = {"schema_version": api.SCHEMA_VERSION, "command": "digest", "files": [], "warnings": []}

    def finish(status: int, **fields: Any) -> int:
        """Return status; with --json, first print the report (stdout carries nothing else)."""
        if as_json:
            _emit_json({**report, **fields, "exit_code": status})
        return status

    def fail(status: int, code: str, message: str) -> int:
        print(f"Error: {message}", file=sys.stderr)
        return finish(status, error={"code": code, "message": message})

    target_str = args.path or args.file
    if not target_str:
        return fail(2, "bad_argument", "specify a target file or directory path (e.g. `hascd digest <path>`).")

    target_path = Path(target_str)
    if not target_path.exists():
        return fail(1, "file_not_found", f"target path not found: {target_str}")

    if args.min_lines is not None:
        eff_min_lines = args.min_lines
    elif target_path.is_dir():
        eff_min_lines = DEFAULT_DIR_MIN_LINES
    else:
        eff_min_lines = 0
    files = _discover_target_files(target_path, min_lines=eff_min_lines, override_lang=args.lang)
    if not files:
        if not as_json:
            print(f"No qualifying source files (>= {eff_min_lines} lines) found under: {target_str}")
        report["warnings"].append(f"No qualifying source files (>= {eff_min_lines} lines) found under: {target_str}")
        return finish(0)

    db = DigestDatabase(args.db)
    client = _build_llm_client(args)
    if args.export_md and len(files) > 1:
        note = "--export-md writes one file's report; it is skipped when digesting several files."
        print(f"Note: {note}", file=sys.stderr)
        report["warnings"].append(note)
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
                    review=not args.skip_llm_review,
                )
            except KeyboardInterrupt:
                print(f"\nInterrupted while digesting {fpath}. {resume_hint}", file=sys.stderr)
                return finish(130, interrupted=str(fpath))
            except NoCodeToDigestError:
                if not target_path.is_dir():
                    return fail(1, "no_code", f"no code to digest in {fpath} (only comments or blank lines).")
                # Found by a directory walk: nothing to summarize is not a failure.
                skipped.append(fpath)
                report["files"].append({"file_path": str(fpath), "status": "skipped", "reason": "no code"})
                print(f"Skipped {fpath}: no code to digest (only comments or blank lines).", file=sys.stderr)
                continue
            except Exception as exc:  # noqa: BLE001 - one bad file must not abort a directory digest
                failures.append((fpath, exc))
                report["files"].append(
                    {"file_path": str(fpath), "status": "failed", "error": {"type": type(exc).__name__, "message": str(exc)}}
                )
                print(f"Error digesting {fpath}: {type(exc).__name__}: {exc}", file=sys.stderr)
                if args.fail_fast:
                    not_attempted = len(files) - idx - 1
                    if not_attempted:
                        print(f"Stopping (--fail-fast); {not_attempted} file(s) not attempted.", file=sys.stderr)
                    break
                continue
            digested += 1
            result = _digest_json_result(fpath, telemetry)
            report["files"].append(result)
            if not as_json:
                _print_single_digest_report(str(fpath), telemetry)
            try:
                if embedder is not None:
                    added = _embed_digested_file(db, embedder, telemetry["snapshot_id"], quiet=as_json)
                    if added is None:
                        embedder = None
                    else:
                        result["embeddings_added"] = added
            except KeyboardInterrupt:
                print(f"\nInterrupted while embedding {fpath}. Run `hascd embed` to finish.", file=sys.stderr)
                return finish(130, interrupted=str(fpath))
            if args.export_md and len(files) == 1:
                export_markdown_report(db, telemetry["snapshot_id"], args.export_md)
                result["exported_markdown"] = args.export_md
                if not as_json:
                    print(f"Exported Markdown report to: {args.export_md}")
    finally:
        db.close()

    counts = {"digested": digested, "failed": len(failures), "skipped": len(skipped), "not_attempted": not_attempted}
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
        return finish(1, **counts)
    return finish(0, **counts)


# ---------------------------------------------------------------------------------------------------------
# Query commands: api.py computes each result; these print it as text, or as JSON with --json
# ---------------------------------------------------------------------------------------------------------


def _emit_json(result: dict[str, Any]) -> None:
    print(json.dumps(result, ensure_ascii=False, default=str))


def _print_error(err: HascdError) -> None:
    print(f"Error: {err.message}", file=sys.stderr)
    for cand in err.details.get("candidates") or []:
        print(f"  - {cand}", file=sys.stderr)


def _run_query(
    args: argparse.Namespace,
    command: str,
    compute: Callable[[], dict[str, Any]],
    render: Callable[[dict[str, Any]], None],
) -> int:
    """Run one query; print its result (text or JSON) and return the exit status."""
    as_json = getattr(args, "json", False)
    try:
        result = compute()
    except HascdError as err:
        if as_json:
            _emit_json({"schema_version": api.SCHEMA_VERSION, "command": command, "error": err.to_dict()})
        else:
            _print_error(err)
        return err.exit_code
    if as_json:
        _emit_json(result)
        return 0
    for warning in result.get("warnings", []):
        print(f"Warning: {warning}", file=sys.stderr)
    render(result)
    return 0


def _with_db(db_path: str, fn: Callable[[DigestDatabase], dict[str, Any]]) -> dict[str, Any]:
    db = api.open_database(db_path)
    try:
        return fn(db)
    finally:
        db.close()


def _print_flagged(node: dict[str, Any], indent: str) -> None:
    if node.get("quality_warning"):
        print(f"{indent}[!] {node['quality_warning']}")


def _render_overview(res: dict[str, Any]) -> None:
    if "files" in res:
        files = res["files"]
        if not files:
            print("No digested file snapshots found in database.")
            return
        print(f"Digested Files ({len(files)}):")
        for f in files:
            print(
                f"- {f['file_path']} [{f['language']}] "
                f"(Max Level: L{f['max_level']}, Nodes: {f['node_count']}, Commit: {str(f['git_commit_hash'])[:10]})"
            )
            if f["root_summary"]:
                print(f"    Root: {f['root_summary']}")
            _print_flagged(f, "    ")
        return

    snap, root = res["file"], res["root"]
    print(f"File       : {snap['file_path']} [{snap['language']}]")
    print(f"Snapshot   : #{snap['snapshot_id']} | Commit: {snap['git_commit_hash']} (Dirty: {int(snap['git_is_dirty'])})")
    print(f"Max Level  : L{res['max_level']}")
    if root:
        print(f"Root [{root['block_id']} L{root['line_start']}-L{root['line_end']}]: {root['summary']}")
        _print_flagged(root, "  ")
    else:
        print("Root       : (incomplete digest; no root node - rerun `hascd digest` to finish it)")
    print(f"\nLevel {res['breakdown_level']} Breakdown ({len(res['blocks'])} blocks):")
    for n in res["blocks"]:
        print(f"  - {n['block_id']} [L{n['line_start']}-L{n['line_end']}]: {n['summary']}")
        _print_flagged(n, "      ")


def _cmd_overview(args: argparse.Namespace) -> int:
    return _run_query(args, "overview", lambda: _with_db(args.db, lambda db: api.overview(db, args.file)), _render_overview)


def _render_inspect(res: dict[str, Any]) -> None:
    snap, node = res["file"], res["block"]
    is_r = " (ROOT)" if node["is_root"] else ""
    print(f"Block         : {node['block_id']} (Level {node['level']}){is_r}")
    print(f"File & Lines  : {snap['file_path']} [L{node['line_start']}-L{node['line_end']}]")
    print(f"Last Modified : {node['last_modified_commit']} ({node['last_modified_time']})")
    print(f"Summary       : {node['summary']}")
    if node["quality_warning"]:
        print(f"Quality       : {node['quality_warning']}")
    for label, key in (
        ("Preconditions", "preconditions"),
        ("Inputs/Reads ", "inputs_and_state_reads"),
        ("Mutations    ", "mutations_and_side_effects"),
        ("Cross-Refs   ", "cross_references"),
    ):
        if node[key]:
            print(f"{label} : {', '.join(node[key])}")
    children = res["children"]
    if children:
        print(f"\nDirect Children ({len(children)}):")
        for c in children:
            print(f"  - {c['block_id']} [L{c['line_start']}-L{c['line_end']}]: {c['summary']}")


def _cmd_inspect(args: argparse.Namespace) -> int:
    return _run_query(
        args, "inspect", lambda: _with_db(args.db, lambda db: api.inspect(db, args.file, args.block_id)), _render_inspect
    )


def _render_line(res: dict[str, Any]) -> None:
    print(f"Semantic Lineage for {res['file']['file_path']}:{res['line']}:")
    for n in res["chain"]:
        root_tag = " [ROOT]" if n["is_root"] else ""
        commit_short = str(n["last_modified_commit"] or "")[:10]
        print(
            f"  [Level {n['level']}]{root_tag} {n['block_id']} (L{n['line_start']}-L{n['line_end']}, commit {commit_short}): "
            f"{n['summary']}"
        )
        _print_flagged(n, "      ")
    for note in res["notes"]:
        print(f"  Note: {note}")


def _cmd_line(args: argparse.Namespace) -> int:
    return _run_query(
        args, "line", lambda: _with_db(args.db, lambda db: api.line(db, args.file, args.line_number)), _render_line
    )


def _hit_source(hit: dict[str, Any]) -> str:
    parts = ["text"] if hit["text_match"] else []
    if hit["similarity"] is not None:
        parts.append(f"{hit['vector_match']} {hit['similarity']:.2f}")
    return " + ".join(parts)


def _render_search(res: dict[str, Any]) -> None:
    hits = res["hits"]
    if not hits:
        print(f"No matches found for query: {res['query']!r}")
        return
    mode = res["mode"]
    label = {"fts": "FTS5", "vector": "Vector", "hybrid": "Hybrid (FTS5 + vector)"}[mode]
    print(f"{label} Matches ({len(hits)}):")
    for h in hits:
        source = f" [{_hit_source(h)}]" if mode != "fts" else ""
        print(
            f"- {h['file_path']} :: {h['block_id']} (L{h['level']}, Lines {h['line_start']}-{h['line_end']})"
            f"{source}: {h['summary']}"
        )
        _print_flagged(h, "    ")


def _cmd_search(args: argparse.Namespace) -> int:
    return _run_query(
        args,
        "search",
        lambda: _with_db(
            args.db,
            lambda db: api.search(
                db, args.query, file=args.file, limit=args.limit, mode=args.mode, embed_url=args.embed_url
            ),
        ),
        _render_search,
    )


def _render_embed(res: dict[str, Any]) -> None:
    size = f"{res['dims']} dims" if res["dims"] else "native size"
    print(
        f"Embedded {res['added']} new text(s) (summaries and code chunks) with {res['model']} ({size}); "
        f"{res['embedded']}/{res['total']} covered."
    )
    if prev := res["previous"]:
        print(f"Search now uses {res['model']} (was {prev['model']}, dims {prev['dims'] or 'native'}).")
    if res["pruned"] is not None:
        print(f"Pruned {res['pruned']} vector(s) of other models or sizes, or of text no digest still contains.")


def _cmd_embed(args: argparse.Namespace) -> int:
    """Embed every digested summary that lacks a vector; with --model/--dims, switch search to that model."""
    default_model, default_dims = _configured_embedding()
    try:
        return _run_query(
            args,
            "embed",
            lambda: _with_db(
                args.db,
                lambda db: api.embed(
                    db,
                    model=args.model,
                    dims=args.dims,
                    default_model=default_model,
                    default_dims=default_dims,
                    prune=args.prune,
                    embed_url=args.embed_url,
                ),
            ),
            _render_embed,
        )
    except KeyboardInterrupt:
        print("\nInterrupted. Vectors finished so far are saved; rerun to continue.", file=sys.stderr)
        return 130


def _render_symbols(res: dict[str, Any]) -> None:
    syms = res["symbols"]
    print(f"Static Symbols for {res['file_path']} ({len(syms)}):")
    for s in syms:
        print(f"  [{s['symbol_type']}] L{s['line_start']}-L{s['line_end']}: {s['symbol_name']}")


def _cmd_symbols(args: argparse.Namespace) -> int:
    def compute() -> dict[str, Any]:
        if not os.path.isfile(args.db) or args.lang:
            return api.symbols(None, args.file, symbol_type=args.type, lang=args.lang)
        return _with_db(args.db, lambda db: api.symbols(db, args.file, symbol_type=args.type))

    return _run_query(args, "symbols", compute, _render_symbols)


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
    p.add_argument("--json", action="store_true", help=JSON_HELP)
    p.add_argument(
        "--skip-llm-review",
        action="store_true",
        help=(
            "Skip the review pass, in which the model critiques each generated digest against its source and "
            "improves it (on by default; about doubles LLM calls). Reviewed and unreviewed digests are cached "
            "separately."
        ),
    )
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

    for sub in (p_overview, p_inspect, p_line, p_search, p_symbols, p_embed):
        sub.add_argument("--json", action="store_true", help=JSON_HELP)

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
