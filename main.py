"""CLI entrypoint, execution reporter, and Markdown hierarchy exporter for HASCD."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from hascd.digester_loop import MockLLMClient, OpenAILLMClient
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.storage_db import DigestDatabase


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

    lines.append("## Hierarchical Node Tree\n")

    # Group by level descending
    levels = sorted({n["level"] for n in all_nodes}, reverse=True)
    for lvl in levels:
        lines.append(f"### Level {lvl}\n")
        lvl_nodes = [n for n in all_nodes if n["level"] == lvl]
        for node in lvl_nodes:
            is_r = " **(ROOT)**" if node["is_root"] else ""
            lines.append(f"#### `{node['block_id']}` [Lines {node['line_start']}-{node['line_end']}]{is_r}")
            lines.append(f"- **Summary**: {node['summary_intent']}")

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

            # Children lineage
            children = db.get_children(snapshot_id, node["block_id"])
            if children:
                child_ids = [c["block_id"] for c in children]
                lines.append(f"- **Child Blocks**: {', '.join(child_ids)}")

            lines.append("")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for HASCD."""
    parser = argparse.ArgumentParser(
        prog="hascd",
        description="Hierarchical AST-Spine Code Digester (HASCD)",
    )
    parser.add_argument("--file", required=True, help="Path to target source file to digest")
    parser.add_argument("--lang", choices=["php", "javascript", "c", "cpp"], help="Override language profile")
    parser.add_argument("--db", default="./code_digests.sqlite", help="Path to SQLite persistence database")
    parser.add_argument("--hint", default="", help="Optional 1-2 sentence domain compass hint")
    parser.add_argument("--max-active-tokens", type=int, default=900, help="Maximum tokens per active CST slice")
    parser.add_argument("--llm-url", default="http://localhost:8080/v1/chat/completions", help="OpenAI-compatible LLM URL")
    parser.add_argument("--llm-model", default="local-12b", help="LLM model name")
    parser.add_argument("--mock-llm", action="store_true", help="Use deterministic MockLLMClient for offline testing")
    parser.add_argument("--force", action="store_true", help="Bypass incremental cache and force full re-digestion")
    parser.add_argument("--export-md", help="Optional path to output Markdown hierarchy report")

    args = parser.parse_args(argv)

    db = DigestDatabase(args.db)

    if args.mock_llm:
        client = MockLLMClient()
    else:
        client = OpenAILLMClient(base_url=args.llm_url, model_name=args.llm_model)

    try:
        telemetry = run_pipeline_with_incremental_cache(
            file_path=args.file,
            db=db,
            llm_client=client,
            domain_hint=args.hint,
            max_active_tokens=args.max_active_tokens,
            force=args.force,
            override_lang=args.lang,
        )

        prov = telemetry["provenance"]
        snap_id = telemetry["snapshot_id"]

        print("=" * 70)
        print(" HASCD Code Digestion Report")
        print("=" * 70)
        print(f"File Path        : {args.file}")
        print(f"Language         : {telemetry['language']}")
        print(f"File SHA-256     : {prov['file_sha256']}")
        print(f"Git Commit Hash  : {prov['git_commit_hash']}")
        print(f"Commit Time      : {prov['git_commit_time']}")
        print(f"Git Dirty Flag   : {prov['git_is_dirty']}")
        print("-" * 70)
        print(f"Level 1 Cache    : {telemetry['l1_hits']} hits, {telemetry['l1_misses']} LLM calls")
        print(f"Higher Levels    : {telemetry['higher_hits']} hits, {telemetry['higher_misses']} LLM calls")
        print(f"Max Hierarchy    : Level {telemetry['max_level']}")
        print("-" * 70)
        print("Root Intent Summary:")
        print(f"  {telemetry['root_summary']}")
        print("=" * 70)

        if args.export_md:
            export_markdown_report(db, snap_id, args.export_md)
            print(f"Exported Markdown report to: {args.export_md}")

        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
