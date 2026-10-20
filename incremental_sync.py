"""Content-addressable delta re-digestion engine and pipeline coordinator for HASCD."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from hascd.ast_slicer import create_slice_packets, slice_cst
from hascd.digester_loop import (
    LLMClient,
    build_higher_level_prompt,
    build_l1_prompt,
)
from hascd.language_profiles import get_parser_and_profile
from hascd.storage_db import DigestDatabase, DigestNode, get_git_provenance
from hascd.symbol_indexer import extract_file_symbols


def compute_parent_hash(child_nodes: list[dict[str, Any]]) -> str:
    """Concatenate content_hash and summary_intent of children to compute parent content hash."""
    combined = "".join(f"{c['content_hash']}:{c['summary_intent']}" for c in child_nodes)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def batch_nodes(nodes: list[dict[str, Any]], max_batch_size: int = 6) -> list[list[dict[str, Any]]]:
    """Group consecutive child nodes into batches of up to max_batch_size."""
    batches: list[list[dict[str, Any]]] = []
    current_batch: list[dict[str, Any]] = []

    for node in nodes:
        if len(current_batch) >= max_batch_size:
            batches.append(current_batch)
            current_batch = [node]
        else:
            current_batch.append(node)

    if current_batch:
        batches.append(current_batch)

    return batches


def run_pipeline_with_incremental_cache(
    file_path: str,
    db: DigestDatabase,
    llm_client: LLMClient,
    domain_hint: str = "",
    max_active_tokens: int = 900,
    force: bool = False,
    override_lang: str | None = None,
) -> dict[str, Any]:
    """Execute the full HASCD digestion pipeline with content-addressable incremental caching."""
    # 1. File loading & Git provenance
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Target source file not found: {file_path}")

    source_bytes = p.read_bytes()
    provenance = get_git_provenance(str(file_path))

    # 2. Language Profile & CST Parsing
    parser, profile = get_parser_and_profile(str(file_path), override_lang=override_lang)
    tree = parser.parse(source_bytes)

    # 3. Pass 0: Symbol Extraction
    all_symbols = extract_file_symbols(source_bytes, tree.root_node, profile)

    # 4. Pass 1: CST Slicing
    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=max_active_tokens)
    if not slices:
        raise ValueError(f"No code slices produced for file: {file_path}")

    # Assemble SlicePackets
    packets = create_slice_packets(
        slices,
        source_bytes,
        profile,
        all_symbols,
        git_commit=provenance["git_commit_hash"],
        git_time=provenance["git_commit_time"],
    )

    # 5. SQLite Snapshot
    current_snap_id, already_complete = db.create_or_get_snapshot(
        file_path=str(file_path),
        file_sha256=provenance["file_sha256"],
        git_commit_hash=provenance["git_commit_hash"],
        git_commit_time=provenance["git_commit_time"],
        git_is_dirty=provenance["git_is_dirty"],
        language=profile.name,
        domain_hint=domain_hint,
    )

    # Save symbols for reference
    db.save_file_symbols(current_snap_id, all_symbols)

    if already_complete and not force:
        root_node = db.get_root_summary(current_snap_id)
        return {
            "l1_hits": len(packets),
            "l1_misses": 0,
            "higher_hits": 0,
            "higher_misses": 0,
            "max_level": 1,
            "snapshot_id": current_snap_id,
            "root_summary": root_node["summary_intent"] if root_node else "",
            "provenance": provenance,
            "language": profile.name,
        }

    # 6. Incremental Cache Lookup (from previous snapshot)
    prev_snap_id = None if force else db.get_latest_previous_snapshot(str(file_path), current_snap_id)

    l1_cache: dict[str, dict[str, Any]] = {}
    if prev_snap_id is not None:
        prev_l1_rows = db.get_nodes_by_level(prev_snap_id, 1)
        for row in prev_l1_rows:
            l1_cache[row["content_hash"]] = row

    l1_hits = 0
    l1_misses = 0
    higher_hits = 0
    higher_misses = 0

    # 7. Level 1 Execution
    current_l1_items: list[dict[str, Any]] = []
    completed_l1_node_objects: list[DigestNode] = []

    is_single_block_file = len(packets) == 1

    for packet in packets:
        c_hash = packet.content_hash
        if c_hash in l1_cache and not force:
            # Cache HIT!
            cached = l1_cache[c_hash]
            preconds = json.loads(cached["preconditions_json"])
            inputs = json.loads(cached["inputs_reads_json"])
            mutations = json.loads(cached["mutations_effects_json"])
            cross_refs = json.loads(cached["cross_refs_json"])
            intent = cached["summary_intent"]

            node = DigestNode(
                block_id=packet.block_id,
                level=1,
                source_anchors=[f"L{packet.line_start}-L{packet.line_end}"],
                preconditions=preconds,
                inputs_and_state_reads=inputs,
                mutations_and_side_effects=mutations,
                cross_references=cross_refs,
                summary_intent=intent,
            )

            hit_commit = cached.get("last_modified_commit") or packet.last_modified_commit
            hit_time = cached.get("last_modified_time") or packet.last_modified_time

            db.save_digest_node(
                current_snap_id,
                node,
                content_hash=c_hash,
                line_start=packet.line_start,
                line_end=packet.line_end,
                last_commit=hit_commit,
                last_time=hit_time,
                is_root=is_single_block_file,
            )
            l1_hits += 1
        else:
            # Cache MISS!
            sys_p, user_p = build_l1_prompt(
                packet,
                domain_hint=domain_hint,
                previous_nodes=completed_l1_node_objects[-2:],
            )
            node = llm_client.generate_digest_node(sys_p, user_p)
            # Ensure block_id and level consistency
            node.block_id = packet.block_id
            node.level = 1
            node.source_anchors = [f"L{packet.line_start}-L{packet.line_end}"]

            db.save_digest_node(
                current_snap_id,
                node,
                content_hash=c_hash,
                line_start=packet.line_start,
                line_end=packet.line_end,
                last_commit=packet.last_modified_commit,
                last_time=packet.last_modified_time,
                is_root=is_single_block_file,
            )
            l1_misses += 1

        completed_l1_node_objects.append(node)
        current_l1_items.append({
            "block_id": node.block_id,
            "level": 1,
            "content_hash": c_hash,
            "line_start": packet.line_start,
            "line_end": packet.line_end,
            "summary_intent": node.summary_intent,
            "node": node,
        })

    # 8. Level 2 to Root Synthesis
    current_level_items = current_l1_items
    curr_level = 2

    while len(current_level_items) > 1:
        # Load previous Level k nodes from prev_snapshot
        lk_cache: dict[str, dict[str, Any]] = {}
        if prev_snap_id is not None and not force:
            prev_lk_rows = db.get_nodes_by_level(prev_snap_id, curr_level)
            for r in prev_lk_rows:
                lk_cache[r["content_hash"]] = r

        batches = batch_nodes(current_level_items, max_batch_size=6)
        next_level_items: list[dict[str, Any]] = []
        is_next_root = len(batches) == 1

        for b_idx, batch in enumerate(batches, start=1):
            target_id = f"L{curr_level}_B{b_idx:03d}"
            p_hash = compute_parent_hash(batch)
            b_line_start = min(c["line_start"] for c in batch)
            b_line_end = max(c["line_end"] for c in batch)
            child_ids = [c["block_id"] for c in batch]

            if p_hash in lk_cache and not force:
                # Cache HIT!
                cached = lk_cache[p_hash]
                node = DigestNode(
                    block_id=target_id,
                    level=curr_level,
                    source_anchors=child_ids,
                    preconditions=json.loads(cached["preconditions_json"]),
                    inputs_and_state_reads=json.loads(cached["inputs_reads_json"]),
                    mutations_and_side_effects=json.loads(cached["mutations_effects_json"]),
                    cross_references=json.loads(cached["cross_refs_json"]),
                    summary_intent=cached["summary_intent"],
                )
                hit_commit = cached.get("last_modified_commit") or provenance["git_commit_hash"]
                hit_time = cached.get("last_modified_time") or provenance["git_commit_time"]
                db.save_digest_node(
                    current_snap_id,
                    node,
                    content_hash=p_hash,
                    line_start=b_line_start,
                    line_end=b_line_end,
                    last_commit=hit_commit,
                    last_time=hit_time,
                    is_root=is_next_root,
                )
                higher_hits += 1
            else:
                # Cache MISS!
                prev_summary = next_level_items[-1]["summary_intent"] if next_level_items else ""
                forth_summary = batches[b_idx]["summary_intent"] if b_idx < len(batches) and "summary_intent" in batches[b_idx] else ""

                sys_p, user_p = build_higher_level_prompt(
                    target_block_id=target_id,
                    level=curr_level,
                    child_nodes=[c["node"] for c in batch],
                    domain_hint=domain_hint,
                    previous_summary=prev_summary,
                    forthcoming_summary=forth_summary,
                )
                node = llm_client.generate_digest_node(sys_p, user_p)
                node.block_id = target_id
                node.level = curr_level
                node.source_anchors = child_ids

                db.save_digest_node(
                    current_snap_id,
                    node,
                    content_hash=p_hash,
                    line_start=b_line_start,
                    line_end=b_line_end,
                    last_commit=provenance["git_commit_hash"],
                    last_time=provenance["git_commit_time"],
                    is_root=is_next_root,
                )
                higher_misses += 1

            next_level_items.append({
                "block_id": target_id,
                "level": curr_level,
                "content_hash": p_hash,
                "line_start": b_line_start,
                "line_end": b_line_end,
                "summary_intent": node.summary_intent,
                "node": node,
            })

        current_level_items = next_level_items
        curr_level += 1

    root_node_info = db.get_root_summary(current_snap_id)
    root_summary = root_node_info["summary_intent"] if root_node_info else ""

    return {
        "l1_hits": l1_hits,
        "l1_misses": l1_misses,
        "higher_hits": higher_hits,
        "higher_misses": higher_misses,
        "max_level": curr_level - 1,
        "snapshot_id": current_snap_id,
        "root_summary": root_summary,
        "provenance": provenance,
        "language": profile.name,
    }
