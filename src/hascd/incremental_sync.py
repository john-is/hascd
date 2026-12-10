# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Content-addressable delta re-digestion engine and pipeline coordinator for HASCD."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from hascd.ast_slicer import create_slice_packets, slice_cst
from hascd.digester_loop import (
    PROMPT_FORMAT_VERSION,
    SYSTEM_PROMPT_L1,
    SYSTEM_PROMPT_L2_PLUS,
    LLMClient,
    build_higher_level_prompt,
    build_l1_prompt,
)
from hascd.language_profiles import get_parser_and_profile
from hascd.storage_db import (
    DigestDatabase,
    DigestNode,
    get_git_provenance,
    get_line_blame_map,
)
from hascd.symbol_indexer import extract_file_symbols


def compute_parent_hash(child_nodes: list[dict[str, Any]]) -> str:
    """Concatenate content_hash and summary_intent of children to compute parent content hash."""
    combined = "".join(f"{c['content_hash']}:{c['summary_intent']}" for c in child_nodes)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


# Bump whenever slicing, coalescing, spine rendering, content hashing, symbol extraction/matching, or token
# estimation changes, so digests made by the old algorithm are not served as complete or reused as cache.
# tests/test_regression_digest_versions_golden.py fails until this is bumped after such a change.
DIGEST_ALGORITHM_VERSION = "1"


def describe_llm_client(llm_client: LLMClient) -> str:
    """Return a stable identity string for the generator behind llm_client."""
    identity = getattr(llm_client, "cache_identity", None)
    if isinstance(identity, str) and identity:
        return identity
    cls = type(llm_client)
    return f"{cls.__module__}.{cls.__qualname__}"


def compute_generator_fingerprint(
    llm_client: LLMClient,
    language: str,
    domain_hint: str,
    max_active_tokens: int,
    max_prompt_tokens: int,
) -> str:
    """Hash every setting that changes digest output, so caches never mix results from different generators."""
    descriptor = {
        "client": describe_llm_client(llm_client),
        "prompt_format": PROMPT_FORMAT_VERSION,
        "digest_algorithm": DIGEST_ALGORITHM_VERSION,
        "system_prompts": hashlib.sha256(f"{SYSTEM_PROMPT_L1}\0{SYSTEM_PROMPT_L2_PLUS}".encode("utf-8")).hexdigest(),
        "language": language,
        "domain_hint": domain_hint or "",
        "max_active_tokens": max_active_tokens,
        "max_prompt_tokens": max_prompt_tokens,
    }
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode("utf-8")).hexdigest()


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


def _select_latest_provenance(
    batch: list[dict[str, Any]],
    default_commit: str,
    default_time: str,
) -> tuple[str, str]:
    """Select the most recent (commit, time) tuple across child items in batch."""
    best_commit = ""
    best_time = ""
    for item in batch:
        c_sha = item.get("last_modified_commit") or ""
        c_time = item.get("last_modified_time") or ""
        if c_sha and c_time >= best_time:
            best_time = c_time
            best_commit = c_sha
    return (best_commit or default_commit, best_time or default_time)


def run_pipeline_with_incremental_cache(
    file_path: str,
    db: DigestDatabase,
    llm_client: LLMClient,
    domain_hint: str = "",
    max_active_tokens: int = 900,
    max_prompt_tokens: int = 3000,
    force: bool = False,
    override_lang: str | None = None,
) -> dict[str, Any]:
    """Execute the full HASCD digestion pipeline with content-addressable incremental caching."""
    p = Path(file_path)
    if not p.is_file():
        raise FileNotFoundError(f"Target source file not found: {file_path}")

    source_bytes = p.read_bytes()
    provenance = get_git_provenance(str(file_path))

    parser, profile = get_parser_and_profile(str(file_path), override_lang=override_lang)
    tree = parser.parse(source_bytes)

    # Pass 0: Symbol Extraction
    all_symbols = extract_file_symbols(source_bytes, tree.root_node, profile)

    # Pass 1: CST Slicing
    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=max_active_tokens)
    if not slices:
        raise ValueError(f"No code slices produced for file: {file_path}")

    generator_fingerprint = compute_generator_fingerprint(
        llm_client,
        language=profile.name,
        domain_hint=domain_hint,
        max_active_tokens=max_active_tokens,
        max_prompt_tokens=max_prompt_tokens,
    )

    # SQLite Snapshot Lookup before expensive git-blame / digestion when already complete
    current_snap_id, already_complete = db.create_or_get_snapshot(
        file_path=str(file_path),
        file_sha256=provenance["file_sha256"],
        git_commit_hash=provenance["git_commit_hash"],
        git_commit_time=provenance["git_commit_time"],
        git_is_dirty=provenance["git_is_dirty"],
        language=profile.name,
        domain_hint=domain_hint,
        generator_fingerprint=generator_fingerprint,
        generator_identity=describe_llm_client(llm_client),
    )

    if already_complete and not force:
        root_node = db.get_root_summary(current_snap_id)
        existing_max_level = db.get_max_level(current_snap_id)
        return {
            "l1_hits": len(slices),
            "l1_misses": 0,
            "higher_hits": 0,
            "higher_misses": 0,
            "max_level": existing_max_level,
            "snapshot_id": current_snap_id,
            "root_summary": root_node["summary_intent"] if root_node else "",
            "provenance": provenance,
            "language": profile.name,
        }

    # Single-pass git blame for accurate per-slice historical provenance
    line_blame_map = get_line_blame_map(
        str(file_path),
        fallback_commit=provenance["git_commit_hash"],
        fallback_time=provenance["git_commit_time"],
    )

    packets = create_slice_packets(
        slices,
        source_bytes,
        profile,
        all_symbols,
        git_commit=provenance["git_commit_hash"],
        git_time=provenance["git_commit_time"],
        line_blame_map=line_blame_map,
    )

    # Idempotently persist file symbols
    db.save_file_symbols(current_snap_id, all_symbols)

    # Incremental Cache Lookup (from previous snapshot)
    prev_snap_id = (
        None
        if force
        else db.get_latest_previous_snapshot(str(file_path), current_snap_id, generator_fingerprint=generator_fingerprint)
    )

    l1_cache: dict[str, dict[str, Any]] = {}
    if prev_snap_id is not None:
        prev_l1_rows = db.get_nodes_by_level(prev_snap_id, 1)
        for row in prev_l1_rows:
            l1_cache[row["content_hash"]] = row

    l1_hits = 0
    l1_misses = 0
    higher_hits = 0
    higher_misses = 0

    # Level 1 Execution
    current_l1_items: list[dict[str, Any]] = []
    completed_l1_node_objects: list[DigestNode] = []
    valid_block_ids: set[str] = set()

    is_single_block_file = len(packets) == 1

    for packet in packets:
        c_hash = packet.content_hash
        valid_block_ids.add(packet.block_id)

        if c_hash in l1_cache and not force:
            cached = l1_cache[c_hash]
            node = DigestNode(
                block_id=packet.block_id,
                level=1,
                source_anchors=[f"L{packet.line_start}-L{packet.line_end}"],
                preconditions=json.loads(cached["preconditions_json"]),
                inputs_and_state_reads=json.loads(cached["inputs_reads_json"]),
                mutations_and_side_effects=json.loads(cached["mutations_effects_json"]),
                cross_references=json.loads(cached["cross_refs_json"]),
                summary_intent=cached["summary_intent"],
            )

            eff_commit = cached.get("last_modified_commit") or packet.last_modified_commit
            eff_time = cached.get("last_modified_time") or packet.last_modified_time

            db.save_digest_node(
                current_snap_id,
                node,
                content_hash=c_hash,
                line_start=packet.line_start,
                line_end=packet.line_end,
                last_commit=eff_commit,
                last_time=eff_time,
                is_root=is_single_block_file,
            )
            l1_hits += 1
        else:
            sys_p, user_p = build_l1_prompt(
                packet,
                domain_hint=domain_hint,
                previous_nodes=completed_l1_node_objects[-2:],
                max_tokens=max_prompt_tokens,
            )
            node = llm_client.generate_digest_node(sys_p, user_p)
            node.block_id = packet.block_id
            node.level = 1
            node.source_anchors = [f"L{packet.line_start}-L{packet.line_end}"]

            eff_commit = packet.last_modified_commit
            eff_time = packet.last_modified_time

            db.save_digest_node(
                current_snap_id,
                node,
                content_hash=c_hash,
                line_start=packet.line_start,
                line_end=packet.line_end,
                last_commit=eff_commit,
                last_time=eff_time,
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
            "last_modified_commit": eff_commit,
            "last_modified_time": eff_time,
            "node": node,
        })

    # Level 2 to Root Synthesis
    current_level_items = current_l1_items
    curr_level = 2

    while len(current_level_items) > 1:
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
            valid_block_ids.add(target_id)

            p_hash = compute_parent_hash(batch)
            b_line_start = min(c["line_start"] for c in batch)
            b_line_end = max(c["line_end"] for c in batch)
            child_ids = [c["block_id"] for c in batch]
            batch_commit, batch_time = _select_latest_provenance(
                batch,
                provenance["git_commit_hash"],
                provenance["git_commit_time"],
            )

            if p_hash in lk_cache and not force:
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
                eff_commit = cached.get("last_modified_commit") or batch_commit
                eff_time = cached.get("last_modified_time") or batch_time
                db.save_digest_node(
                    current_snap_id,
                    node,
                    content_hash=p_hash,
                    line_start=b_line_start,
                    line_end=b_line_end,
                    last_commit=eff_commit,
                    last_time=eff_time,
                    is_root=is_next_root,
                )
                higher_hits += 1
            else:
                prev_summary = next_level_items[-1]["summary_intent"] if next_level_items else ""
                if b_idx < len(batches):
                    next_batch = batches[b_idx]
                    forth_summary = "; ".join(
                        f"{c['block_id']}: {c['summary_intent']}"
                        for c in next_batch
                        if c.get("summary_intent")
                    )[:360]
                else:
                    forth_summary = ""

                sys_p, user_p = build_higher_level_prompt(
                    target_block_id=target_id,
                    level=curr_level,
                    child_nodes=[c["node"] for c in batch],
                    domain_hint=domain_hint,
                    previous_summary=prev_summary,
                    forthcoming_summary=forth_summary,
                    max_tokens=max_prompt_tokens,
                )
                node = llm_client.generate_digest_node(sys_p, user_p)
                node.block_id = target_id
                node.level = curr_level
                node.source_anchors = child_ids

                eff_commit = batch_commit
                eff_time = batch_time

                db.save_digest_node(
                    current_snap_id,
                    node,
                    content_hash=p_hash,
                    line_start=b_line_start,
                    line_end=b_line_end,
                    last_commit=eff_commit,
                    last_time=eff_time,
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
                "last_modified_commit": eff_commit,
                "last_modified_time": eff_time,
                "node": node,
            })

        current_level_items = next_level_items
        curr_level += 1

    if force:
        db.prune_stale_nodes(current_snap_id, valid_block_ids)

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
