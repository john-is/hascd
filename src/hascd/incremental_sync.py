# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Content-addressable delta re-digestion engine and pipeline coordinator for HASCD."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

from hascd.ast_slicer import (
    SlicePacket,
    create_slice_packets,
    estimate_tokens,
    slice_cst,
)
from hascd.digester_loop import (
    FLAG_ONLY_DEFECTS,
    PROMPT_FORMAT_VERSION,
    REVIEW_FORMAT_VERSION,
    SYSTEM_PROMPT_L1,
    SYSTEM_PROMPT_L2_PLUS,
    SYSTEM_PROMPT_REVIEW,
    SYSTEM_PROMPT_ROOT,
    USAGE_KINDS,
    LLMClient,
    ReviewPatch,
    build_higher_level_prompt,
    build_l1_prompt,
    build_review_prompt,
    clean_node,
    deciding_values,
    node_items,
    render_children,
    retry_note,
    summary_defects,
    usage_snapshot,
)
from hascd.language_profiles import get_parser_and_profile
from hascd.storage_db import (
    DigestDatabase,
    DigestNode,
    get_git_provenance,
    get_line_blame_map,
)
from hascd.symbol_indexer import extract_file_symbols


class NoCodeToDigestError(ValueError):
    """The file parsed, but contains no code to slice (e.g. only comments or blank lines)."""


def _stored_flags(row: dict[str, Any]) -> list[str]:
    return [f for f in (row.get("quality_flags") or "").split(",") if f]


def _retry_budget(max_prompt_tokens: int, note: str) -> int:
    # estimate_tokens floors len // 4, so prompt + note can estimate one token above the two parts' sum.
    return max_prompt_tokens - estimate_tokens(note) - 1


class Generated(NamedTuple):
    """A generated node, the number of retries it took, and the defects (summary_defects keys) it still has.

    prompt: the (system, user) prompt that produced node, which the review conversation continues.
    reviewed: a review call checked the draft; issues: the problems the reviewer reported, when its changes
    were kept (empty when the draft had none, was not reviewed, or the changes were rejected).
    """

    node: DigestNode
    retries: int
    unresolved: list[str]
    prompt: tuple[str, str]
    reviewed: bool = False
    issues: tuple[str, ...] = ()


def _generate_checked(
    llm_client: LLMClient,
    prompt: tuple[str, str],
    retry_prompt: Callable[[str], tuple[str, str]],
    defects_of: Callable[[DigestNode, str], list[str]],
    check_quality: bool,
) -> Generated:
    """Generate a node; if its summary is defective, retry once with a correction and keep the better answer.

    retry_prompt(note) builds the retry prompt within the token budget left after the note; defects_of(node,
    system_prompt) lists a node's defects. The retried answer is kept unless it has more defects than the first.
    Defects in FLAG_ONLY_DEFECTS are recorded but never retried. Filler list items are removed from every answer (clean_node) before it is checked.
    """
    sys_p, user_p = prompt
    node = clean_node(llm_client.generate_digest_node(sys_p, user_p))
    if not check_quality:
        return Generated(node, 0, [], prompt)
    defects = defects_of(node, sys_p)
    retryable = [d for d in defects if d not in FLAG_ONLY_DEFECTS]
    if not retryable:
        return Generated(node, 0, defects, prompt)
    note = retry_note(retryable)
    retry_sys, retry_user = retry_prompt(note)
    retry_full = (retry_sys, retry_user + note)
    retried = clean_node(llm_client.generate_digest_node(*retry_full))
    retried_defects = defects_of(retried, retry_sys)
    if len(retried_defects) <= len(defects):
        return Generated(retried, 1, retried_defects, retry_full)
    return Generated(node, 1, defects, prompt)


def _review_draft(
    llm_client: LLMClient,
    draft: Generated,
    review_prompt: tuple[str, str],
    defects_of: Callable[[DigestNode, str], list[str]],
) -> Generated:
    """Have the model critically review the draft against its source and apply the fields it improved.

    The improvements are kept unless the revised summary has more defects (copying, echoing, ...) than the draft.
    """
    sys_p, user_p = review_prompt
    patch = llm_client.generate_digest_node(sys_p, user_p, ReviewPatch)
    issues = tuple(str(i) for i in patch.issues if str(i).strip())
    if not patch.changed_fields():
        return draft._replace(reviewed=True)
    revised = clean_node(patch.apply_to(draft.node))
    revised_defects = defects_of(revised, f"{draft.prompt[0]}\n{sys_p}")
    if len(revised_defects) > len(draft.unresolved):
        return draft._replace(reviewed=True)
    return draft._replace(node=revised, unresolved=revised_defects, reviewed=True, issues=issues)


def generate_l1_node(
    llm_client: LLMClient,
    packet: SlicePacket,
    *,
    domain_hint: str,
    previous_nodes: list[DigestNode],
    max_prompt_tokens: int,
    check_quality: bool,
    review: bool = True,
) -> Generated:
    """Generate the Level 1 node for packet, retrying once if its summary is defective, then review it.

    The retry drops the neighbouring context (previous summaries and next-block preview), which is what models
    copy from, and tells the model why its answer was rejected. The review (see _review_draft) asks the model to
    critique its answer against the block's code and fix what is wrong, missing or vague.
    """
    context = [p.summary_intent for p in previous_nodes]
    values = deciding_values(packet.raw_code)

    def defects_of(n: DigestNode, sys_p: str) -> list[str]:
        return summary_defects(
            n.summary_intent,
            system_prompt=sys_p,
            context=context,
            source_text=packet.raw_code,
            items=node_items(n),
            values=values,
        )

    gen = _generate_checked(
        llm_client,
        build_l1_prompt(packet, domain_hint=domain_hint, previous_nodes=previous_nodes, max_tokens=max_prompt_tokens),
        lambda note: build_l1_prompt(
            packet,
            domain_hint=domain_hint,
            previous_nodes=None,
            max_tokens=_retry_budget(max_prompt_tokens, note),
            include_peek=False,
        ),
        defects_of,
        check_quality,
    )
    if not review:
        return gen
    prompt = build_review_prompt(
        gen.node,
        source_label="CODE BLOCK",
        source=packet.raw_code,
        scope=packet.spine_header,
        values=values,
        max_tokens=max_prompt_tokens,
    )
    return _review_draft(llm_client, gen, prompt, defects_of)


def generate_higher_node(
    llm_client: LLMClient,
    *,
    target_id: str,
    level: int,
    child_nodes: list[DigestNode],
    domain_hint: str,
    previous_summary: str,
    forthcoming_summary: str,
    context: list[str],
    max_prompt_tokens: int,
    check_quality: bool,
    is_root: bool = False,
    review: bool = True,
) -> Generated:
    """Generate a Level 2+ node from child_nodes, retrying once if its summary is defective, then review it.

    context: the sibling summaries the copy check compares against. The retry drops the sibling summaries
    and tells the model why its answer was rejected. is_root selects the whole-file prompt. The review asks
    the model to critique its answer against the child summaries and fix what is wrong, missing or vague.
    """
    children = [c.summary_intent for c in child_nodes]

    def defects_of(n: DigestNode, sys_p: str) -> list[str]:
        return summary_defects(
            n.summary_intent,
            system_prompt=sys_p,
            context=context,
            children=children,
            source_text="\n".join(children),
            items=node_items(n),
        )

    gen = _generate_checked(
        llm_client,
        build_higher_level_prompt(
            target_block_id=target_id,
            level=level,
            child_nodes=child_nodes,
            domain_hint=domain_hint,
            previous_summary=previous_summary,
            forthcoming_summary=forthcoming_summary,
            max_tokens=max_prompt_tokens,
            is_root=is_root,
        ),
        lambda note: build_higher_level_prompt(
            target_block_id=target_id,
            level=level,
            child_nodes=child_nodes,
            domain_hint=domain_hint,
            max_tokens=_retry_budget(max_prompt_tokens, note),
            is_root=is_root,
        ),
        defects_of,
        check_quality,
    )
    if not review:
        return gen
    prompt = build_review_prompt(
        gen.node,
        source_label="CHILD BLOCK SUMMARIES",
        source=render_children(child_nodes),
        scope="This block is the whole file." if is_root else "",
        max_tokens=max_prompt_tokens,
    )
    return _review_draft(llm_client, gen, prompt, defects_of)


def compute_parent_hash(child_nodes: list[dict[str, Any]]) -> str:
    """Concatenate content_hash and summary_intent of children to compute parent content hash."""
    combined = "".join(f"{c['content_hash']}:{c['summary_intent']}" for c in child_nodes)
    return hashlib.sha256(combined.encode("utf-8")).hexdigest()


def compute_batch_hash(child_nodes: list[dict[str, Any]], is_root: bool) -> str:
    """Cache key of a Level 2+ node. The root is written with its own prompt, so it never shares a key with a
    non-root parent of the same children (e.g. after deleting code turns a former L2 batch into the whole file).
    """
    p_hash = compute_parent_hash(child_nodes)
    return hashlib.sha256(f"root:{p_hash}".encode()).hexdigest() if is_root else p_hash


# Bump whenever slicing, coalescing, spine rendering, content hashing, symbol extraction/matching, or token
# estimation changes, so digests made by the old algorithm are not served as complete or reused as cache.
# tests/test_regression_digest_versions_golden.py fails until this is bumped after such a change.
DIGEST_ALGORITHM_VERSION = "3"  # 3: root content hash is distinct from a non-root parent of the same children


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
    review: bool = False,
) -> str:
    """Hash every setting that changes digest output, so caches never mix results from different generators.

    Reviewed digests get their own fingerprint; unreviewed ones keep the fingerprint they had before the
    review pass existed, so existing caches stay valid.
    """
    descriptor = {
        "client": describe_llm_client(llm_client),
        "prompt_format": PROMPT_FORMAT_VERSION,
        "digest_algorithm": DIGEST_ALGORITHM_VERSION,
        "system_prompts": hashlib.sha256(f"{SYSTEM_PROMPT_L1}\0{SYSTEM_PROMPT_L2_PLUS}\0{SYSTEM_PROMPT_ROOT}".encode()).hexdigest(),
        "language": language,
        "domain_hint": domain_hint or "",
        "max_active_tokens": max_active_tokens,
        "max_prompt_tokens": max_prompt_tokens,
    }
    if review:
        descriptor["review"] = {
            "format": REVIEW_FORMAT_VERSION,
            "system_prompt": hashlib.sha256(SYSTEM_PROMPT_REVIEW.encode()).hexdigest(),
        }
    return hashlib.sha256(json.dumps(descriptor, sort_keys=True).encode("utf-8")).hexdigest()


# Hierarchy shape. Batches hold MIN..MAX children (the last batch of a level may hold fewer).
# A batch may end after a child whose boundary hash is 0 mod BOUNDARY_MODULUS (content-defined chunking),
# so batches typically close after ~4-5 children. The cap is kept well above that average: batches forced
# closed by the cap are position-dependent, and runs of them let one insertion re-shape many neighbours.
# Tuned on randomized insert/delete/modify edits: with these values an edit re-digests on average about
# one node per level above the edited slice (the minimum), versus most of the tree with fixed batches of 6.
MAX_BATCH_SIZE = 10
MIN_BATCH_SIZE = 2
BOUNDARY_MODULUS = 4


def _is_content_boundary(item: dict[str, Any], level: int) -> bool:
    """Content-defined chunk boundary: depends only on the item itself, never on its position.

    Uses the item's boundary_key (the content hash of its last L1 descendant) rather than its own hash:
    a node's own hash changes whenever anything beneath it is edited, which would move boundaries and
    re-shape neighbouring batches. Salting with the level keeps boundaries independent across levels.
    """
    key = item.get("boundary_key") or item["content_hash"]
    digest = hashlib.sha256(f"{level}:{key}".encode()).hexdigest()
    return int(digest[:8], 16) % BOUNDARY_MODULUS == 0


def _scope_units(items: list[dict[str, Any]], level: int) -> list[list[dict[str, Any]]]:
    """Split consecutive L1 items into scope-aligned units of at most MAX_BATCH_SIZE items.

    Items are grouped by their outermost spine ancestor (function, class, or taken branch). A group that
    is too large is split by the next-deeper ancestor; a large group with no deeper structure (e.g. one
    long function body) is split by content-defined chunking. Items at the current scope's top level
    become single-item units. Iterative, because spines of deeply nested code can be thousands deep.
    """
    units: list[list[dict[str, Any]]] = []
    # LIFO work stack of ("split", items, depth) and ("unit", items, -1) tasks. Each split's results are
    # pushed in reverse, so units are emitted in source order.
    stack: list[tuple[str, list[dict[str, Any]], int]] = [("split", items, 0)]
    while stack:
        kind, group_items, depth = stack.pop()
        if kind == "unit":
            units.append(group_items)
            continue

        groups: list[tuple[str | None, list[dict[str, Any]]]] = []
        for it in group_items:
            path = it.get("scope_path") or ()
            key = path[depth] if len(path) > depth else None
            if key is not None and groups and groups[-1][0] == key:
                groups[-1][1].append(it)
            else:
                groups.append((key, [it]))

        tasks: list[tuple[str, list[dict[str, Any]], int]] = []
        for key, g in groups:
            if key is None or len(g) <= MAX_BATCH_SIZE:
                tasks.append(("unit", g, -1))
            elif any(len(it.get("scope_path") or ()) > depth + 1 for it in g):
                tasks.append(("split", g, depth + 1))
            else:
                tasks.extend(("unit", chunk, -1) for chunk in _pack_units([[it] for it in g], level))
        stack.extend(reversed(tasks))
    return units


def _pack_units(units: list[list[dict[str, Any]]], level: int) -> list[list[dict[str, Any]]]:
    """Pack consecutive units (never splitting one) into batches of at most MAX_BATCH_SIZE children.

    A batch closes when the next unit would not fit, or once it holds MIN_BATCH_SIZE+ children and its last
    unit ends on a content-defined boundary. Because boundaries depend on content rather than position,
    inserting or deleting a unit only re-shapes the batches around it, not every batch after it.
    """
    batches: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for unit in units:
        if current and len(current) + len(unit) > MAX_BATCH_SIZE:
            batches.append(current)
            current = []
        current.extend(unit)
        if len(current) >= MIN_BATCH_SIZE and _is_content_boundary(unit[-1], level):
            batches.append(current)
            current = []
    if current:
        batches.append(current)
    return batches


def plan_level_batches(items: list[dict[str, Any]], level: int) -> list[list[dict[str, Any]]]:
    """Group the nodes of one level into the batches that become the next level's nodes.

    `level` is the level being built (2 = group L1 slices). L2 batches follow code structure (whole
    functions/classes/branches where they fit); higher levels use content-defined chunking. A level with
    at most MAX_BATCH_SIZE nodes collapses into a single batch: the root.
    """
    if len(items) <= MAX_BATCH_SIZE:
        return [list(items)]
    if level == 2:
        return _pack_units(_scope_units(items, level), level)
    return _pack_units([[it] for it in items], level)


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
    review: bool = True,
) -> dict[str, Any]:
    """Execute the full HASCD digestion pipeline with content-addressable incremental caching.

    review (default on): after each node is generated, a second LLM call critiques it against its source (code
    at L1, child summaries above) and returns an improved node. Roughly doubles LLM calls. Never applied to
    template clients (mock, static), which have nothing to review.
    """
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
        raise NoCodeToDigestError(f"No code slices produced for file (only comments or blank lines?): {file_path}")

    review = review and not getattr(llm_client, "templated_summaries", False)
    generator_fingerprint = compute_generator_fingerprint(
        llm_client,
        language=profile.name,
        domain_hint=domain_hint,
        max_active_tokens=max_active_tokens,
        max_prompt_tokens=max_prompt_tokens,
        review=review,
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
        return {
            "l1_hits": len(slices),
            "l1_misses": 0,
            "higher_hits": 0,
            "higher_misses": 0,
            "summary_retries": 0,
            "summary_reviews": 0,
            "summary_corrections": 0,
            "unreliable_summaries": db.count_unreliable_nodes(current_snap_id),
            "max_level": db.get_max_level(current_snap_id),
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

    run = _DigestRun(
        db=db,
        llm_client=llm_client,
        snapshot_id=current_snap_id,
        prev_snapshot_id=prev_snap_id,
        provenance=provenance,
        domain_hint=domain_hint,
        max_prompt_tokens=max_prompt_tokens,
        force=force,
        review=review,
        # The root node spans the whole file, so every line (including a leading `<?php`, file header
        # comments, or trailing comments outside any code block) resolves to at least the root.
        file_line_count=max(1, source_bytes.count(b"\n") + (0 if source_bytes.endswith(b"\n") else 1)),
    )

    usage_before = usage_snapshot(llm_client)

    # Level 1, then Level 2 to Root Synthesis
    current_level_items = run.digest_level1(packets)
    curr_level = 2
    while len(current_level_items) > 1:
        current_level_items = run.digest_higher_level(current_level_items, curr_level)
        curr_level += 1

    if force:
        db.prune_stale_nodes(current_snap_id, run.valid_block_ids)

    root_node_info = db.get_root_summary(current_snap_id)
    usage_after = usage_snapshot(llm_client)
    return {
        **run.counts,
        "llm_usage": {
            k: usage_after[k].minus(usage_before[k]).as_dict() for k in USAGE_KINDS if k in usage_after
        },
        "unreliable_summaries": db.count_unreliable_nodes(current_snap_id),
        "max_level": curr_level - 1,
        "snapshot_id": current_snap_id,
        "root_summary": root_node_info["summary_intent"] if root_node_info else "",
        "provenance": provenance,
        "language": profile.name,
    }


def _node_from_cache(cached: dict[str, Any], block_id: str, level: int, source_anchors: list[str]) -> DigestNode:
    """Rebuild a DigestNode from a cached digest_nodes row under its new block id and anchors."""
    return DigestNode(
        block_id=block_id,
        level=level,
        source_anchors=source_anchors,
        preconditions=json.loads(cached["preconditions_json"]),
        inputs_and_state_reads=json.loads(cached["inputs_reads_json"]),
        mutations_and_side_effects=json.loads(cached["mutations_effects_json"]),
        cross_references=json.loads(cached["cross_refs_json"]),
        summary_intent=cached["summary_intent"],
    )


class _DigestRun:
    """One digest of one file snapshot: generates or reuses every node, level by level, and counts the work."""

    def __init__(
        self,
        *,
        db: DigestDatabase,
        llm_client: LLMClient,
        snapshot_id: int,
        prev_snapshot_id: int | None,
        provenance: dict[str, Any],
        domain_hint: str,
        max_prompt_tokens: int,
        force: bool,
        file_line_count: int,
        review: bool = True,
    ) -> None:
        self.db = db
        self.llm_client = llm_client
        self.snapshot_id = snapshot_id
        self.prev_snapshot_id = prev_snapshot_id
        self.provenance = provenance
        self.domain_hint = domain_hint
        self.max_prompt_tokens = max_prompt_tokens
        self.force = force
        self.file_line_count = file_line_count
        # Template-based clients (mock, static) repeat their wording by design; only real models' summaries
        # are checked for defects (see summary_defects) and retried.
        self.check_quality = not getattr(llm_client, "templated_summaries", False)
        self.review = review
        self.valid_block_ids: set[str] = set()
        self.counts = {
            "l1_hits": 0,
            "l1_misses": 0,
            "higher_hits": 0,
            "higher_misses": 0,
            "summary_retries": 0,
            "summary_reviews": 0,
            "summary_corrections": 0,
        }

    def load_level_cache(self, level: int) -> dict[str, dict[str, Any]]:
        """Reusable nodes for `level`, keyed by content hash.

        Sources: the previous complete snapshot from the same generator (incremental re-digest), then the
        current snapshot itself, which holds every node saved before an earlier run of this exact digest
        failed or was interrupted (resume). Nothing is reused under --force.
        """
        cache: dict[str, dict[str, Any]] = {}
        if self.force:
            return cache
        if self.prev_snapshot_id is not None:
            for row in self.db.get_nodes_by_level(self.prev_snapshot_id, level):
                cache[row["content_hash"]] = row
        for row in self.db.get_nodes_by_level(self.snapshot_id, level):
            cache[row["content_hash"]] = row
        return cache

    def node_line_range(self, line_start: int, line_end: int, is_root: bool) -> tuple[int, int]:
        """Stored line range of a node: its children's span, or the whole file for the root."""
        return (1, max(self.file_line_count, line_end)) if is_root else (line_start, line_end)

    def _count_generation(self, gen: Generated) -> None:
        self.counts["summary_retries"] += gen.retries
        self.counts["summary_reviews"] += int(gen.reviewed)
        self.counts["summary_corrections"] += int(bool(gen.issues))

    # -- Level 1 ---------------------------------------------------------------------------------------------

    def digest_level1(self, packets: list[SlicePacket]) -> list[dict[str, Any]]:
        """Digest every slice (from cache or the LLM) and return the Level 1 items for batching."""
        l1_cache = self.load_level_cache(1)
        is_single_block_file = len(packets) == 1
        items: list[dict[str, Any]] = []
        completed: list[DigestNode] = []
        for packet in packets:
            self.valid_block_ids.add(packet.block_id)
            node, eff_commit, eff_time = self._digest_packet(packet, l1_cache, completed[-2:], is_single_block_file)
            completed.append(node)
            items.append({
                "block_id": node.block_id,
                "level": 1,
                "content_hash": packet.content_hash,
                "line_start": packet.line_start,
                "line_end": packet.line_end,
                "summary_intent": node.summary_intent,
                "last_modified_commit": eff_commit,
                "last_modified_time": eff_time,
                "scope_path": packet.scope_path,
                "boundary_key": packet.content_hash,
                "node": node,
            })
        return items

    def _digest_packet(
        self,
        packet: SlicePacket,
        l1_cache: dict[str, dict[str, Any]],
        previous_nodes: list[DigestNode],
        is_root: bool,
    ) -> tuple[DigestNode, str, str]:
        """Reuse or generate one slice's node, save it, and return it with its effective (commit, time)."""
        anchors = [f"L{packet.line_start}-L{packet.line_end}"]
        cached = l1_cache.get(packet.content_hash)
        if cached is not None:
            node = _node_from_cache(cached, packet.block_id, 1, anchors)
            eff_commit = cached.get("last_modified_commit") or packet.last_modified_commit
            eff_time = cached.get("last_modified_time") or packet.last_modified_time
            flags = _stored_flags(cached)
            self.counts["l1_hits"] += 1
        else:
            gen = generate_l1_node(
                self.llm_client,
                packet,
                domain_hint=self.domain_hint,
                previous_nodes=previous_nodes,
                max_prompt_tokens=self.max_prompt_tokens,
                check_quality=self.check_quality,
                review=self.review,
            )
            node, flags = gen.node, gen.unresolved
            self._count_generation(gen)
            node.block_id = packet.block_id
            node.level = 1
            node.source_anchors = anchors
            eff_commit = packet.last_modified_commit
            eff_time = packet.last_modified_time
            self.counts["l1_misses"] += 1

        line_start, line_end = self.node_line_range(packet.line_start, packet.line_end, is_root)
        self.db.save_digest_node(
            self.snapshot_id,
            node,
            content_hash=packet.content_hash,
            line_start=line_start,
            line_end=line_end,
            last_commit=eff_commit,
            last_time=eff_time,
            is_root=is_root,
            code_text=packet.raw_code,
            quality_flags=flags,
        )
        return node, eff_commit, eff_time

    # -- Level 2 and above -------------------------------------------------------------------------------------

    def digest_higher_level(self, items: list[dict[str, Any]], level: int) -> list[dict[str, Any]]:
        """Batch one level's items and digest each batch into a node of `level`; return the new items."""
        cache = self.load_level_cache(level)
        batches = plan_level_batches(items, level)
        is_root = len(batches) == 1
        next_items: list[dict[str, Any]] = []
        for b_idx, batch in enumerate(batches, start=1):
            next_batch = batches[b_idx] if b_idx < len(batches) else []
            prev_summary = next_items[-1]["summary_intent"] if next_items else ""
            next_items.append(self._digest_batch(batch, f"L{level}_B{b_idx:03d}", level, is_root, cache, prev_summary, next_batch))
        return next_items

    def _digest_batch(
        self,
        batch: list[dict[str, Any]],
        target_id: str,
        level: int,
        is_root: bool,
        cache: dict[str, dict[str, Any]],
        prev_summary: str,
        next_batch: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Reuse or generate the parent node of one batch, save it, and return it as an item of `level`."""
        self.valid_block_ids.add(target_id)
        p_hash = compute_batch_hash(batch, is_root=is_root)
        line_start, line_end = self.node_line_range(
            min(c["line_start"] for c in batch), max(c["line_end"] for c in batch), is_root
        )
        child_ids = [c["block_id"] for c in batch]
        batch_commit, batch_time = _select_latest_provenance(
            batch, self.provenance["git_commit_hash"], self.provenance["git_commit_time"]
        )

        cached = cache.get(p_hash)
        if cached is not None:
            node = _node_from_cache(cached, target_id, level, child_ids)
            eff_commit = cached.get("last_modified_commit") or batch_commit
            eff_time = cached.get("last_modified_time") or batch_time
            flags = _stored_flags(cached)
            self.counts["higher_hits"] += 1
        else:
            forth_summary = "; ".join(
                f"{c['block_id']}: {c['summary_intent']}" for c in next_batch if c.get("summary_intent")
            )[:360]
            gen = generate_higher_node(
                self.llm_client,
                target_id=target_id,
                level=level,
                child_nodes=[c["node"] for c in batch],
                domain_hint=self.domain_hint,
                previous_summary=prev_summary,
                forthcoming_summary=forth_summary,
                context=[prev_summary] + [c.get("summary_intent", "") for c in next_batch],
                max_prompt_tokens=self.max_prompt_tokens,
                check_quality=self.check_quality,
                is_root=is_root,
                review=self.review,
            )
            node, flags = gen.node, gen.unresolved
            self._count_generation(gen)
            node.block_id = target_id
            node.level = level
            node.source_anchors = child_ids
            eff_commit, eff_time = batch_commit, batch_time
            self.counts["higher_misses"] += 1

        self.db.save_digest_node(
            self.snapshot_id,
            node,
            content_hash=p_hash,
            line_start=line_start,
            line_end=line_end,
            last_commit=eff_commit,
            last_time=eff_time,
            is_root=is_root,
            quality_flags=flags,
        )
        return {
            "block_id": target_id,
            "level": level,
            "content_hash": p_hash,
            "line_start": line_start,
            "line_end": line_end,
            "summary_intent": node.summary_intent,
            "last_modified_commit": eff_commit,
            "last_modified_time": eff_time,
            "boundary_key": batch[-1].get("boundary_key") or batch[-1]["content_hash"],
            "node": node,
        }
