"""Pass 1 CST boundary slicer and AST Spine renderer for HASCD."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import tree_sitter
import tree_sitter_javascript

from hascd.language_profiles import LanguageProfile, PROFILES

if TYPE_CHECKING:
    from tree_sitter import Node


@dataclass
class SlicePacket:
    """Internal slice packet produced deterministically before any LLM calls."""

    block_id: str                 # e.g., "L1_B014"
    language: str                 # "php", "javascript", "c", "cpp"
    line_start: int               # 1-based inclusive start line in source file
    line_end: int                 # 1-based inclusive end line in source file
    raw_code: str                 # Raw source text of the active slice
    spine_header: str             # Rendered ancestor conditions + folded sibling markers
    forthcoming_peek: str         # First 10-15 lines of the next slice (B_{i+1})
    referenced_symbols: list[str] # Matched file symbols used inside this slice
    content_hash: str             # SHA-256 of (line-stripped spine_header + normalized raw_code)
    last_modified_commit: str     # Git commit SHA that last touched [line_start..line_end]
    last_modified_time: str       # ISO-8601 timestamp of last_modified_commit


def estimate_tokens(text: str) -> int:
    """Estimate token count using fast heuristic max(1, len(text) // 4)."""
    return max(1, len(text) // 4)


def compute_l1_hash(spine_header: str, raw_code: str) -> str:
    """Compute line-drift immune SHA-256 content hash by stripping line tags from spine header."""
    cleaned = re.sub(r"\[L\d+(?:-L\d+)?\]", "", spine_header)
    cleaned = re.sub(r"Lines \d+-\d+", "Lines X-Y", cleaned)
    cleaned = re.sub(r"L1_B\d+", "L1_BXXX", cleaned)
    # Normalize trailing whitespace and empty lines
    cleaned_lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    cleaned_spine = "\n".join(cleaned_lines)
    raw_normalized = raw_code.strip()
    return hashlib.sha256((cleaned_spine + "\n" + raw_normalized).encode("utf-8")).hexdigest()


def slice_cst(
    root_node: Node,
    source_bytes: bytes,
    profile: LanguageProfile,
    max_tokens: int = 900,
) -> list[dict[str, Any]]:
    """Slice the CST along statement/block boundaries into buckets of <= max_tokens."""
    slices: list[dict[str, Any]] = []

    def make_slice_dict(nodes: list[Node], start_byte: int, end_byte: int) -> dict[str, Any]:
        raw = source_bytes[start_byte:end_byte].decode("utf-8", errors="replace")
        # Compute 1-based line numbers from byte positions
        line_start = source_bytes[:start_byte].count(b"\n") + 1
        line_end = source_bytes[:end_byte].count(b"\n") + 1
        if end_byte > start_byte and source_bytes[end_byte - 1 : end_byte] == b"\n":
            # If slice ends exactly on a newline, line_end was counted as next line
            line_end = max(line_start, line_end - 1)
        return {
            "ast_nodes": nodes,
            "start_byte": start_byte,
            "end_byte": end_byte,
            "line_start": line_start,
            "line_end": line_end,
            "raw_code": raw,
        }

    def process_group(node_list: list[Node]) -> None:
        bucket: list[Node] = []
        bucket_tokens = 0
        bucket_start = 0

        for node in node_list:
            if node.type in ("php_tag", "comment"):
                continue

            node_text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")
            tokens = estimate_tokens(node_text)

            # Check if this single node exceeds max_tokens
            if tokens > max_tokens:
                # Flush existing bucket first
                if bucket:
                    slices.append(make_slice_dict(bucket, bucket_start, bucket[-1].end_byte))
                    bucket = []
                    bucket_tokens = 0

                # Descend into the oversized node
                descend_node(node)
            else:
                if bucket and (bucket_tokens + tokens > max_tokens):
                    slices.append(make_slice_dict(bucket, bucket_start, bucket[-1].end_byte))
                    bucket = [node]
                    bucket_tokens = tokens
                    bucket_start = node.start_byte
                else:
                    if not bucket:
                        bucket_start = node.start_byte
                    bucket.append(node)
                    bucket_tokens += tokens

        if bucket:
            slices.append(make_slice_dict(bucket, bucket_start, bucket[-1].end_byte))

    def descend_node(node: Node) -> None:
        node_text = source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

        # Special PHP inline JS sub-slicing
        if profile.name == "php" and node.type in ("text", "inline_html") and "<script" in node_text.lower():
            # If text node contains <script>, delegate inner JS
            script_m = re.search(r"<script[^>]*>([\s\S]*?)</script>", node_text, re.IGNORECASE)
            if script_m:
                js_code = script_m.group(1).encode("utf-8")
                js_lang = tree_sitter.Language(tree_sitter_javascript.language())
                js_parser = tree_sitter.Parser(js_lang)
                js_tree = js_parser.parse(js_code)
                js_profile = PROFILES["javascript"]

                js_slices = slice_cst(js_tree.root_node, js_code, js_profile, max_tokens=max_tokens)
                if js_slices:
                    script_start_byte = node.start_byte + script_m.start(1)
                    for js_sl in js_slices:
                        abs_start = script_start_byte + js_sl["start_byte"]
                        abs_end = script_start_byte + js_sl["end_byte"]
                        slices.append(make_slice_dict(js_sl.get("ast_nodes", [node]), abs_start, abs_end))
                    return

        # If node has children, descend into them
        if node.children:
            # If branch node, descend into its children to preserve statement boundaries
            process_group(list(node.children))
        else:
            # Cannot be split further; emit as single slice
            slices.append(make_slice_dict([node], node.start_byte, node.end_byte))

    # Initiate top-level CST traversal
    if root_node.children:
        process_group(list(root_node.children))
    else:
        slices.append(make_slice_dict([root_node], root_node.start_byte, root_node.end_byte))

    # Filter out empty or whitespace-only slices if any, and sort by start_byte
    cleaned_slices: list[dict[str, Any]] = []
    for s in slices:
        if s["raw_code"].strip():
            cleaned_slices.append(s)

    cleaned_slices.sort(key=lambda s: s["start_byte"])

    # Coalesce micro-slices (pure syntax delimiters and detached branch headers)
    coalesced_slices = coalesce_slices(cleaned_slices, source_bytes, max_tokens=max_tokens)

    # Assign sequential block IDs: L1_B001, L1_B002, ...
    for idx, s in enumerate(coalesced_slices, start=1):
        s["block_id"] = f"L1_B{idx:03d}"

    return coalesced_slices


def coalesce_slices(
    slices: list[dict[str, Any]],
    source_bytes: bytes,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Coalesce micro-slices (isolated syntax delimiters and detached branch headers) into adjacent blocks."""
    if not slices:
        return []

    # Pass 1: Merge isolated closing delimiters (e.g., '}', '};', ');') backward into previous slice
    merged: list[dict[str, Any]] = []
    for s in slices:
        txt = s["raw_code"].strip()
        if txt in ("}", "};", ");") and merged:
            prev = merged[-1]
            prev["end_byte"] = s["end_byte"]
            prev["line_end"] = s["line_end"]
            prev["raw_code"] = source_bytes[prev["start_byte"] : prev["end_byte"]].decode("utf-8", errors="replace")
            prev["ast_nodes"].extend(s["ast_nodes"])
        else:
            merged.append(s)

    # Pass 2: Merge micro-headers or tiny fragments (tokens < 30) forward into next slice if within token budget
    final_slices: list[dict[str, Any]] = []
    i = 0
    while i < len(merged):
        curr = merged[i]
        curr_tokens = estimate_tokens(curr["raw_code"])
        txt = curr["raw_code"].strip()

        is_micro_header = curr_tokens < 30 and (
            txt.startswith("if") or txt.startswith("{") or txt == "{" or len(txt.splitlines()) <= 2
        )

        if is_micro_header and i + 1 < len(merged):
            nxt = merged[i + 1]
            nxt_tokens = estimate_tokens(nxt["raw_code"])
            if curr_tokens + nxt_tokens <= max_tokens * 1.35:
                nxt["start_byte"] = curr["start_byte"]
                nxt["line_start"] = curr["line_start"]
                nxt["raw_code"] = source_bytes[nxt["start_byte"] : nxt["end_byte"]].decode("utf-8", errors="replace")
                nxt["ast_nodes"] = curr["ast_nodes"] + nxt["ast_nodes"]
                i += 1
                continue

        final_slices.append(curr)
        i += 1

    return final_slices


def render_spine_for_slice(
    target_slice: dict[str, Any],
    all_slices: list[dict[str, Any]],
    source_bytes: bytes,
    profile: LanguageProfile,
) -> str:
    """Render the active AST Spine (ancestor scopes + folded sibling markers) and assembled window."""
    source_text = source_bytes.decode("utf-8", errors="replace")
    source_lines = source_text.splitlines()

    # 1. Walk parent pointers to collect ancestor scopes & branches
    ancestors: list[Node] = []
    ast_nodes: list[Node] = target_slice.get("ast_nodes", [])
    first_node = ast_nodes[0] if ast_nodes else None

    if first_node:
        curr = first_node.parent
        prev_child = first_node
        while curr:
            if curr.type in profile.scope_roots or curr.type in profile.branch_nodes:
                # If curr is an if_statement and traversal came up through its alternative branch,
                # suppress rendering curr's 'if (...) condition' as an active ancestor condition,
                # since the alternative (elseif / else) branch was taken instead.
                is_alt_branch = (
                    curr.type == "if_statement"
                    and (
                        prev_child == curr.child_by_field_name("alternative")
                        or prev_child.type in ("else_if_clause", "else_clause")
                    )
                )
                if not is_alt_branch:
                    ancestors.append(curr)
            prev_child = curr
            curr = curr.parent

    # Reverse to obtain top-down order (root down to active parent)
    ancestors.reverse()

    # 2. Render ancestor header lines
    rendered_headers: list[str] = []
    for anc in ancestors:
        row = anc.start_point.row
        line = source_lines[row] if row < len(source_lines) else ""
        # Keep indentation and condition header
        header_line = f"{line.rstrip()} [L{row + 1}]"
        rendered_headers.append(header_line)

    # 3. Add folded sibling markers for preceding slices if any
    target_idx = all_slices.index(target_slice) if target_slice in all_slices else 0
    folded_markers: list[str] = []
    if target_idx > 0:
        first_b = all_slices[0]["block_id"]
        last_b = all_slices[target_idx - 1]["block_id"]
        first_l = all_slices[0]["line_start"]
        last_l = all_slices[target_idx - 1]["line_end"]
        ref_blocks = f"{first_b}..{last_b}" if first_b != last_b else first_b
        folded_markers.append(f"// ... [Lines {first_l}-{last_l} folded -> See {ref_blocks}] ...")

    # Assemble spine header
    spine_body_lines: list[str] = []
    if rendered_headers:
        spine_body_lines.extend(rendered_headers)
    if folded_markers:
        # Indent folded markers slightly inside ancestor scope if headers exist
        indent = "  " if rendered_headers else ""
        for fm in folded_markers:
            spine_body_lines.append(f"{indent}{fm}")

    if not spine_body_lines:
        spine_body_lines.append("// [File Root Scope]")

    rendered_spine = "\n".join(spine_body_lines)
    spine_header = f"// === AST SPINE (ACTIVE SCOPE PATH) ===\n{rendered_spine}"

    # 4. Forthcoming peek (Next 12 lines from B_{i+1})
    if target_idx + 1 < len(all_slices):
        next_code = all_slices[target_idx + 1]["raw_code"]
        peek_lines = next_code.splitlines()[:12]
        forthcoming_peek = "\n".join(peek_lines)
    else:
        forthcoming_peek = "// [End of file]"

    raw_code = target_slice["raw_code"]
    block_id = target_slice["block_id"]
    l_start = target_slice["line_start"]
    l_end = target_slice["line_end"]

    assembled_window = (
        f"{spine_header}\n"
        f"// >>> ACTIVE BLOCK START [{block_id}: L{l_start}-L{l_end}] <<<\n"
        f"{raw_code}\n"
        f"// >>> ACTIVE BLOCK END [{block_id}] <<<\n"
        f"// >>> FORTHCOMING EDGE PEEK (Next 12 lines) <<<\n"
        f"{forthcoming_peek}"
    )
    return assembled_window


def create_slice_packets(
    slices: list[dict[str, Any]],
    source_bytes: bytes,
    profile: LanguageProfile,
    all_symbols: list[dict[str, Any]],
    git_commit: str = "UNTRACKED",
    git_time: str = "",
) -> list[SlicePacket]:
    """Assemble deterministic SlicePacket instances for all slices in Pass 1."""
    from hascd.symbol_indexer import match_symbols_for_slice

    packets: list[SlicePacket] = []
    for idx, s in enumerate(slices):
        spine_window = render_spine_for_slice(s, slices, source_bytes, profile)
        # Extract the spine header section before ACTIVE BLOCK START
        spine_header = spine_window.split("// >>> ACTIVE BLOCK START")[0].strip()

        # Forthcoming edge peek
        if idx + 1 < len(slices):
            next_code = slices[idx + 1]["raw_code"]
            forthcoming_peek = "\n".join(next_code.splitlines()[:12])
        else:
            forthcoming_peek = "// [End of file]"

        ref_symbols = match_symbols_for_slice(s["raw_code"], all_symbols)
        c_hash = compute_l1_hash(spine_header, s["raw_code"])

        packets.append(
            SlicePacket(
                block_id=s["block_id"],
                language=profile.name,
                line_start=s["line_start"],
                line_end=s["line_end"],
                raw_code=s["raw_code"],
                spine_header=spine_header,
                forthcoming_peek=forthcoming_peek,
                referenced_symbols=ref_symbols,
                content_hash=c_hash,
                last_modified_commit=git_commit,
                last_modified_time=git_time,
            )
        )

    return packets
