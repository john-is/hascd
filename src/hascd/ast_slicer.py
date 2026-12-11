# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Pass 1 CST boundary slicer and AST Spine renderer for HASCD."""

from __future__ import annotations

import hashlib
import re
from bisect import bisect_left
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import tree_sitter
import tree_sitter_javascript

from hascd.language_profiles import PROFILES, LanguageProfile

if TYPE_CHECKING:
    from tree_sitter import Node


@dataclass
class SlicePacket:
    """Internal slice packet produced deterministically before any LLM calls."""

    block_id: str                 # e.g., "L1_B014"
    language: str                 # "php", "javascript", "typescript", "tsx", "python", "c", "cpp"
    line_start: int               # 1-based inclusive start line in source file
    line_end: int                 # 1-based inclusive end line in source file
    raw_code: str                 # Raw source text of the active slice
    spine_header: str             # Rendered ancestor conditions + folded sibling markers
    forthcoming_peek: str         # First 12 lines of the next slice (B_{i+1})
    referenced_symbols: list[str] # Matched file symbols used inside this slice
    content_hash: str             # SHA-256 of (line-stripped spine_header + normalized raw_code)
    last_modified_commit: str     # Git commit SHA that last touched [line_start..line_end]
    last_modified_time: str       # ISO-8601 timestamp of last_modified_commit
    # Spine ancestors (outermost first) as "type@byte" keys; groups slices by function/class/branch when
    # building Level 2. Only meaningful within one file version; never part of the content hash.
    scope_path: tuple[str, ...] = ()


_SCRIPT_OPEN = b"<script"
_SCRIPT_BLOCK_BYTES_RE = re.compile(rb"(<script\b[^>]*>)([\s\S]*?)(</script>)", re.IGNORECASE)
_PHP_TAG_SPAN_BYTES_RE = re.compile(rb"<\?(?:php|=)?[\s\S]*?\?>", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Estimate token count using fast heuristic max(1, len(text) // 4)."""
    return max(1, len(text) // 4)


def compute_l1_hash(spine_header: str, raw_code: str) -> str:
    """Compute line-drift immune SHA-256 content hash by stripping line tags from spine header."""
    cleaned = re.sub(r"\[L\d+(?:-L\d+)?\]", "", spine_header)
    cleaned = re.sub(r"Lines \d+-\d+", "Lines X-Y", cleaned)
    cleaned = re.sub(r"L1_B\d+(?:\.\.L1_B\d+)?", "L1_BXXX", cleaned)
    cleaned_lines = [line.rstrip() for line in cleaned.splitlines() if line.strip()]
    cleaned_spine = "\n".join(cleaned_lines)
    raw_normalized = raw_code.strip()
    return hashlib.sha256((cleaned_spine + "\n" + raw_normalized).encode("utf-8")).hexdigest()


def _mask_php_preserving_bytes_and_lines(raw_bytes: bytes) -> bytes:
    """Mask inline <?php ... ?> spans with spaces while preserving exact byte length and newlines."""
    def _repl(m: re.Match[bytes]) -> bytes:
        return re.sub(rb"[^\n]", b" ", m.group(0))

    return _PHP_TAG_SPAN_BYTES_RE.sub(_repl, raw_bytes)


@lru_cache(maxsize=8)
def _newline_offsets(source_bytes: bytes) -> list[int]:
    """Byte offsets of every newline in source_bytes (cached per source; bytes cache their own hash)."""
    return [m.start() for m in re.finditer(rb"\n", source_bytes)]


def _newlines_before(source_bytes: bytes, byte_offset: int) -> int:
    """Number of newlines in source_bytes[:byte_offset], in O(log n) instead of O(byte_offset)."""
    return bisect_left(_newline_offsets(source_bytes), byte_offset)


class ParentIndex:
    """O(1) parent lookup for one tree-sitter tree.

    tree-sitter nodes store no parent pointer: `Node.parent` re-descends from the root, costing O(depth)
    per call and O(depth^2) to walk all ancestors. On deeply nested legacy code (thousands of levels)
    that dominates runtime, so the parent map is built once per tree, lazily, in a single pass.
    """

    def __init__(self, root: Node) -> None:
        self._root = root
        self._parents: dict[int, Node] | None = None
        # Per language profile: node.id -> linked list (ancestor, tail) of the spine ancestors strictly
        # above that node, or None. Tails are shared, so memory stays O(nodes) even for deep chains.
        self.ancestor_chains: dict[str, dict[int, tuple[Node, Any] | None]] = {}

    def parent(self, node: Node) -> Node | None:
        if self._parents is None:
            parents: dict[int, Node] = {}
            stack = [self._root]
            while stack:
                n = stack.pop()
                for child in n.children:
                    parents[child.id] = n
                    stack.append(child)
            self._parents = parents
        return self._parents.get(node.id)


def _make_slice_dict(
    source_bytes: bytes,
    nodes: list[Node],
    start_byte: int,
    end_byte: int,
    sub_context: tuple[list[Node], int, LanguageProfile, ParentIndex | None] | None = None,
) -> dict[str, Any]:
    """Construct a slice dictionary with exact 1-based line numbers derived from UTF-8 byte offsets."""
    raw = source_bytes[start_byte:end_byte].decode("utf-8", errors="replace")
    line_start = _newlines_before(source_bytes, start_byte) + 1
    line_end = _newlines_before(source_bytes, end_byte) + 1
    if end_byte > start_byte and source_bytes[end_byte - 1 : end_byte] == b"\n":
        line_end = max(line_start, line_end - 1)
    d: dict[str, Any] = {
        "ast_nodes": list(nodes),
        "start_byte": start_byte,
        "end_byte": end_byte,
        "line_start": line_start,
        "line_end": line_end,
        "raw_code": raw,
    }
    if sub_context is not None:
        d["sub_context"] = sub_context
    return d


_HTML_NODE_TYPES = ("text", "inline_html", "text_interpolation")
_SKIPPED_NODE_TYPES = ("php_tag", "comment")
# A <script> open tag of at most this many tokens is attached to the first JS slice of its body, and a close
# tag of at most CLOSE_TAG_MAX_TOKENS to the last, so the tags stay with the code they delimit.
_OPEN_TAG_MAX_TOKENS = 40
_CLOSE_TAG_MAX_TOKENS = 20


def _collect_raw_slices(
    root_node: Node,
    source_bytes: bytes,
    profile: LanguageProfile,
    max_tokens: int,
) -> list[dict[str, Any]]:
    """Collect raw uncoalesced CST slices without mutating block IDs."""
    return _RawSlicer(source_bytes, profile, max_tokens).collect(root_node)


class _RawSlicer:
    """Buckets a CST into slices of at most max_tokens, descending into oversized nodes.

    PHP templates get special handling: HTML spans holding <script> blocks are split so each script body is
    sliced as JavaScript (with byte offsets mapped back to the PHP file), and an inline <?php ... ?> that cuts a
    <script> span in two is kept together with it.
    """

    def __init__(self, source_bytes: bytes, profile: LanguageProfile, max_tokens: int) -> None:
        self.source = source_bytes
        self.profile = profile
        self.max_tokens = max_tokens
        self.slices: list[dict[str, Any]] = []

    def collect(self, root_node: Node) -> list[dict[str, Any]]:
        parent_index = ParentIndex(root_node)
        if not root_node.children:
            self._emit([root_node], root_node.start_byte, root_node.end_byte)
        else:
            self._walk(root_node)
        for sl in self.slices:
            sl.setdefault("parent_index", parent_index)
        return self.slices

    def _emit(self, nodes: list[Node], start: int, end: int, sub_context: Any = None) -> None:
        self.slices.append(_make_slice_dict(self.source, nodes, start, end, sub_context=sub_context))

    def _walk(self, root_node: Node) -> None:
        """Iterative depth-first driver.

        Each frame is a _process_group generator; descending into an oversized node pushes a new frame, and the
        parent frame resumes exactly where it left off once that finishes. Deeply nested legacy code (e.g.
        thousands of chained string concatenations) would exceed Python's recursion limit otherwise.
        """
        frames: list[Iterator[Node]] = [self._process_group(list(root_node.children))]
        while frames:
            node = next(frames[-1], None)
            if node is None:
                frames.pop()
            elif self._is_php_html_with_script(node) and self._split_php_html_and_scripts(
                [node], node.start_byte, node.end_byte
            ):
                continue
            elif node.children:
                frames.append(self._process_group(list(node.children)))
            else:
                self._emit([node], node.start_byte, node.end_byte)

    def _is_php_html_with_script(self, node: Node) -> bool:
        return (
            self.profile.name == "php"
            and node.type in _HTML_NODE_TYPES
            and _SCRIPT_OPEN in self.source[node.start_byte : node.end_byte].lower()
        )

    # -- Bucketing ---------------------------------------------------------------------------------------

    def _process_group(self, node_list: list[Node]) -> Iterator[Node]:
        """Bucket sibling nodes into slices; yield each oversized node that must be descended into."""
        bucket: list[Node] = []
        bucket_tokens = 0

        for item_nodes in self._group_php_split_scripts(node_list):
            if len(item_nodes) == 1 and item_nodes[0].type in _SKIPPED_NODE_TYPES:
                continue

            span_start = item_nodes[0].start_byte
            span_end = item_nodes[-1].end_byte
            tokens = estimate_tokens(self.source[span_start:span_end].decode("utf-8", errors="replace"))

            # Close the bucket before an oversized item, or when this item would overflow it.
            if bucket and (tokens > self.max_tokens or bucket_tokens + tokens > self.max_tokens):
                self._emit_bucket(bucket)
                bucket, bucket_tokens = [], 0
            if tokens > self.max_tokens:
                yield from self._oversized_item(item_nodes, span_start, span_end)
            else:
                bucket.extend(item_nodes)
                bucket_tokens += tokens

        if bucket:
            self._emit_bucket(bucket)

    def _emit_bucket(self, bucket: list[Node]) -> None:
        self._emit(bucket, bucket[0].start_byte, bucket[-1].end_byte)

    def _oversized_item(self, item_nodes: list[Node], span_start: int, span_end: int) -> Iterator[Node]:
        """Nodes to descend into for an item over max_tokens (a single node, or a PHP+HTML <script> span)."""
        if len(item_nodes) == 1:
            yield item_nodes[0]
        elif not self._split_php_html_and_scripts(item_nodes, span_start, span_end):
            yield from (n for n in item_nodes if n.type not in _SKIPPED_NODE_TYPES)

    # -- PHP: keep a <script> span together when an inline <?php ... ?> splits it -------------------------

    def _group_php_split_scripts(self, node_list: list[Node]) -> list[list[Node]]:
        """Group sibling CST nodes when an inline <?php ... ?> splits a <script>...</script> span."""
        if self.profile.name != "php":
            return [[n] for n in node_list]

        grouped: list[list[Node]] = []
        i = 0
        while i < len(node_list):
            span = self._script_span_from(node_list, i) if self._opens_unclosed_script(node_list[i]) else None
            if span:
                grouped.append(span)
                i += len(span)
            else:
                grouped.append([node_list[i]])
                i += 1
        return grouped

    def _html_lower(self, node: Node) -> bytes | None:
        if node.type not in _HTML_NODE_TYPES:
            return None
        return self.source[node.start_byte : node.end_byte].lower()

    def _opens_unclosed_script(self, node: Node) -> bool:
        """An HTML node whose last <script tag is not closed within the node."""
        low = self._html_lower(node)
        if low is None:
            return False
        last_open = low.rfind(_SCRIPT_OPEN)
        return last_open != -1 and low.rfind(b"</script>") < last_open

    def _closes_script(self, node: Node) -> bool:
        """An HTML node whose last </script> comes after its last <script tag."""
        low = self._html_lower(node)
        if low is None:
            return False
        last_close = low.rfind(b"</script>")
        return last_close != -1 and last_close > low.rfind(_SCRIPT_OPEN)

    def _script_span_from(self, node_list: list[Node], i: int) -> list[Node] | None:
        """node_list[i] plus following siblings up to the node that closes the script, or None if none does."""
        for j in range(i + 1, len(node_list)):
            if self._closes_script(node_list[j]):
                return node_list[i : j + 1]
        return None

    # -- PHP: slice <script> bodies inside HTML spans as JavaScript ----------------------------------------

    def _split_php_html_and_scripts(self, span_nodes: list[Node], span_start: int, span_end: int) -> bool:
        """Split a PHP HTML/template byte span containing <script>...</script> blocks. False if none found."""
        span_start, span_end = self._strip_php_delimiters(span_start, span_end)
        if span_end <= span_start:
            return False

        span_bytes = self.source[span_start:span_end]
        matches = list(_SCRIPT_BLOCK_BYTES_RE.finditer(span_bytes))
        if not matches:
            return False

        js_parser = tree_sitter.Parser(tree_sitter.Language(tree_sitter_javascript.language()))
        anchor = [span_nodes[0]]
        cursor = 0
        for m in matches:
            # Non-whitespace HTML before this <script> tag stays as its own slice.
            if m.start() > cursor and span_bytes[cursor : m.start()].strip():
                self._emit(anchor, span_start + cursor, span_start + m.start())
            self._emit_script_block(m, span_bytes, span_start, anchor, js_parser)
            cursor = m.end()

        # Trailing non-whitespace HTML after the final </script>.
        if cursor < len(span_bytes) and span_bytes[cursor:].strip():
            self._emit(anchor, span_start + cursor, span_end)
        return True

    def _strip_php_delimiters(self, span_start: int, span_end: int) -> tuple[int, int]:
        """Drop a leading '?>' and a trailing '<?php' / '<?' / '<?=' from a text_interpolation span."""
        lead_m = re.match(rb"^\s*\?>", self.source[span_start:span_end])
        if lead_m:
            span_start += lead_m.end()
        trail_m = re.search(rb"<\?(?:php|=)?\s*$", self.source[span_start:span_end], re.IGNORECASE)
        if trail_m:
            span_end = span_start + trail_m.start()
        return span_start, span_end

    def _emit_script_block(
        self,
        m: re.Match[bytes],
        span_bytes: bytes,
        span_start: int,
        anchor: list[Node],
        js_parser: tree_sitter.Parser,
    ) -> None:
        """Emit the JS slices of one <script> block, or the whole block verbatim if its body yields none."""
        js_rel_start, js_rel_end = m.start(2), m.end(2)
        sanitized_js = _mask_php_preserving_bytes_and_lines(span_bytes[js_rel_start:js_rel_end])
        js_slices = self._slice_javascript(sanitized_js, js_parser)

        if not js_slices:
            # Empty or unparseable script block: keep the whole <script>...</script> verbatim.
            if span_bytes[m.start() : m.end()].strip():
                self._emit(anchor, span_start + m.start(), span_start + m.end())
            return

        open_tag_fits = (
            estimate_tokens(span_bytes[m.start() : js_rel_start].decode("utf-8", errors="replace")) <= _OPEN_TAG_MAX_TOKENS
        )
        close_tag_fits = (
            estimate_tokens(span_bytes[js_rel_end : m.end()].decode("utf-8", errors="replace")) <= _CLOSE_TAG_MAX_TOKENS
        )
        js_abs_base = span_start + js_rel_start
        js_profile = PROFILES["javascript"]
        last = len(js_slices) - 1
        for j_idx, js_sl in enumerate(js_slices):
            abs_start = js_abs_base + js_sl["start_byte"]
            abs_end = js_abs_base + js_sl["end_byte"]
            # Attach the <script ...> open tag to the first JS slice and </script> to the last.
            if j_idx == 0 and open_tag_fits:
                abs_start = span_start + m.start()
            if j_idx == last and close_tag_fits:
                abs_end = span_start + m.end()
            sub_context = (js_sl["ast_nodes"], js_abs_base, js_profile, js_sl.get("parent_index"))
            self._emit(anchor, abs_start, abs_end, sub_context=sub_context)

    def _slice_javascript(self, sanitized_js: bytes, js_parser: tree_sitter.Parser) -> list[dict[str, Any]]:
        """Coalesced JS slices of a masked script body (offsets relative to the body), [] if it has no code."""
        if not sanitized_js.strip():
            return []
        js_tree = js_parser.parse(sanitized_js)
        raw = _collect_raw_slices(js_tree.root_node, sanitized_js, PROFILES["javascript"], max_tokens=self.max_tokens)
        raw = [s for s in raw if s["raw_code"].strip()]
        raw.sort(key=lambda s: s["start_byte"])
        return coalesce_slices(raw, sanitized_js, max_tokens=self.max_tokens)


def slice_cst(
    root_node: Node,
    source_bytes: bytes,
    profile: LanguageProfile,
    max_tokens: int = 900,
) -> list[dict[str, Any]]:
    """Slice the CST along statement/block boundaries into buckets of <= max_tokens."""
    raw_slices = _collect_raw_slices(root_node, source_bytes, profile, max_tokens=max_tokens)

    cleaned_slices = [s for s in raw_slices if s["raw_code"].strip()]
    cleaned_slices.sort(key=lambda s: s["start_byte"])

    coalesced_slices = coalesce_slices(cleaned_slices, source_bytes, max_tokens=max_tokens)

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

    closing_delims = {"}", "};", ");", "})", "]);", "</script>", "?>"}

    # Pass 1: Merge isolated closing delimiters backward into previous slice
    merged: list[dict[str, Any]] = []
    for s in slices:
        txt = s["raw_code"].strip()
        if txt in closing_delims and merged:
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

        # Any fragment this small merges forward, not just recognised branch/def headers: loop headers
        # (`for x in xs:`), lone brackets, and assignment targets split from their value (`X =`) are just as
        # meaningless on their own, and each standalone slice would cost an LLM call.
        is_micro_header = curr_tokens < 30 and len(txt.splitlines()) <= 2

        if is_micro_header and i + 1 < len(merged):
            nxt = merged[i + 1]
            nxt_tokens = estimate_tokens(nxt["raw_code"])
            if curr_tokens + nxt_tokens <= max_tokens * 1.35:
                nxt["start_byte"] = curr["start_byte"]
                nxt["line_start"] = curr["line_start"]
                nxt["raw_code"] = source_bytes[nxt["start_byte"] : nxt["end_byte"]].decode("utf-8", errors="replace")
                nxt["ast_nodes"] = curr["ast_nodes"] + nxt["ast_nodes"]
                if "sub_context" not in nxt and "sub_context" in curr:
                    nxt["sub_context"] = curr["sub_context"]
                i += 1
                continue

        final_slices.append(curr)
        i += 1

    # Pass 3: If the very last slice is still a pure delimiter, merge backward
    if len(final_slices) > 1 and final_slices[-1]["raw_code"].strip() in (closing_delims | {"{"}):
        tail = final_slices.pop()
        prev = final_slices[-1]
        prev["end_byte"] = tail["end_byte"]
        prev["line_end"] = tail["line_end"]
        prev["raw_code"] = source_bytes[prev["start_byte"] : prev["end_byte"]].decode("utf-8", errors="replace")
        prev["ast_nodes"].extend(tail["ast_nodes"])

    return final_slices


def _is_suppressed_ancestor(curr: Node, prev_child: Node) -> bool:
    """Return True if curr's primary branch header was NOT taken or is duplicated by prev_child."""
    # 1. JS/TS/C/C++ 'else if (...)': else_clause directly wrapping an if_statement.
    #    Skip else_clause because the nested if_statement either rendered 'else if (...)' (when true)
    #    or was itself skipped because a later 'else' branch was taken.
    if curr.type == "else_clause" and prev_child.type == "if_statement":
        return True

    # 2. Python decorated_definition wrapping function_definition / class_definition:
    #    Avoid duplicate header when the inner function/class definition is already collected.
    if curr.type == "decorated_definition" and prev_child.type in ("function_definition", "class_definition"):
        return True

    # 3. Standard if_statement where traversal came up from an alternative (elseif / elif / else) branch
    if curr.type == "if_statement":
        alt = curr.child_by_field_name("alternative")
        if prev_child == alt or prev_child.type in ("else_if_clause", "else_clause", "elif_clause"):
            return True

    # 4. C/C++ preprocessor conditional directives (#if / #ifdef / #elif) when #elif or #else branch was taken
    if curr.type in ("preproc_if", "preproc_ifdef", "preproc_elif"):
        alt = curr.child_by_field_name("alternative")
        if prev_child == alt or prev_child.type in ("preproc_elif", "preproc_else"):
            return True

    # 5. try_statement when traversal came up from an exception handler / finally / else clause
    return curr.type == "try_statement" and prev_child.type in (
        "catch_clause",
        "except_clause",
        "finally_clause",
        "else_clause",
    )


def _collect_ancestors(
    start_node: Node | None,
    profile: LanguageProfile,
    parent_index: ParentIndex | None = None,
) -> list[Node]:
    """Walk parent pointers upward from start_node, filtering out unsatisfied alternative branches.

    Pass the tree's ParentIndex whenever available; without it each step costs O(depth).
    """
    if start_node is None:
        return []

    def is_spine_ancestor(curr: Node, prev_child: Node) -> bool:
        return (curr.type in profile.scope_roots or curr.type in profile.branch_nodes) and not _is_suppressed_ancestor(
            curr, prev_child
        )

    ancestors: list[Node] = []
    if parent_index is None:
        curr = start_node.parent
        prev_child = start_node
        while curr is not None:
            if is_spine_ancestor(curr, prev_child):
                ancestors.append(curr)
            prev_child = curr
            curr = curr.parent
        ancestors.reverse()
        return ancestors

    # Memoized walk: slices share most of their ancestor chain, so only climb to the first node whose
    # chain is already known, then fill in the chains for the nodes visited on the way back down.
    memo = parent_index.ancestor_chains.setdefault(profile.name, {})
    path: list[Node] = []
    node = start_node
    while node.id not in memo:
        parent = parent_index.parent(node)
        if parent is None:
            memo[node.id] = None
            break
        path.append(node)
        node = parent
    for child in reversed(path):
        parent = parent_index.parent(child)
        assert parent is not None
        tail = memo[parent.id]
        memo[child.id] = (parent, tail) if is_spine_ancestor(parent, child) else tail

    chain = memo[start_node.id]
    while chain is not None:
        ancestors.append(chain[0])
        chain = chain[1]
    ancestors.reverse()
    return ancestors


def _find_body_node(anc: Node, profile: LanguageProfile) -> Node | None:
    """Locate the body/consequence block node of a scope or branch node."""
    for field_name in ("body", "consequence"):
        cand = anc.child_by_field_name(field_name)
        if cand is not None and cand.start_byte > anc.start_byte:
            return cand
    for child in anc.children:
        if child.type in profile.container_nodes and child.start_byte > anc.start_byte:
            return child
    return None


def _format_ancestor_header(
    anc: Node,
    base_byte_offset: int,
    source_bytes: bytes,
    source_lines: list[str],
    profile: LanguageProfile,
) -> tuple[str, int]:
    """Format an ancestor node into a single clean header line with 1-based [L<row>] tag.

    Returns (formatted_header, 1_based_start_line).
    """
    abs_start_byte = base_byte_offset + anc.start_byte
    start_row = _newlines_before(source_bytes, abs_start_byte)
    first_line = source_lines[start_row] if start_row < len(source_lines) else ""
    indent_len = len(first_line) - len(first_line.lstrip())
    indent = first_line[:indent_len]

    body_node = _find_body_node(anc, profile)
    if body_node is not None:
        abs_body_start = base_byte_offset + body_node.start_byte
        body_start_row = _newlines_before(source_bytes, abs_body_start)
        if body_start_row > start_row:
            raw_hdr = source_bytes[abs_start_byte:abs_body_start].decode("utf-8", errors="replace")
            # Collapse multi-line header whitespace while preserving leading indentation
            collapsed = " ".join(part.strip() for part in raw_hdr.splitlines() if part.strip())
            next_char = source_bytes[abs_body_start : abs_body_start + 1]
            if next_char == b"{" and not collapsed.endswith("{"):
                collapsed = f"{collapsed} {{"
            if len(collapsed) > 200:
                collapsed = collapsed[:197] + "..."
            return f"{indent}{collapsed} [L{start_row + 1}]", start_row + 1

    return f"{first_line.rstrip()} [L{start_row + 1}]", start_row + 1


def render_spine_for_slice(
    target_slice: dict[str, Any],
    all_slices: list[dict[str, Any]],
    source_bytes: bytes,
    profile: LanguageProfile,
) -> str:
    """Render the active AST Spine (ancestor scopes + folded sibling markers) and assembled window."""
    source_text = source_bytes.decode("utf-8", errors="replace")
    source_lines = source_text.splitlines()

    # 1. Collect primary language ancestors
    ast_nodes: list[Node] = target_slice.get("ast_nodes", [])
    first_node = ast_nodes[0] if ast_nodes else None
    outer_ancestors = _collect_ancestors(first_node, profile, target_slice.get("parent_index"))

    rendered_headers: list[str] = []
    header_lines: list[int] = []

    for anc in outer_ancestors:
        hdr, l_no = _format_ancestor_header(anc, 0, source_bytes, source_lines, profile)
        rendered_headers.append(hdr)
        header_lines.append(l_no)

    # 2. If slice came from an embedded sub-language (e.g., inline <script> JS inside PHP),
    #    append inner sub-language ancestors mapped to outer file byte & line coordinates.
    sub_ctx = target_slice.get("sub_context")
    if sub_ctx is not None:
        sub_nodes, sub_base_byte, sub_profile = sub_ctx[:3]
        sub_parent_index = sub_ctx[3] if len(sub_ctx) > 3 else None
        sub_first = sub_nodes[0] if sub_nodes else None
        for sub_anc in _collect_ancestors(sub_first, sub_profile, sub_parent_index):
            hdr, l_no = _format_ancestor_header(sub_anc, sub_base_byte, source_bytes, source_lines, sub_profile)
            if not header_lines or header_lines[-1] != l_no:
                rendered_headers.append(hdr)
                header_lines.append(l_no)

    # 3. Scoped folded sibling markers for preceding slices
    target_idx = all_slices.index(target_slice) if target_slice in all_slices else 0
    preceding = all_slices[:target_idx]

    outer_fold_marker = ""
    inner_fold_marker = ""

    if preceding:
        innermost_scope_line = header_lines[-1] if header_lines else 0
        outer_prec = [s for s in preceding if innermost_scope_line > 0 and s["line_end"] < innermost_scope_line]
        inner_prec = [s for s in preceding if not (innermost_scope_line > 0 and s["line_end"] < innermost_scope_line)]

        if outer_prec:
            fb, lb = outer_prec[0]["block_id"], outer_prec[-1]["block_id"]
            fl, ll = outer_prec[0]["line_start"], outer_prec[-1]["line_end"]
            ref = f"{fb}..{lb}" if fb != lb else fb
            outer_fold_marker = f"// ... [Lines {fl}-{ll} folded -> See {ref}] ..."

        if inner_prec:
            fb, lb = inner_prec[0]["block_id"], inner_prec[-1]["block_id"]
            fl, ll = inner_prec[0]["line_start"], inner_prec[-1]["line_end"]
            ref = f"{fb}..{lb}" if fb != lb else fb
            inner_fold_marker = f"// ... [Lines {fl}-{ll} folded -> See {ref}] ..."

    # Assemble spine header
    spine_body_lines: list[str] = []
    if outer_fold_marker:
        spine_body_lines.append(outer_fold_marker)
    if rendered_headers:
        spine_body_lines.extend(rendered_headers)
    if inner_fold_marker:
        indent = "  " if rendered_headers else ""
        spine_body_lines.append(f"{indent}{inner_fold_marker}")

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


def slice_scope_path(target_slice: dict[str, Any], profile: LanguageProfile) -> tuple[str, ...]:
    """Spine ancestors of a slice (outermost first, including embedded <script> scopes) as stable keys."""
    ast_nodes: list[Node] = target_slice.get("ast_nodes", [])
    first_node = ast_nodes[0] if ast_nodes else None
    keys = [
        f"{anc.type}@{anc.start_byte}"
        for anc in _collect_ancestors(first_node, profile, target_slice.get("parent_index"))
    ]
    sub_ctx = target_slice.get("sub_context")
    if sub_ctx is not None:
        sub_nodes, sub_base_byte, sub_profile = sub_ctx[:3]
        sub_parent_index = sub_ctx[3] if len(sub_ctx) > 3 else None
        sub_first = sub_nodes[0] if sub_nodes else None
        keys.extend(
            f"{anc.type}@{sub_base_byte + anc.start_byte}"
            for anc in _collect_ancestors(sub_first, sub_profile, sub_parent_index)
        )
    return tuple(keys)


def create_slice_packets(
    slices: list[dict[str, Any]],
    source_bytes: bytes,
    profile: LanguageProfile,
    all_symbols: list[dict[str, Any]],
    git_commit: str = "UNTRACKED",
    git_time: str = "",
    line_blame_map: dict[int, tuple[str, str, tuple[int, int]]] | None = None,
) -> list[SlicePacket]:
    """Assemble deterministic SlicePacket instances for all slices in Pass 1."""
    from hascd.symbol_indexer import match_symbols_for_slice

    packets: list[SlicePacket] = []
    for idx, s in enumerate(slices):
        spine_window = render_spine_for_slice(s, slices, source_bytes, profile)
        spine_header = spine_window.split("// >>> ACTIVE BLOCK START")[0].strip()

        if idx + 1 < len(slices):
            next_code = slices[idx + 1]["raw_code"]
            forthcoming_peek = "\n".join(next_code.splitlines()[:12])
        else:
            forthcoming_peek = "// [End of file]"

        ref_symbols = match_symbols_for_slice(
            s["raw_code"],
            all_symbols,
            slice_line_start=s["line_start"],
            slice_line_end=s["line_end"],
        )
        c_hash = compute_l1_hash(spine_header, s["raw_code"])

        # Resolve slice-level Git provenance from line_blame_map if available
        slice_commit = git_commit
        slice_time = git_time
        if line_blame_map:
            best_commit = ""
            best_time = ""
            best_key = (-1, -1)
            for ln in range(s["line_start"], s["line_end"] + 1):
                entry = line_blame_map.get(ln)
                if entry:
                    c_sha, c_iso, rec_key = entry
                    if rec_key > best_key:
                        best_key = rec_key
                        best_time = c_iso
                        best_commit = c_sha
            if best_commit:
                slice_commit = best_commit
                slice_time = best_time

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
                last_modified_commit=slice_commit,
                last_modified_time=slice_time,
                scope_path=slice_scope_path(s, profile),
            )
        )

    return packets
