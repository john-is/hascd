# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Pass 0 static symbol and cross-language bridge extractor for HASCD."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import tree_sitter
import tree_sitter_javascript

from hascd.language_profiles import PROFILES, LanguageProfile

if TYPE_CHECKING:
    from tree_sitter import Node


ENDPOINT_PREFIX = "endpoint: "
_SCRIPT_RE = re.compile(rb"<script\b[^>]*>([\s\S]*?)</script>", re.IGNORECASE)
_PHP_MASK_RE = re.compile(rb"<\?(?:php|=)?[\s\S]*?\?>", re.IGNORECASE)


def _extract_name_from_signature(sig: str, symbol_type: str) -> str:
    """Fallback identifier extractor when 'ident' is not pre-populated on a symbol dict."""
    cleaned = sig[4:].strip() if sig.startswith("js: ") else sig.strip()
    if cleaned.startswith(ENDPOINT_PREFIX):
        return cleaned[len(ENDPOINT_PREFIX) :].strip()

    if symbol_type == "class":
        m = re.search(r"\b(?:class|struct|interface|trait|enum|type|namespace)\s+([a-zA-Z_][a-zA-Z0-9_]*)", cleaned)
        if m:
            return m.group(1)
    elif symbol_type in ("function", "js_bridge"):
        m = re.search(r"\b(?:function|def)\s+(?:&\s*)?([a-zA-Z_][a-zA-Z0-9_]*)", cleaned)
        if m:
            return m.group(1)
        m = re.search(r"\b(?:const|let|var)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?::[^=]+)?=", cleaned)
        if m:
            return m.group(1)
        m = re.search(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*\(", cleaned)
        if m and m.group(1) not in ("if", "for", "while", "switch", "catch", "async", "return"):
            return m.group(1)
    return cleaned


def _unwrap_declarator_name(node: Node, source_bytes: bytes) -> str:
    """Recursively unwrap C/C++ declarators (pointer/reference/function) to extract the identifier."""
    curr: Node | None = node
    visited = 0
    while curr is not None and visited < 12:
        visited += 1
        if curr.type in ("identifier", "field_identifier", "type_identifier", "namespace_identifier", "name"):
            return source_bytes[curr.start_byte : curr.end_byte].decode("utf-8", errors="replace").strip()
        if curr.type == "qualified_identifier":
            name_child = curr.child_by_field_name("name")
            target = name_child if name_child is not None else curr
            return source_bytes[target.start_byte : target.end_byte].decode("utf-8", errors="replace").strip()
        nxt = curr.child_by_field_name("declarator") or curr.child_by_field_name("name")
        if nxt is not None:
            curr = nxt
            continue
        # Search direct identifier child
        ident_child = next(
            (c for c in curr.children if c.type in ("identifier", "field_identifier", "type_identifier", "name")),
            None,
        )
        if ident_child is not None:
            return source_bytes[ident_child.start_byte : ident_child.end_byte].decode("utf-8", errors="replace").strip()
        break
    return ""


def _find_body_start_byte(node: Node, profile: LanguageProfile) -> int | None:
    """Return start_byte of a node's body block if present."""
    for field in ("body", "value"):
        b = node.child_by_field_name(field)
        if b is not None and b.start_byte > node.start_byte:
            return b.start_byte
    for child in node.children:
        if child.type in profile.container_nodes and child.start_byte > node.start_byte:
            return child.start_byte
    return None


def _collapse_signature(source_bytes: bytes, start_byte: int, end_byte: int, max_len: int = 160) -> str:
    """Collapse a potentially multi-line signature span into a clean single-line signature."""
    raw = source_bytes[start_byte:end_byte].decode("utf-8", errors="replace")
    collapsed = " ".join(part.strip() for part in raw.splitlines() if part.strip())
    collapsed = collapsed.rstrip("{").rstrip(":").strip()
    if len(collapsed) > max_len:
        collapsed = collapsed[: max_len - 3].rstrip() + "..."
    return collapsed


_TYPE_DECL_KEYWORDS = ("class", "struct", "namespace", "interface", "trait", "enum", "type_alias")
_BOUND_FUNCTION_TYPES = ("arrow_function", "function_expression")
_ASSIGNMENT_PARENT_TYPES = ("assignment_expression", "pair", "public_field_definition", "field_definition")
# Inline callbacks bound to these property names are anonymous handlers, not named functions.
_ANON_CALLBACK_NAMES = ("success", "error", "complete", "then", "catch")


def _resolve_scope_target(node: Node) -> Node | None:
    """The definition node to describe for a scope root, or None when it must be skipped.

    Python decorated_definition unwraps to its inner def/class, and that inner node is skipped when met on its
    own (its decorated parent already covers it). C/C++ forward struct/class declarations (no body) are skipped.
    """
    if node.type == "decorated_definition":
        target = node.child_by_field_name("definition")
        if target is None:
            return None
    elif node.parent is not None and node.parent.type == "decorated_definition":
        return None
    else:
        target = node
    if target.type in ("struct_specifier", "class_specifier") and target.child_by_field_name("body") is None:
        return None
    return target


def _declared_name(target_node: Node, source_bytes: bytes) -> str:
    """Name from a direct 'name' field (Python, PHP, JS, TS, C/C++ types), else from a C/C++ declarator chain."""
    for field in ("name", "declarator"):
        field_node = target_node.child_by_field_name(field)
        if field_node is not None:
            ident = _unwrap_declarator_name(field_node, source_bytes)
            if ident:
                return ident
    return ""


def _declaration_start_byte(declarator: Node) -> int:
    """Start of `[export] const|let|var x = ...` around a variable_declarator (the declarator itself otherwise)."""
    decl = declarator.parent
    if decl is None or decl.type not in ("lexical_declaration", "variable_declaration"):
        return declarator.start_byte
    exported = decl.parent
    return exported.start_byte if exported is not None and exported.type == "export_statement" else decl.start_byte


def _bound_function_name(target_node: Node, source_bytes: bytes, sig_start_byte: int) -> tuple[str, int]:
    """(name, signature start) of a JS/TS arrow function or function expression bound to a variable, property or
    field; ("", sig_start_byte) when it is not bound to a name."""
    parent = target_node.parent
    if parent is None:
        return "", sig_start_byte
    if parent.type == "variable_declarator":
        lhs = parent.child_by_field_name("name")
        if lhs is None:
            return "", sig_start_byte
        return _unwrap_declarator_name(lhs, source_bytes), _declaration_start_byte(parent)
    if parent.type in _ASSIGNMENT_PARENT_TYPES:
        lhs = parent.child_by_field_name("left") or parent.child_by_field_name("key") or parent.child_by_field_name("name")
        if lhs is None:
            return "", sig_start_byte
        raw_lhs = source_bytes[lhs.start_byte : lhs.end_byte].decode("utf-8", errors="replace").strip()
        return raw_lhs.split(".")[-1].strip("'\""), parent.start_byte
    return "", sig_start_byte


def _signature_line(
    outer_node: Node,
    target_node: Node,
    sig_start_byte: int,
    source_bytes: bytes,
    source_lines: list[str],
    profile: LanguageProfile,
) -> str:
    """One-line signature: everything from sig_start_byte up to the body, else the scope's first source line."""
    body_start = _find_body_start_byte(target_node, profile)
    if body_start is not None and body_start > sig_start_byte:
        return _collapse_signature(source_bytes, sig_start_byte, body_start)
    start_row = outer_node.start_point.row
    return source_lines[start_row].strip().rstrip("{").strip() if start_row < len(source_lines) else ""


def _extract_scope_symbol(
    node: Node,
    source_bytes: bytes,
    source_lines: list[str],
    profile: LanguageProfile,
) -> dict[str, Any] | None:
    """Extract structured symbol dictionary (name, ident, type, line_start, line_end) from a CST scope root."""
    target_node = _resolve_scope_target(node)
    if target_node is None:
        return None
    sym_type = "class" if any(k in target_node.type for k in _TYPE_DECL_KEYWORDS) else "function"

    ident = _declared_name(target_node, source_bytes)
    sig_start_byte = node.start_byte
    if not ident and target_node.type in _BOUND_FUNCTION_TYPES:
        ident, sig_start_byte = _bound_function_name(target_node, source_bytes, sig_start_byte)
        # Skip anonymous inline callbacks (e.g. .map(x => x + 1), or `success: function(res)`).
        if not ident or ident in _ANON_CALLBACK_NAMES:
            return None

    sig_line = _signature_line(node, target_node, sig_start_byte, source_bytes, source_lines, profile)
    if not sig_line:
        return None
    if not ident:
        ident = _extract_name_from_signature(sig_line, sym_type)

    return {
        "symbol_name": sig_line,
        "ident": ident,
        "symbol_type": sym_type,
        "line_start": source_bytes[:sig_start_byte].count(b"\n") + 1,
        "line_end": source_bytes[: node.end_byte].count(b"\n") + 1,
    }


def _iter_preorder(root: Node) -> Iterator[Node]:
    """Yield CST nodes in pre-order without recursion (deeply nested legacy code exceeds Python's stack)."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(reversed(node.children))


def extract_file_symbols(
    source_bytes: bytes,
    root_node: Node,
    profile: LanguageProfile,
) -> list[dict[str, Any]]:
    """Extract functions, classes/types, state accesses, and cross-language JS/AJAX bridges."""
    symbols: list[dict[str, Any]] = []
    source_text = source_bytes.decode("utf-8", errors="replace")
    source_lines = source_text.splitlines()

    # 1. CST traversal for scope roots
    for node in _iter_preorder(root_node):
        if node.type in profile.scope_roots:
            sym = _extract_scope_symbol(node, source_bytes, source_lines, profile)
            if sym is not None:
                symbols.append(sym)

    # 2. State pattern matching across source
    seen_state: set[tuple[str, int]] = set()
    for pat in profile.state_patterns:
        for m in re.finditer(pat, source_text):
            val = m.group(0).strip()
            line_no = source_text[: m.start()].count("\n") + 1
            key = (val, line_no)
            if key not in seen_state:
                seen_state.add(key)
                symbols.append({
                    "symbol_name": val,
                    "ident": val,
                    "symbol_type": "state_access",
                    "line_start": line_no,
                    "line_end": line_no,
                })

    # 3. Mixed PHP + Inline JS bridge extraction (byte-exact)
    if profile.name == "php":
        js_lang = tree_sitter.Language(tree_sitter_javascript.language())
        js_parser = tree_sitter.Parser(js_lang)
        js_profile = PROFILES["javascript"]

        for script_m in _SCRIPT_RE.finditer(source_bytes):
            raw_js_bytes = script_m.group(1)
            js_byte_offset = script_m.start(1)
            js_start_line = source_bytes[:js_byte_offset].count(b"\n") + 1

            # Mask embedded PHP tags preserving exact byte offsets and newlines
            sanitized_js_bytes = _PHP_MASK_RE.sub(
                lambda pm: re.sub(rb"[^\n]", b" ", pm.group(0)),
                raw_js_bytes,
            )
            js_tree = js_parser.parse(sanitized_js_bytes)
            sanitized_js_text = sanitized_js_bytes.decode("utf-8", errors="replace")
            js_lines = sanitized_js_text.splitlines()

            for js_node in _iter_preorder(js_tree.root_node):
                if js_node.type in js_profile.scope_roots:
                    js_sym = _extract_scope_symbol(js_node, sanitized_js_bytes, js_lines, js_profile)
                    if js_sym is not None:
                        symbols.append({
                            "symbol_name": f"js: {js_sym['symbol_name']}",
                            "ident": js_sym["ident"],
                            "symbol_type": "js_bridge",
                            "line_start": js_start_line + js_sym["line_start"] - 1,
                            "line_end": js_start_line + js_sym["line_end"] - 1,
                        })

            # Extract AJAX endpoints and calls (fetch, $.ajax url, $.post/get, axios)
            for ajax_m in re.finditer(
                r"(?:url\s*:\s*['\"]([^'\"]+)['\"]"
                r"|\$\.(?:ajax|post|get)\s*\(\s*['\"]([^'\"]+)['\"]"
                r"|\bfetch\s*\(\s*['\"]([^'\"]+)['\"]"
                r"|\baxios\.[a-z]+\s*\(\s*['\"]([^'\"]+)['\"])",
                sanitized_js_text,
            ):
                endpoint = ajax_m.group(1) or ajax_m.group(2) or ajax_m.group(3) or ajax_m.group(4)
                line_offset = sanitized_js_text[: ajax_m.start()].count("\n")
                symbols.append({
                    "symbol_name": f"{ENDPOINT_PREFIX}{endpoint}",
                    "ident": endpoint,
                    "symbol_type": "js_bridge",
                    "line_start": js_start_line + line_offset,
                    "line_end": js_start_line + line_offset,
                })

    symbols.sort(key=lambda s: (s.get("line_start") or 0, s["symbol_name"]))
    return symbols


_WORD_IDENT_RE = re.compile(r"[A-Za-z0-9_]+")
# A maximal identifier run whose preceding char is neither a word char nor '$'. A word-only identifier
# occurs in a slice under the boundary rules below exactly when it appears as one of these tokens.
_BOUNDED_WORD_RUN_RE = re.compile(r"(?<![A-Za-z0-9_$])[A-Za-z0-9_]+")


@lru_cache(maxsize=4096)
def _boundary_pattern(ident: str) -> re.Pattern[str]:
    """Identifier-boundary regex for idents that are not plain word runs (e.g. '$var', 'a.b')."""
    prefix_guard = r"(?<![a-zA-Z0-9_$])" if not ident.startswith("$") else r"(?<![a-zA-Z0-9_])"
    return re.compile(rf"{prefix_guard}{re.escape(ident)}(?![a-zA-Z0-9_])")


def match_symbols_for_slice(
    raw_code: str,
    all_symbols: list[dict[str, Any]],
    max_items: int = 15,
    slice_line_start: int = 0,
    slice_line_end: int = 0,
) -> list[str]:
    """Return up to max_items formatted symbol strings referenced inside raw_code.

    Uses strict identifier boundary matching for code symbols and filters out non-recursive
    self-declarations so a slice's own header does not pollute its external symbol budget.
    """
    matched: list[str] = []
    seen_formatted: set[str] = set()
    # Tokenize the slice once: O(len(raw_code) + len(all_symbols)) instead of one regex scan per symbol.
    word_counts = Counter(_BOUNDED_WORD_RUN_RE.findall(raw_code))

    for sym in all_symbols:
        name = sym["symbol_name"]
        stype = sym["symbol_type"]
        l_start = sym.get("line_start") or 0
        l_end = sym.get("line_end") or 0
        ident = sym.get("ident") or _extract_name_from_signature(name, stype)

        if len(ident) < 2:
            continue

        is_hit = False
        if stype == "state_access" or name.startswith(ENDPOINT_PREFIX):
            is_hit = ident in raw_code or name in raw_code
        else:
            # Strict identifier boundary check (also rejects PHP '$ident' variable collisions for function names)
            if _WORD_IDENT_RE.fullmatch(ident):
                hit_count = word_counts.get(ident, 0)
            else:
                hit_count = sum(1 for _ in _boundary_pattern(ident).finditer(raw_code))
            if hit_count:
                # Exclude non-recursive self-definition if symbol declaration begins inside this slice
                is_self_decl = (
                    slice_line_start > 0
                    and slice_line_end >= slice_line_start
                    and slice_line_start <= l_start <= slice_line_end
                )
                if is_self_decl and hit_count <= 1:
                    is_hit = False
                else:
                    is_hit = True

        if is_hit:
            if stype == "function":
                fmt = f"func {name} [L{l_start}-L{l_end}]"
            elif stype == "class":
                fmt = f"class {name} [L{l_start}-L{l_end}]"
            elif stype == "state_access":
                fmt = f"{name} [State]"
            elif stype == "js_bridge":
                fmt = f"js_bridge {name} [L{l_start}-L{l_end}]"
            else:
                fmt = f"{name} [L{l_start}-L{l_end}]"

            if fmt not in seen_formatted:
                seen_formatted.add(fmt)
                matched.append(fmt)
                if len(matched) >= max_items:
                    break

    return matched
