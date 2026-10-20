"""Pass 0 static symbol and cross-language bridge extractor for HASCD."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import tree_sitter
import tree_sitter_javascript

from hascd.language_profiles import LanguageProfile, PROFILES

if TYPE_CHECKING:
    from tree_sitter import Node


def _extract_name_from_signature(sig: str, symbol_type: str) -> str:
    """Extract identifier name from a signature line."""
    if symbol_type == "class":
        m = re.search(r"\b(?:class|struct)\s+([a-zA-Z0-9_]+)", sig)
        if m:
            return m.group(1)
    elif symbol_type == "function":
        m = re.search(r"\bfunction\s+([a-zA-Z0-9_]+)", sig)
        if m:
            return m.group(1)
        m = re.search(r"([a-zA-Z0-9_]+)\s*\(", sig)
        if m:
            return m.group(1)
    return sig.strip()


def extract_file_symbols(
    source_bytes: bytes,
    root_node: Node,
    profile: LanguageProfile,
) -> list[dict[str, Any]]:
    """Extract top-level functions, classes, state accesses, and cross-language bridges."""
    symbols: list[dict[str, Any]] = []
    source_text = source_bytes.decode("utf-8", errors="replace")
    source_lines = source_text.splitlines()

    # 1. AST Traversal for scope roots
    def visit(node: Node) -> None:
        if node.type in profile.scope_roots:
            start_row = node.start_point.row
            end_row = node.end_point.row
            sig_line = source_lines[start_row].strip() if start_row < len(source_lines) else ""
            # Clean trailing braces/openings for brevity
            sig_line = sig_line.rstrip("{").strip()

            is_class = any(k in node.type for k in ("class", "struct", "namespace"))
            sym_type = "class" if is_class else "function"

            symbols.append({
                "symbol_name": sig_line,
                "symbol_type": sym_type,
                "line_start": start_row + 1,
                "line_end": end_row + 1,
            })

        # Recurse children
        for child in node.children:
            visit(child)

    visit(root_node)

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
                    "symbol_type": "state_access",
                    "line_start": line_no,
                    "line_end": line_no,
                })

    # 3. Mixed PHP + Inline JS extraction
    if profile.name == "php":
        js_lang = tree_sitter.Language(tree_sitter_javascript.language())
        js_parser = tree_sitter.Parser(js_lang)
        js_profile = PROFILES["javascript"]

        def inspect_html_nodes(node: Node) -> None:
            if node.type in ("text", "inline_html"):
                raw_node = node.text.decode("utf-8", errors="replace") if node.text else ""
                if "<script" in raw_node.lower():
                    # Find all <script> tags
                    for script_m in re.finditer(r"<script[^>]*>([\s\S]*?)</script>", raw_node, re.IGNORECASE):
                        js_code = script_m.group(1)
                        # Compute base line in file for inner JS
                        char_offset_in_node = script_m.start(1)
                        node_start_line = node.start_point.row + 1
                        js_start_line = node_start_line + raw_node[:char_offset_in_node].count("\n")

                        # Parse with Tree-sitter JS
                        js_tree = js_parser.parse(js_code.encode("utf-8"))
                        js_lines = js_code.splitlines()

                        def visit_js(js_node: Node) -> None:
                            if js_node.type in js_profile.scope_roots:
                                js_r = js_node.start_point.row
                                js_end_r = js_node.end_point.row
                                sig = js_lines[js_r].strip() if js_r < len(js_lines) else ""
                                sig = sig.rstrip("{").strip()
                                symbols.append({
                                    "symbol_name": f"js: {sig}",
                                    "symbol_type": "js_bridge",
                                    "line_start": js_start_line + js_r,
                                    "line_end": js_start_line + js_end_r,
                                })
                            for jc in js_node.children:
                                visit_js(jc)

                        visit_js(js_tree.root_node)

                        # Extract AJAX endpoints and calls
                        for ajax_m in re.finditer(
                            r"(?:\$\.(?:ajax|post|get)\s*\(\s*['\"]([^'\"]+)['\"]|\bfetch\s*\(\s*['\"]([^'\"]+)['\"])",
                            js_code,
                        ):
                            endpoint = ajax_m.group(1) or ajax_m.group(2)
                            line_offset = js_code[: ajax_m.start()].count("\n")
                            symbols.append({
                                "symbol_name": f"endpoint: {endpoint}",
                                "symbol_type": "js_bridge",
                                "line_start": js_start_line + line_offset,
                                "line_end": js_start_line + line_offset,
                            })

            for child in node.children:
                inspect_html_nodes(child)

        inspect_html_nodes(root_node)

    # Sort symbols by start line
    symbols.sort(key=lambda s: (s["line_start"] or 0, s["symbol_name"]))
    return symbols


def match_symbols_for_slice(
    raw_code: str,
    all_symbols: list[dict[str, Any]],
    max_items: int = 15,
) -> list[str]:
    """Return up to max_items formatted symbol strings whose identifier appears inside raw_code."""
    matched: list[str] = []
    seen_formatted: set[str] = set()

    for sym in all_symbols:
        name = sym["symbol_name"]
        stype = sym["symbol_type"]
        l_start = sym.get("line_start", 0)
        l_end = sym.get("line_end", 0)

        # Check identifier presence in raw_code
        ident = _extract_name_from_signature(name, stype)
        # Avoid matching tiny trivial identifiers like '$', 'a', etc.
        if len(ident) < 2:
            continue

        if ident in raw_code or name in raw_code:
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
