# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Tree-sitter grammar loaders and language profile definitions for HASCD."""

from __future__ import annotations

import os
from dataclasses import dataclass

import tree_sitter
import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_javascript
import tree_sitter_php
import tree_sitter_python
import tree_sitter_typescript


@dataclass(frozen=True)
class LanguageProfile:
    """Configuration profile defining grammar nodes and state inspection patterns for a language."""

    name: str
    extensions: list[str]
    scope_roots: set[str]
    branch_nodes: set[str]
    container_nodes: set[str]
    state_patterns: list[str]


_TS_SCOPE_ROOTS = {
    "function_declaration",
    "generator_function_declaration",
    "method_definition",
    "arrow_function",
    "function_expression",
    "class_declaration",
    "abstract_class_declaration",
    "interface_declaration",
    "type_alias_declaration",
    "enum_declaration",
}

_TS_BRANCH_NODES = {
    "if_statement",
    "else_clause",
    "switch_statement",
    "switch_case",
    "switch_default",
    "for_statement",
    "for_in_statement",
    "while_statement",
    "do_statement",
    "try_statement",
    "catch_clause",
    "finally_clause",
}

_TS_STATE_PATTERNS = [
    r"process\.env\.[A-Za-z0-9_]+",
    r"process\.env\[['\"][^'\"]+['\"]\]",
    r"window\.[a-zA-Z0-9_]+",
    r"(?:localStorage|sessionStorage)\.(?:getItem|setItem|removeItem)\([^)]+\)",
    r"document\.getElementById\([^)]+\)",
    r"document\.querySelector(?:All)?\([^)]+\)",
    r"\$\.(?:ajax|post|get)\b",
    r"\bfetch\s*\(",
    r"\baxios\.[a-z]+\s*\(",
    r"XMLHttpRequest",
]

PROFILES: dict[str, LanguageProfile] = {
    "php": LanguageProfile(
        name="php",
        extensions=[".php", ".phtml", ".php5", ".php4", ".inc"],
        scope_roots={"function_definition", "method_declaration", "class_declaration", "trait_declaration", "interface_declaration"},
        branch_nodes={
            "if_statement",
            "else_if_clause",
            "else_clause",
            "switch_statement",
            "case_statement",
            "default_statement",
            "foreach_statement",
            "for_statement",
            "while_statement",
            "do_statement",
            "try_statement",
            "catch_clause",
            "finally_clause",
        },
        container_nodes={"compound_statement", "program", "declaration_list", "switch_block"},
        state_patterns=[
            r"\$_(?:GET|POST|REQUEST|SESSION|COOKIE|SERVER|FILES|ENV)\s*\[[^\]]+\]",
            r"\$GLOBALS\s*\[[^\]]+\]",
            r"\bglobal\s+\$[a-zA-Z0-9_]+",
        ],
    ),
    "javascript": LanguageProfile(
        name="javascript",
        extensions=[".js", ".mjs", ".cjs", ".jsx"],
        scope_roots={
            "function_declaration",
            "generator_function_declaration",
            "method_definition",
            "arrow_function",
            "function_expression",
            "class_declaration",
        },
        branch_nodes={
            "if_statement",
            "else_clause",
            "switch_statement",
            "switch_case",
            "switch_default",
            "for_statement",
            "for_in_statement",
            "while_statement",
            "do_statement",
            "try_statement",
            "catch_clause",
            "finally_clause",
        },
        container_nodes={"statement_block", "program", "class_body", "switch_body"},
        state_patterns=_TS_STATE_PATTERNS,
    ),
    "typescript": LanguageProfile(
        name="typescript",
        extensions=[".ts", ".mts", ".cts"],
        scope_roots=_TS_SCOPE_ROOTS,
        branch_nodes=_TS_BRANCH_NODES,
        container_nodes={"statement_block", "program", "class_body", "interface_body", "object_type", "enum_body", "switch_body"},
        state_patterns=_TS_STATE_PATTERNS,
    ),
    "tsx": LanguageProfile(
        name="tsx",
        extensions=[".tsx"],
        scope_roots=_TS_SCOPE_ROOTS,
        branch_nodes=_TS_BRANCH_NODES,
        container_nodes={"statement_block", "program", "class_body", "interface_body", "object_type", "enum_body", "switch_body", "jsx_element"},
        state_patterns=_TS_STATE_PATTERNS,
    ),
    "python": LanguageProfile(
        name="python",
        extensions=[".py", ".pyi"],
        scope_roots={"function_definition", "class_definition", "decorated_definition"},
        branch_nodes={
            "if_statement",
            "elif_clause",
            "else_clause",
            "for_statement",
            "while_statement",
            "try_statement",
            "except_clause",
            "finally_clause",
            "with_statement",
            "match_statement",
            "case_clause",
        },
        container_nodes={"module", "block"},
        state_patterns=[
            r"os\.environ\.get\s*\([^)\n]+\)",
            r"os\.environ\s*\[[^\]\n]+\]",
            r"os\.getenv\s*\([^)\n]+\)",
            r"\bglobal\s+[a-zA-Z_][a-zA-Z0-9_]*",
            r"\bsys\.argv\b",
        ],
    ),
    "c": LanguageProfile(
        name="c",
        extensions=[".c", ".h"],
        scope_roots={"function_definition", "struct_specifier", "class_specifier", "namespace_definition"},
        branch_nodes={
            "if_statement",
            "else_clause",
            "switch_statement",
            "case_statement",
            "for_statement",
            "while_statement",
            "do_statement",
            "preproc_if",
            "preproc_ifdef",
            "preproc_elif",
            "preproc_else",
            "try_statement",
            "catch_clause",
        },
        container_nodes={"compound_statement", "translation_unit", "field_declaration_list", "declaration_list"},
        state_patterns=[
            r"#define\s+[A-Z0-9_]+",
            r"\bextern\s+[a-zA-Z0-9_*]+\s+[a-zA-Z0-9_]+",
            r"\bgetenv\s*\([^)\n]+\)",
        ],
    ),
    "cpp": LanguageProfile(
        name="cpp",
        extensions=[".cpp", ".cc", ".cxx", ".hpp", ".hxx", ".hh"],
        scope_roots={"function_definition", "struct_specifier", "class_specifier", "namespace_definition"},
        branch_nodes={
            "if_statement",
            "else_clause",
            "switch_statement",
            "case_statement",
            "for_statement",
            "while_statement",
            "do_statement",
            "preproc_if",
            "preproc_ifdef",
            "preproc_elif",
            "preproc_else",
            "try_statement",
            "catch_clause",
        },
        container_nodes={"compound_statement", "translation_unit", "field_declaration_list", "declaration_list"},
        state_patterns=[
            r"#define\s+[A-Z0-9_]+",
            r"\bextern\s+[a-zA-Z0-9_*:]+\s+[a-zA-Z0-9_]+",
            r"\bstd::getenv\s*\([^)\n]+\)",
            r"\bgetenv\s*\([^)\n]+\)",
        ],
    ),
}

EXTENSION_TO_LANG: dict[str, str] = {
    ext: prof_name
    for prof_name, prof in PROFILES.items()
    for ext in prof.extensions
}


def is_supported_file(file_path: str) -> bool:
    """Return True if file_path has a supported language extension."""
    _, ext = os.path.splitext(file_path)
    return ext.lower() in EXTENSION_TO_LANG


def _create_tree_sitter_language(lang_name: str) -> tree_sitter.Language:
    """Instantiate a tree-sitter Language for the given language identifier."""
    if lang_name == "php":
        return tree_sitter.Language(tree_sitter_php.language_php())
    if lang_name == "javascript":
        return tree_sitter.Language(tree_sitter_javascript.language())
    if lang_name == "typescript":
        return tree_sitter.Language(tree_sitter_typescript.language_typescript())
    if lang_name == "tsx":
        return tree_sitter.Language(tree_sitter_typescript.language_tsx())
    if lang_name == "python":
        return tree_sitter.Language(tree_sitter_python.language())
    if lang_name == "c":
        return tree_sitter.Language(tree_sitter_c.language())
    if lang_name == "cpp":
        return tree_sitter.Language(tree_sitter_cpp.language())
    raise ValueError(f"Unsupported language: '{lang_name}'")


def get_parser_and_profile(file_path: str, override_lang: str | None = None) -> tuple[tree_sitter.Parser, LanguageProfile]:
    """Resolve file language, construct Tree-sitter Parser, and return (parser, profile)."""
    lang_name: str | None = override_lang
    if not lang_name:
        _, ext = os.path.splitext(file_path)
        lang_name = EXTENSION_TO_LANG.get(ext.lower())

    if not lang_name:
        raise ValueError(f"Could not determine language profile for file: '{file_path}'. Specify override_lang.")

    if lang_name not in PROFILES:
        raise ValueError(f"Unknown language profile: '{lang_name}'. Supported: {list(PROFILES.keys())}")

    profile = PROFILES[lang_name]
    ts_lang = _create_tree_sitter_language(lang_name)
    parser = tree_sitter.Parser(ts_lang)
    return parser, profile
