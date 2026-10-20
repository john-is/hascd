"""Tree-sitter grammar loaders and language profile definitions for HASCD."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

import tree_sitter
import tree_sitter_c
import tree_sitter_cpp
import tree_sitter_javascript
import tree_sitter_php

if TYPE_CHECKING:
    from tree_sitter import Parser


@dataclass
class LanguageProfile:
    """Configuration profile defining grammar nodes and state inspection patterns for a language."""

    name: str
    extensions: list[str]
    scope_roots: set[str]
    branch_nodes: set[str]
    container_nodes: set[str]
    state_patterns: list[str]


PROFILES: dict[str, LanguageProfile] = {
    "php": LanguageProfile(
        name="php",
        extensions=[".php", ".phtml", ".php5", ".php4"],
        scope_roots={"function_definition", "method_declaration", "class_declaration"},
        branch_nodes={
            "if_statement",
            "else_if_clause",
            "else_clause",
            "switch_statement",
            "case_statement",
            "foreach_statement",
            "for_statement",
            "while_statement",
            "try_statement",
            "catch_clause",
        },
        container_nodes={"compound_statement", "program", "declaration_list"},
        state_patterns=[
            r"\$_(?:GET|POST|REQUEST|SESSION|COOKIE|SERVER|FILES)\s*\[[^\]]+\]",
            r"\$GLOBALS\s*\[[^\]]+\]",
            r"\bglobal\s+\$[a-zA-Z0-9_]+",
        ],
    ),
    "javascript": LanguageProfile(
        name="javascript",
        extensions=[".js", ".mjs", ".cjs", ".jsx"],
        scope_roots={
            "function_declaration",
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
            "for_statement",
            "for_in_statement",
            "while_statement",
            "try_statement",
            "catch_clause",
        },
        container_nodes={"statement_block", "program", "class_body"},
        state_patterns=[
            r"window\.[a-zA-Z0-9_]+",
            r"document\.getElementById\([^)]+\)",
            r"document\.querySelector\([^)]+\)",
            r"\$\.(?:ajax|post|get)\b",
            r"\bfetch\s*\(",
            r"XMLHttpRequest",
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
        ],
    ),
    "cpp": LanguageProfile(
        name="cpp",
        extensions=[".cpp", ".cc", ".cxx", ".hpp", ".hxx"],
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
        ],
    ),
}


def _create_tree_sitter_language(lang_name: str) -> tree_sitter.Language:
    """Instantiate a tree-sitter Language for the given language identifier."""
    if lang_name == "php":
        return tree_sitter.Language(tree_sitter_php.language_php())
    if lang_name == "javascript":
        return tree_sitter.Language(tree_sitter_javascript.language())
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
        ext = ext.lower()
        for candidate_name, prof in PROFILES.items():
            if ext in prof.extensions:
                lang_name = candidate_name
                break

    if not lang_name:
        # Fallback heuristic: default to PHP for unknown legacy scripts or raise
        raise ValueError(f"Could not determine language profile for file: '{file_path}'. Specify override_lang.")

    if lang_name not in PROFILES:
        raise ValueError(f"Unknown language profile: '{lang_name}'. Supported: {list(PROFILES.keys())}")

    profile = PROFILES[lang_name]
    ts_lang = _create_tree_sitter_language(lang_name)
    parser = tree_sitter.Parser(ts_lang)
    return parser, profile
