# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Strict Regression Suite: Multi-Line Spine Conditions, 6-Language Alt-Branch Suppression & CST Symbol Boundaries."""

from __future__ import annotations

import pytest

from hascd.ast_slicer import render_spine_for_slice, slice_cst
from hascd.language_profiles import get_parser_and_profile
from hascd.symbol_indexer import extract_file_symbols, match_symbols_for_slice


def test_multiline_branch_condition_not_truncated_in_spine() -> None:
    """Multi-line boolean conditions must be collapsed into full headers rather than truncated to `if (`."""
    py_code = '''def evaluate_credit_application(applicant, score, debt_ratio):
    baseline_flag = True
    if (
        applicant.is_verified
        and score >= 740
        and debt_ratio < 0.32
    ):
        approved_limit = 50000
        tier_code = "PRIME_PLUS"
        audit_note = "Approved prime application with full verification"
        disbursement_mode = "INSTANT_ACH"
        return approved_limit
    return 0
'''
    source_bytes = py_code.encode("utf-8")
    parser, profile = get_parser_and_profile("credit.py")
    tree = parser.parse(source_bytes)

    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=28)
    inner = next(s for s in slices if "PRIME_PLUS" in s["raw_code"])
    spine = render_spine_for_slice(inner, slices, source_bytes, profile).split("// >>> ACTIVE BLOCK START")[0]

    assert "applicant.is_verified" in spine
    assert "score >= 740" in spine
    assert "debt_ratio < 0.32" in spine


@pytest.mark.parametrize(
    ("filename", "code", "mid_marker", "else_marker", "forbidden_primary", "forbidden_mid"),
    [
        (
            "alt.py",
            """def route_event(kind, payload):
    if kind == "PRIMARY_ORDER":
        a = 1
        b = 2
        c = "primary_branch_work_padding_tokens_here_12345"
        return a + b
    elif kind == "SECONDARY_REFUND":
        r = 10
        s = 20
        marker = "IN_PY_ELIF_BRANCH_67890"
        return r + s
    else:
        x = 99
        y = 100
        marker = "IN_PY_ELSE_BRANCH_99999"
        return x + y
""",
            "IN_PY_ELIF_BRANCH_67890",
            "IN_PY_ELSE_BRANCH_99999",
            "PRIMARY_ORDER",
            "SECONDARY_REFUND",
        ),
        (
            "alt.ts",
            """export function classifyOrder(mode: string, total: number): string {
    if (mode === "EXPRESS_AIR") {
        const fee = total * 0.25;
        const tag = "express_padding_statement_alpha_beta";
        return tag + String(fee);
    } else if (mode === "FREIGHT_SEA") {
        const fee = total * 0.08;
        const marker = "IN_TS_ELSE_IF_BRANCH";
        return marker + String(fee);
    } else {
        const fee = total * 0.12;
        const marker = "IN_TS_FINAL_ELSE_BRANCH";
        return marker + String(fee);
    }
}
""",
            "IN_TS_ELSE_IF_BRANCH",
            "IN_TS_FINAL_ELSE_BRANCH",
            "EXPRESS_AIR",
            "FREIGHT_SEA",
        ),
        (
            "alt.cpp",
            """int compute_dispatch_code(int channel, int weight) {
    if (channel == 101) {
        int cost = weight * 12;
        int pad = cost + 500;
        return pad;
    } else if (channel == 202) {
        int cost = weight * 7;
        int IN_CPP_ELSEIF_MARKER = cost + 1;
        return IN_CPP_ELSEIF_MARKER;
    } else {
        int cost = weight * 3;
        int IN_CPP_ELSE_MARKER = cost + 2;
        return IN_CPP_ELSE_MARKER;
    }
}
""",
            "IN_CPP_ELSEIF_MARKER",
            "IN_CPP_ELSE_MARKER",
            "channel == 101",
            "channel == 202",
        ),
    ],
)
def test_alternative_branch_suppression_across_languages(
    filename: str,
    code: str,
    mid_marker: str,
    else_marker: str,
    forbidden_primary: str,
    forbidden_mid: str,
) -> None:
    """Neither `else if`/`elif` nor final `else` spines may inherit unsatisfied prior `if` conditions."""
    source_bytes = code.encode("utf-8")
    parser, profile = get_parser_and_profile(filename)
    tree = parser.parse(source_bytes)

    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=26)

    mid_slice = next(s for s in slices if mid_marker in s["raw_code"])
    mid_spine = render_spine_for_slice(mid_slice, slices, source_bytes, profile).split("// >>> ACTIVE BLOCK START")[0]
    assert forbidden_primary not in mid_spine, f"Primary `if` leaked into elseif/elif spine ({filename}):\n{mid_spine}"
    assert forbidden_mid in mid_spine, f"Active elseif/elif guard missing from spine ({filename}):\n{mid_spine}"

    else_slice = next(s for s in slices if else_marker in s["raw_code"])
    else_spine = render_spine_for_slice(else_slice, slices, source_bytes, profile).split("// >>> ACTIVE BLOCK START")[0]
    assert forbidden_primary not in else_spine, f"Primary `if` leaked into final `else` spine ({filename}):\n{else_spine}"
    assert forbidden_mid not in else_spine, f"`else if` guard leaked into final `else` spine ({filename}):\n{else_spine}"


def test_c_preprocessor_ifdef_elif_else_suppression() -> None:
    """C/C++ `#elif` and `#else` blocks must suppress `#ifdef` / `#if` parent directives in the AST spine."""
    c_code = """#ifdef USE_CUDA_KERNEL
int run_kernel(int n) {
    int cuda_threads = n * 256;
    int cuda_blocks = cuda_threads / 64;
    return cuda_blocks;
}
#elif defined(USE_METAL_BACKEND)
int run_kernel(int n) {
    int IN_METAL_ELIF_SLICE = n * 128;
    int tg_size = IN_METAL_ELIF_SLICE / 32;
    return tg_size;
}
#else
int run_kernel(int n) {
    int IN_CPU_FALLBACK_ELSE = n * 4;
    int scalar_acc = IN_CPU_FALLBACK_ELSE + 1;
    return scalar_acc;
}
#endif
"""
    source_bytes = c_code.encode("utf-8")
    parser, profile = get_parser_and_profile("kernel.c")
    tree = parser.parse(source_bytes)

    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=24)

    metal_slice = next(s for s in slices if "IN_METAL_ELIF_SLICE" in s["raw_code"])
    metal_spine = render_spine_for_slice(metal_slice, slices, source_bytes, profile).split("// >>> ACTIVE BLOCK START")[0]
    assert "USE_CUDA_KERNEL" not in metal_spine, f"#ifdef leaked into #elif spine:\n{metal_spine}"
    assert "USE_METAL_BACKEND" in metal_spine

    cpu_slice = next(s for s in slices if "IN_CPU_FALLBACK_ELSE" in s["raw_code"])
    cpu_spine = render_spine_for_slice(cpu_slice, slices, source_bytes, profile).split("// >>> ACTIVE BLOCK START")[0]
    assert "USE_CUDA_KERNEL" not in cpu_spine, f"#ifdef leaked into #else spine:\n{cpu_spine}"
    assert "USE_METAL_BACKEND" not in cpu_spine, f"#elif leaked into #else spine:\n{cpu_spine}"


def test_python_try_except_finally_suppression() -> None:
    """Python `except` and `finally` clauses must render their own handler header without claiming `try:` is active."""
    py_code = """def sync_ledger(conn):
    try:
        cur = conn.cursor()
        cur.execute("INSERT INTO ledger VALUES (1)")
        conn.commit()
    except RuntimeError as exc:
        err_code = "IN_EXCEPT_HANDLER_BLOCK"
        conn.rollback()
        raise RuntimeError(err_code) from exc
    finally:
        cleanup_state = "IN_FINALLY_CLEANUP_BLOCK"
        conn.close()
"""
    source_bytes = py_code.encode("utf-8")
    parser, profile = get_parser_and_profile("ledger.py")
    tree = parser.parse(source_bytes)

    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=22)

    exc_slice = next(s for s in slices if "IN_EXCEPT_HANDLER_BLOCK" in s["raw_code"])
    exc_spine = render_spine_for_slice(exc_slice, slices, source_bytes, profile).split("// >>> ACTIVE BLOCK START")[0]
    assert "try:" not in exc_spine
    assert "except RuntimeError" in exc_spine or "except RuntimeError" in exc_slice["raw_code"]

    fin_slice = next(s for s in slices if "IN_FINALLY_CLEANUP_BLOCK" in s["raw_code"])
    fin_spine = render_spine_for_slice(fin_slice, slices, source_bytes, profile).split("// >>> ACTIVE BLOCK START")[0]
    assert "try:" not in fin_spine
    assert "except RuntimeError" not in fin_spine


def test_symbol_cst_extraction_and_word_boundary_matching() -> None:
    """Verify multi-line C signatures, single-indexed Python decorators, TS arrows, word boundaries & self-exclusion."""
    # 1. Multi-line C return type signature
    c_src = b"""static inline const char *
parse_protocol_header(const char *buf, int len) {
    return buf + len;
}
"""
    c_parser, c_prof = get_parser_and_profile("proto.c")
    c_syms = extract_file_symbols(c_src, c_parser.parse(c_src).root_node, c_prof)
    assert len(c_syms) == 1
    assert c_syms[0]["ident"] == "parse_protocol_header"
    assert "parse_protocol_header" in c_syms[0]["symbol_name"]

    # 2. Python decorated function indexed exactly once (no duplicate inner function symbol)
    py_src = b"""@router.post("/v1/orders")
@require_scope("orders:write")
def create_order_endpoint(payload: dict) -> dict:
    return payload
"""
    py_parser, py_prof = get_parser_and_profile("routes.py")
    py_syms = extract_file_symbols(py_src, py_parser.parse(py_src).root_node, py_prof)
    fn_syms = [s for s in py_syms if s["symbol_type"] == "function"]
    assert len(fn_syms) == 1, f"Decorated function should be indexed once, got {fn_syms}"
    assert fn_syms[0]["ident"] == "create_order_endpoint"
    assert fn_syms[0]["line_start"] == 1

    # 3. TypeScript exported async arrow function
    ts_src = b"""export const fetchAccountSnapshot = async (accountId: string): Promise<Record<string, unknown>> => {
    const endpoint = process.env.API_BASE_URL;
    return { accountId, endpoint };
};
"""
    ts_parser, ts_prof = get_parser_and_profile("account.ts")
    ts_syms = extract_file_symbols(ts_src, ts_parser.parse(ts_src).root_node, ts_prof)
    ts_fns = [s for s in ts_syms if s["symbol_type"] == "function"]
    assert len(ts_fns) == 1
    assert ts_fns[0]["ident"] == "fetchAccountSnapshot"
    assert any(s["symbol_name"] == "process.env.API_BASE_URL" for s in ts_syms)

    # 4. Word-boundary & PHP $-variable collision rejection + self-definition exclusion
    php_src = b"""<?php
function log($msg) {
    error_log($msg);
}

function recursive_walk($depth) {
    if ($depth > 0) {
        return recursive_walk($depth - 1);
    }
    return 0;
}

function process_catalog() {
    $catalog = "dialog_login_user";
    $log = "local variable named $log inside catalog_logger";
    return $catalog . $log;
}
"""
    php_parser, php_prof = get_parser_and_profile("boundaries.php")
    php_syms = extract_file_symbols(php_src, php_parser.parse(php_src).root_node, php_prof)

    # Slice inside process_catalog (lines 13-17): contains '$catalog', 'dialog_login_user', and '$log', NOT `log(...)`
    catalog_code = php_src.decode("utf-8").splitlines()[12:17]
    matched_catalog = match_symbols_for_slice(
        "\n".join(catalog_code),
        php_syms,
        slice_line_start=13,
        slice_line_end=17,
    )
    assert matched_catalog == [], f"Expected zero false-positive symbol matches, got {matched_catalog}"

    # Non-recursive definition of `log` (lines 2-4) must exclude itself
    log_def_code = "\n".join(php_src.decode("utf-8").splitlines()[1:4])
    matched_log_self = match_symbols_for_slice(log_def_code, php_syms, slice_line_start=2, slice_line_end=4)
    assert matched_log_self == [], f"Non-recursive self-declaration should be excluded, got {matched_log_self}"

    # Recursive definition of `recursive_walk` (lines 6-11) calls itself -> MUST be retained
    rec_code = "\n".join(php_src.decode("utf-8").splitlines()[5:11])
    matched_rec = match_symbols_for_slice(rec_code, php_syms, slice_line_start=6, slice_line_end=11)
    assert len(matched_rec) == 1
    assert "recursive_walk" in matched_rec[0]
