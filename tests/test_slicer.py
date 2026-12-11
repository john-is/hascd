"""Test Suite 1: Deep Nesting & Multi-Language CST Slicing and Spine Rendering."""

from __future__ import annotations

import re

from hascd.ast_slicer import create_slice_packets, render_spine_for_slice, slice_cst
from hascd.language_profiles import get_parser_and_profile
from hascd.symbol_indexer import extract_file_symbols


def generate_synthetic_legacy_php() -> str:
    """Generate a synthetic ~150-line legacy PHP 5.6 file with nested if/else and inline JS."""
    lines: list[str] = [
        "<?php",
        "// Legacy claim processing script with embedded HTML/JavaScript",
        "// Simulates a legacy PHP 5.6.4x controller with deep nesting and superglobal accesses",
        "",
        "function handle_claim_submission($claim_id) {",
        "    $request_time = date('Y-m-d H:i:s');",
        "    $log_buffer = [];",
        "",
        "    if (isset($_POST['action']) && $_POST['action'] === 'adjudicate') {",
        "        $user_role = isset($_POST['user_role']) ? $_POST['user_role'] : 'guest';",
        "        $claim_amount = isset($_POST['amount']) ? (float)$_POST['amount'] : 0.0;",
        "        $category = isset($_POST['category']) ? $_POST['category'] : 'general';",
        "",
        "        if ($user_role === 'admin' || $user_role === 'adjuster') {",
        "            $base_rate = 1.05;",
        "            $computed_total = $claim_amount * $base_rate;",
        "            $approval_flag = false;",
        "",
        "            if ($computed_total > 10000.0) {",
        "                $risk_level = 'CRITICAL';",
        "                $escalation_path = 'tier_3_committee';",
        "",
        "                if ($claim_id > 50000) {",
        "                    $audit_required = true;",
        "                    ?>",
        "                    <script>",
        "                    function triggerAuditWorkflow(claimId, authCode) {",
        "                        $.post('/api/v1/audit/escalate', { id: claimId, token: authCode });",
        "                    }",
        "                    function notifyRiskDepartment(urgencyLevel) {",
        "                        fetch('/api/v1/notify/risk', { method: 'POST', body: JSON.stringify({ level: urgencyLevel }) });",
        "                    }",
        "                    </script>",
        "                    <?php",
        "                    echo '<div class=\"audit-alert\">Audit initiated for high value claim.</div>';",
        "                    $log_buffer[] = 'Audit triggered for ID: ' . $claim_id;",
        "                } else {",
        "                    $audit_required = false;",
        "                    $log_buffer[] = 'Standard critical review: ' . $claim_id;",
        "                }",
        "            } elseif ($computed_total > 2500.0) {",
        "                $risk_level = 'MODERATE';",
        "                $approval_flag = true;",
        "                $log_buffer[] = 'Auto-approved tier 2: ' . $claim_id;",
        "            } else {",
        "                $risk_level = 'LOW';",
        "                $approval_flag = true;",
        "                $log_buffer[] = 'Auto-approved tier 1: ' . $claim_id;",
        "            }",
        "        } else {",
        "            $error_message = 'Unauthorized user access attempt: ' . $user_role;",
        "            echo '<div class=\"error\">' . $error_message . '</div>';",
        "            return false;",
        "        }",
        "    } else {",
        "        $fallback_action = 'default_view';",
        "    }",
        "}",
        "",
    ]

    # Pad with additional realistic helper statements and comments to reach exactly 150+ lines
    current_len = len(lines)
    for i in range(150 - current_len):
        lines.append(f"// Step buffer padding sequence line {i + 1}: validation checkpoint for claims batch")

    return "\n".join(lines)


def test_slicer_deep_nesting_and_multi_language() -> None:
    """Verify CST slicing, multi-language bridge extraction, and AST spine rendering."""
    code_str = generate_synthetic_legacy_php()
    source_bytes = code_str.encode("utf-8")
    line_count = len(code_str.splitlines())
    assert line_count >= 150, f"Expected >= 150 lines, got {line_count}"

    parser, profile = get_parser_and_profile("legacy_claims.php")
    assert profile.name == "php"

    tree = parser.parse(source_bytes)
    assert tree.root_node is not None

    # 1. Extract symbols (PHP superglobals and JS bridges)
    symbols = extract_file_symbols(source_bytes, tree.root_node, profile)
    state_symbols = [s for s in symbols if s["symbol_type"] == "state_access"]
    js_bridge_symbols = [s for s in symbols if s["symbol_type"] == "js_bridge"]

    # Verify superglobals extracted
    assert any("$_POST" in s["symbol_name"] for s in state_symbols), "Expected $_POST state symbols"
    # Verify JS bridge symbols extracted (functions & AJAX endpoints)
    assert any("triggerAuditWorkflow" in s["symbol_name"] for s in js_bridge_symbols), "Expected triggerAuditWorkflow JS function"
    assert any("notifyRiskDepartment" in s["symbol_name"] for s in js_bridge_symbols), "Expected notifyRiskDepartment JS function"
    assert any("/api/v1/audit/escalate" in s["symbol_name"] for s in js_bridge_symbols), "Expected AJAX endpoint"

    # 2. Slice CST with max_tokens=120
    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=120)
    assert len(slices) >= 4, f"Expected multiple slices with max_tokens=120, got {len(slices)}"

    # Check slice packets
    packets = create_slice_packets(slices, source_bytes, profile, symbols)
    assert len(packets) == len(slices)

    # 3. Verify AST Spine rendering on an inner slice
    # Find a slice located inside the nested conditions
    inner_slice_idx = -1
    for idx, s in enumerate(slices):
        if "triggerAuditWorkflow" in s["raw_code"] or "audit_required" in s["raw_code"]:
            inner_slice_idx = idx
            break

    if inner_slice_idx == -1:
        inner_slice_idx = min(3, len(slices) - 1)

    target_slice = slices[inner_slice_idx]
    rendered_spine_window = render_spine_for_slice(target_slice, slices, source_bytes, profile)

    # Verify AST Spine section
    assert "// === AST SPINE (ACTIVE SCOPE PATH) ===" in rendered_spine_window
    assert ">>> ACTIVE BLOCK START" in rendered_spine_window
    assert ">>> ACTIVE BLOCK END" in rendered_spine_window
    assert ">>> FORTHCOMING EDGE PEEK" in rendered_spine_window

    # Verify ancestor if conditions in spine
    assert "if (" in rendered_spine_window, "Expected ancestor if condition in rendered spine"

    # Verify folded sibling markers
    if inner_slice_idx > 0:
        assert re.search(
            r"// \.\.\. \[Lines \d+-\d+ folded -> See L1_B\w+(?:\.\.L1_B\w+)?\] \.\.\.",
            rendered_spine_window,
        ), f"Expected folded sibling marker in spine:\n{rendered_spine_window}"


def test_micro_slice_coalescing_and_elseif_refinement() -> None:
    """Verify that micro-slices are coalesced and alternative (elseif/else) branch spines are refined."""
    from pathlib import Path

    fixture_path = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"
    assert fixture_path.is_file(), f"Fixture file not found: {fixture_path}"

    source_bytes = fixture_path.read_bytes()
    parser, profile = get_parser_and_profile(str(fixture_path))
    tree = parser.parse(source_bytes)

    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=350)

    # 1. Verify micro-slice coalescing: no slice is purely a delimiter
    for s in slices:
        raw_trimmed = s["raw_code"].strip()
        assert raw_trimmed not in ("{", "}", "};", ");"), f"Slice {s['block_id']} is an uncoalesced delimiter: {raw_trimmed}"
        assert len(raw_trimmed) > 3, f"Slice {s['block_id']} is too trivial ({raw_trimmed})"

    # 2. Verify elseif branch spine refinement on the gov_contract_claim slice
    gov_slice = next(s for s in slices if "gov_contract_claim" in s["raw_code"])
    gov_spine = render_spine_for_slice(gov_slice, slices, source_bytes, profile)

    # Must contain outer auth guard
    assert "user_role !== 'GUEST'" in gov_spine, "Expected outer auth check in spine"
    # Must NOT contain the alternate if branch (submit_b2b_order)
    assert "submit_b2b_order" not in gov_spine, "Spine must not include alternate if condition for elseif branch"

    # 3. Verify else branch spine refinement on unauthenticated guest slice
    guest_slice = next(s for s in slices if "UNAUTHENTICATED" in s["raw_code"])
    guest_spine = render_spine_for_slice(guest_slice, slices, source_bytes, profile)

    # Must NOT contain the user_role !== 'GUEST' check because this is the unauthenticated else branch
    assert "user_role !== 'GUEST'" not in guest_spine, "Spine must not include positive auth check for unauthenticated else branch"



def test_tiny_non_header_fragments_merge_forward() -> None:
    """Tiny fragments merge into the next slice even when they are not branch/def headers.

    Loop headers, lone brackets and bare assignment targets are as meaningless alone as an `if` header;
    restricting the merge to a keyword list left them as standalone slices, each costing an LLM call.
    """
    from hascd.ast_slicer import coalesce_slices

    def mk(code: str, start: int) -> dict:
        return {
            "raw_code": code,
            "start_byte": start,
            "end_byte": start + len(code),
            "line_start": 1,
            "line_end": 1,
            "ast_nodes": [],
        }

    body = "    total += compute_line_item(item, rates, discounts)\n" * 6
    for header in ("for item in items:", "while queue:", "(", "INIT_DDL ="):
        source = f"{header}\n{body}"
        slices = [mk(f"{header}\n", 0), mk(body, len(header) + 1)]
        out = coalesce_slices(slices, source.encode(), max_tokens=900)
        assert len(out) == 1, f"{header!r} should merge into the following slice"
        assert out[0]["raw_code"].startswith(header)
