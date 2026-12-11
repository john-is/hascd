# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Strict Regression Suite: UTF-8 Byte Offsets, Embedded PHP in <script>, Multi-Script Retention & Dual-Language Spine."""

from __future__ import annotations

from hascd.ast_slicer import create_slice_packets, render_spine_for_slice, slice_cst
from hascd.language_profiles import get_parser_and_profile
from hascd.symbol_indexer import extract_file_symbols


def _build_utf8_php_inline_js_fixture() -> str:
    return """<?php
// Multi-byte UTF-8 header: € £ ¥ — “Quotes” 中文 🚀
function render_invoice_portal($invoice_id, $currency_symbol = "€") {
    $role = isset($_SESSION['portal_role']) ? $_SESSION['portal_role'] : 'viewer';
    $amount_eur = isset($_POST['amount_eur']) ? floatval($_POST['amount_eur']) : 0.0;

    if ($role === 'finance_controller' && $amount_eur > 5000.0) {
        $banner_title = "Contrôle Financier — Montant Élevé (€ / £ / 中文 / 🧾)";
        ?>
        <section id="pre-script-html" data-currency="€£¥">
            <h1>Révision Obligatoire — Montant: €<?php echo number_format($amount_eur, 2); ?></h1>
            <p>Vérification de conformité européenne &amp; internationale (日本語テスト).</p>
        </section>
        <script type="text/javascript">
            window.PORTAL_BOOT = {
                invoiceId: <?php echo intval($invoice_id); ?>,
                label: "<?php echo addslashes($banner_title); ?> — €",
                approver: "<?php echo isset($_SESSION['uid']) ? $_SESSION['uid'] : 'anon'; ?>"
            };

            function dispatchControllerApproval(overrideReason) {
                if (window.PORTAL_BOOT.invoiceId > 1000) {
                    var payload = {
                        id: window.PORTAL_BOOT.invoiceId,
                        note: "Approuvé (€) — " + overrideReason
                    };
                    fetch('/api/v2/finance/approve_euro', {
                        method: 'POST',
                        body: JSON.stringify(payload)
                    });
                } else {
                    $.post('/api/v2/finance/legacy_queue', { id: window.PORTAL_BOOT.invoiceId });
                }
            }

            function auditTrailPing(channel) {
                return $.ajax({
                    url: '/api/v2/finance/audit_ping',
                    type: 'POST',
                    data: { ch: channel, tag: '€-audit' }
                });
            }
        </script>
        <div id="mid-html-bridge">
            <span>Séparateur intermédiaire — Statut: En attente de signature électronique ✍️</span>
        </div>
        <script>
            function secondaryTelemetryFlush(batchSize) {
                if (batchSize > 0) {
                    fetch('/api/v2/telemetry/flush_metrics', { method: 'POST' });
                }
            }
        </script>
        <footer id="post-script-footer">
            <small>Fin de page — Société Générale des Paiements (€)</small>
        </footer>
        <?php
        $completed_render = true;
    }
}
"""


def test_utf8_byte_exact_line_alignment_and_multi_script_retention() -> None:
    """Every slice's raw_code must match exact UTF-8 lines with zero clipping and retain all HTML & scripts."""
    code = _build_utf8_php_inline_js_fixture()
    source_bytes = code.encode("utf-8")
    source_lines = code.splitlines()

    # Sanity check: multi-byte characters actually make len(bytes) > len(str)
    assert len(source_bytes) > len(code) + 25

    parser, profile = get_parser_and_profile("portal_utf8.php")
    tree = parser.parse(source_bytes)
    symbols = extract_file_symbols(source_bytes, tree.root_node, profile)

    # Force fine-grained sub-slicing inside the nested HTML + 2 <script> blocks
    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=95)
    packets = create_slice_packets(slices, source_bytes, profile, symbols)
    assert len(packets) >= 6

    # 1. Exact UTF-8 line correspondence: no mid-codepoint clipping or U+FFFD replacement chars
    for pkt in packets:
        assert "\ufffd" not in pkt.raw_code, f"UTF-8 corruption in {pkt.block_id}"
        expected_span = "\n".join(source_lines[pkt.line_start - 1 : pkt.line_end])
        # Slice raw_code starts/ends within [line_start..line_end] cleanly
        assert pkt.raw_code.strip() in expected_span, (
            f"Byte/line drift in {pkt.block_id} (L{pkt.line_start}-L{pkt.line_end}):\n"
            f"RAW:\n{pkt.raw_code}\nEXPECTED SPAN:\n{expected_span}"
        )

    combined_raw = "\n".join(p.raw_code for p in packets)

    # 2. Surrounding HTML before, between, and after <script> blocks MUST be preserved
    assert 'id="pre-script-html"' in combined_raw, "HTML before first <script> was dropped"
    assert 'id="mid-html-bridge"' in combined_raw, "HTML between <script> blocks was dropped"
    assert 'id="post-script-footer"' in combined_raw, "HTML after second <script> was dropped"

    # 3. Both <script> blocks (including the first one containing inline <?php ... ?>) MUST be preserved
    assert "dispatchControllerApproval" in combined_raw
    assert "auditTrailPing" in combined_raw
    assert "secondaryTelemetryFlush" in combined_raw

    # 4. Pass 0 symbol indexer must extract both JS functions and all 4 AJAX endpoints with true file line numbers
    sym_map = {s["symbol_name"]: s for s in symbols}
    for expected_js in (
        "js: function dispatchControllerApproval(overrideReason)",
        "js: function auditTrailPing(channel)",
        "js: function secondaryTelemetryFlush(batchSize)",
        "endpoint: /api/v2/finance/approve_euro",
        "endpoint: /api/v2/finance/legacy_queue",
        "endpoint: /api/v2/finance/audit_ping",
        "endpoint: /api/v2/telemetry/flush_metrics",
    ):
        assert expected_js in sym_map, f"Missing JS bridge symbol {expected_js!r}; got {list(sym_map)}"
        rec = sym_map[expected_js]
        line_text = source_lines[rec["line_start"] - 1]
        token_check = expected_js.split()[-1].split("(")[0]
        assert token_check in line_text, (
            f"Symbol {expected_js!r} reported wrong line {rec['line_start']}: {line_text!r}"
        )


def test_dual_language_php_and_js_ast_spine_coordinates() -> None:
    """Inner JS slice inside PHP must include BOTH outer PHP guards AND inner JS scope headers at true file lines."""
    code = _build_utf8_php_inline_js_fixture()
    source_bytes = code.encode("utf-8")
    source_lines = code.splitlines()

    parser, profile = get_parser_and_profile("portal_utf8.php")
    tree = parser.parse(source_bytes)

    # Small max_tokens so the body inside `function dispatchControllerApproval` becomes its own sub-slice
    slices = slice_cst(tree.root_node, source_bytes, profile, max_tokens=55)

    approve_slice = next(s for s in slices if "/api/v2/finance/approve_euro" in s["raw_code"])
    spine_window = render_spine_for_slice(approve_slice, slices, source_bytes, profile)
    spine_header = spine_window.split("// >>> ACTIVE BLOCK START")[0]

    # Must include outer PHP function and outer PHP if-condition with exact true file line tags
    php_fn_line = next(i + 1 for i, ln in enumerate(source_lines) if "function render_invoice_portal" in ln)
    php_if_line = next(i + 1 for i, ln in enumerate(source_lines) if "$role === 'finance_controller'" in ln)
    js_fn_line = next(i + 1 for i, ln in enumerate(source_lines) if "function dispatchControllerApproval" in ln)

    assert f"[L{php_fn_line}]" in spine_header, f"Missing outer PHP function in JS sub-slice spine:\n{spine_header}"
    assert "render_invoice_portal" in spine_header, f"Missing outer PHP function in JS sub-slice spine:\n{spine_header}"
    assert f"[L{php_if_line}]" in spine_header, f"Missing outer PHP if-guard in JS sub-slice spine:\n{spine_header}"
    assert "finance_controller" in spine_header, f"Missing outer PHP if-guard in JS sub-slice spine:\n{spine_header}"
    assert f"[L{js_fn_line}]" in spine_header, f"Missing inner JS function at true file line L{js_fn_line} in spine:\n{spine_header}"
    assert "dispatchControllerApproval" in spine_header, f"Missing inner JS function at true file line L{js_fn_line} in spine:\n{spine_header}"
    # Regression guard: line 1 ("<?php") or line 2 comment must NEVER appear as a fake 0-indexed JS header
    assert "<?php" not in spine_header
    assert "Multi-byte UTF-8 header" not in spine_header
