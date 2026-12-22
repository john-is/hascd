# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression Suite: deterministic specificity checks (no LLM call).

Seen in qwen2.5-coder:7b digests: a voucher block summarized as "Calculates the total payable amount by
applying a voucher" (no code, rate or threshold named), parent lists of vague labels ("user actions",
"session variables"), and filler items ("none"). Summaries must name at least one deciding value of their
block, lists must mostly name exact things, and filler items are dropped.
"""

from __future__ import annotations

import hashlib
import re
import shutil
from pathlib import Path

from hascd.ast_slicer import SlicePacket
from hascd.digester_loop import (
    SYSTEM_PROMPT_L1,
    MockLLMClient,
    build_l1_prompt,
    clean_node,
    deciding_values,
    format_values,
    has_vague_items,
    mentions_value,
    summary_defects,
)
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.storage_db import DigestDatabase, DigestNode

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"

VOUCHER_CODE = """function apply_voucher($cart_total, $code) {
    if ($code === 'SPRING20') {
        return $cart_total * 0.8;
    }
    if ($code === 'STAFF' && $cart_total >= 50) {
        return $cart_total - 15;
    }
    return round($cart_total, 2);
}"""


def test_deciding_values_are_compared_strings_and_non_trivial_numbers() -> None:
    assert deciding_values(VOUCHER_CODE) == ["SPRING20", "STAFF", "0.8", "50", "15"]
    assert deciding_values("$a = $rows[0] + 1; $b = $x2 + $y_3;") == []  # indices, identifiers, 0/1/2 ignored
    assert deciding_values("if status in ('PAID', 'SENT'):") == ["PAID"]


def test_a_value_counts_as_named_in_any_equivalent_form() -> None:
    assert mentions_value("takes 20% off", "0.8") and mentions_value("an 80% factor", "0.8")
    assert mentions_value("a fee of 9.9 EUR", "9.90")
    assert mentions_value("for spring20 vouchers", "SPRING20")
    assert not mentions_value("applies a voucher", "0.8")
    assert not mentions_value("over 500 items", "50")


def test_a_summary_naming_no_deciding_value_is_a_defect() -> None:
    values = deciding_values(VOUCHER_CODE)
    vague = "Calculates the total payable amount by applying a voucher."
    specific = "Applies voucher SPRING20 (20% off) or STAFF (-15 on carts of 50 or more)."
    assert summary_defects(vague, system_prompt=SYSTEM_PROMPT_L1, values=values) == ["lacks_specifics"]
    assert summary_defects(specific, system_prompt=SYSTEM_PROMPT_L1, values=values) == []
    assert summary_defects(vague, system_prompt=SYSTEM_PROMPT_L1, values=[]) == []  # nothing to name


def test_values_are_listed_in_the_prompt_with_percentages_for_factors() -> None:
    assert format_values(["SPRING20", "0.8", "50"]) == "'SPRING20', 0.8 (= 80%; as a price factor, 20% off), 50"
    packet = SlicePacket(
        block_id="L1_B001",
        language="php",
        line_start=1,
        line_end=9,
        raw_code=VOUCHER_CODE,
        spine_header="// === AST SPINE ===",
        forthcoming_peek="",
        referenced_symbols=[],
        content_hash="h",
        last_modified_commit="c",
        last_modified_time="t",
    )
    _, user = build_l1_prompt(packet)
    tail = user.rstrip().splitlines()[-2:]
    assert tail[0].startswith("Values in this block: 'SPRING20', 'STAFF', 0.8 (= 80%")
    assert tail[1].startswith("Task: summarize only L1_B001")


class _NoValues(MockLLMClient):
    templated_summaries = False

    def generate_digest_node(self, system_prompt, user_prompt, schema=DigestNode):  # type: ignore[no-untyped-def]
        self.call_count += 1
        block_id = re.search(r"Target Block ID: (\S+)", user_prompt).group(1)  # type: ignore[union-attr]
        level = int(re.search(r"Level: (\d+)", user_prompt).group(1))  # type: ignore[union-attr]
        tag = hashlib.sha256(block_id.encode()).hexdigest()[:24]
        return schema(block_id=block_id, level=level, source_anchors=[block_id], summary_intent=f"Does things {tag}.")


def test_a_summary_without_values_is_flagged_but_not_retried(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        model = _NoValues()
        res = run_pipeline_with_incremental_cache(str(src), db, model, max_active_tokens=120, review=False)
        nodes = [dict(n) for n in db.get_all_nodes(res["snapshot_id"])]
    finally:
        db.close()
    assert res["summary_retries"] == 0
    assert model.call_count == res["l1_misses"] + res["higher_misses"]
    flagged = [n for n in nodes if "lacks_specifics" in (n["quality_flags"] or "")]
    assert flagged and all(n["level"] == 1 for n in flagged)


def test_mostly_vague_lists_are_a_defect() -> None:
    vague = ["user actions", "session variables", "logs audit events", "$_POST['region']"]
    exact = ["$_SESSION['uid']", "log_legacy_audit()", "/api/v1/commit_invoice_ledger.php", "renders HTML"]
    assert has_vague_items(vague)
    assert not has_vague_items(exact)
    assert not has_vague_items(["user actions", "session data"])  # too few items to judge
    assert summary_defects("Sets 50.", system_prompt="", items=vague) == ["vague_items"]


def test_filler_items_blanks_and_duplicates_are_dropped() -> None:
    node = DigestNode(
        block_id="L1_B001",
        level=1,
        source_anchors=["L1-L9"],
        preconditions=["none", "N/A", "No preconditions."],
        inputs_and_state_reads=["$_POST['id']", " $_POST['id'] ", ""],
        mutations_and_side_effects=["-"],
        cross_references=["send_invoice()"],
        summary_intent="Sends invoice 50.",
    )
    cleaned = clean_node(node)
    assert cleaned.preconditions == []
    assert cleaned.inputs_and_state_reads == ["$_POST['id']"]
    assert cleaned.mutations_and_side_effects == []
    assert cleaned.cross_references == ["send_invoice()"]
    assert clean_node(cleaned) is cleaned  # nothing left to change
