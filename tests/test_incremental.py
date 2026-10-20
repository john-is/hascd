"""Test Suite 3: Line-Drift Immunity & Content-Addressable Delta Re-Digestion."""

from __future__ import annotations

from pathlib import Path
import pytest

from hascd.digester_loop import MockLLMClient
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.storage_db import DigestDatabase


def test_incremental_line_drift_immunity_and_delta_redigestion(tmp_path: Path) -> None:
    """Verify unchanged shifted blocks achieve 100% cache hit and only mutated blocks call LLM."""
    db_path = str(tmp_path / "incremental_test.sqlite")
    source_file = tmp_path / "multi_slice.php"

    # Base multi-slice file with 4 distinct functional blocks
    original_code = (
        "<?php\n"
        "function step_one_init() {\n"
        "    $val_a = 100;\n"
        "    $val_b = 200;\n"
        "    return $val_a + $val_b;\n"
        "}\n"
        "\n"
        "function step_two_auth() {\n"
        "    $session_token = isset($_SESSION['token']) ? $_SESSION['token'] : null;\n"
        "    $is_authorized = ($session_token !== null);\n"
        "    return $is_authorized;\n"
        "}\n"
        "\n"
        "function step_three_pricing() {\n"
        "    $base_fee = 45.0;\n"
        "    $surcharge_rate = 1.15;\n"
        "    $final_fee = $base_fee * $surcharge_rate;\n"
        "    return $final_fee;\n"
        "}\n"
        "\n"
        "function step_four_notify() {\n"
        "    $notification_msg = 'Transaction completed successfully';\n"
        "    echo $notification_msg;\n"
        "    return true;\n"
        "}\n"
    )

    source_file.write_text(original_code, encoding="utf-8")
    db = DigestDatabase(db_path)

    try:
        # Run 1: Initial digestion of original file
        mock_llm_run1 = MockLLMClient()
        telemetry_run1 = run_pipeline_with_incremental_cache(
            file_path=str(source_file),
            db=db,
            llm_client=mock_llm_run1,
            max_active_tokens=45,
        )

        assert telemetry_run1["l1_misses"] == 4, f"Expected 4 L1 misses on run 1, got {telemetry_run1['l1_misses']}"
        assert telemetry_run1["l1_hits"] == 0
        assert telemetry_run1["higher_misses"] >= 1
        initial_calls = mock_llm_run1.call_count
        assert initial_calls >= 5  # 4 L1 calls + at least 1 higher-level root call

        snap1_id = telemetry_run1["snapshot_id"]
        snap1_l1_nodes = db.get_nodes_by_level(snap1_id, 1)
        assert len(snap1_l1_nodes) == 4

        # Record original line numbers
        l1_lines_run1 = {n["block_id"]: (n["line_start"], n["line_end"]) for n in snap1_l1_nodes}

        # Modify file:
        # 1. Insert 15 comment/blank lines near the top (causing all subsequent lines to shift by +15)
        # 2. Modify 1 statement inside step_three_pricing (L1_B003)
        padding_lines = "\n".join([f"// Line-shift comment padding marker line {i + 1}" for i in range(15)]) + "\n"
        modified_code = original_code.replace("<?php\n", "<?php\n" + padding_lines)
        modified_code = modified_code.replace("$surcharge_rate = 1.15;", "$surcharge_rate = 2.50;")

        source_file.write_text(modified_code, encoding="utf-8")

        # Run 2: Incremental digestion of modified & line-shifted file
        mock_llm_run2 = MockLLMClient()
        telemetry_run2 = run_pipeline_with_incremental_cache(
            file_path=str(source_file),
            db=db,
            llm_client=mock_llm_run2,
            max_active_tokens=45,
        )

        # Assert: Unchanged shifted blocks achieve 100% cache hit (3 out of 3 = 100% hit rate for unchanged)
        assert telemetry_run2["l1_hits"] == 3, f"Expected 3 L1 cache hits on shifted blocks, got {telemetry_run2['l1_hits']}"
        assert telemetry_run2["l1_misses"] == 1, f"Expected 1 L1 cache miss (only mutated block), got {telemetry_run2['l1_misses']}"

        # Assert: LLM invoked ONLY for mutated L1 block and its direct ancestor higher-level nodes
        # Run 2 total calls should be 1 (for L1_B003) + 1 (for direct parent L2_B001 / Root) = 2
        assert mock_llm_run2.call_count == 2, f"Expected exactly 2 LLM calls in run 2, got {mock_llm_run2.call_count}"
        assert mock_llm_run2.level_call_counts.get(1, 0) == 1, "Expected exactly 1 Level 1 call"
        assert mock_llm_run2.level_call_counts.get(2, 0) == 1, "Expected exactly 1 Level 2 call"

        # Verify mutated block in run 2 history was indeed L1_B003
        run2_l1_prompt = mock_llm_run2.history[0]["user_prompt"]
        assert "L1_B003" in run2_l1_prompt, "Expected LLM call to be for mutated L1_B003"

        # Verify SQLite updated line numbers in snapshot 2
        snap2_id = telemetry_run2["snapshot_id"]
        assert snap2_id != snap1_id
        snap2_l1_nodes = db.get_nodes_by_level(snap2_id, 1)
        assert len(snap2_l1_nodes) == 4

        l1_lines_run2 = {n["block_id"]: (n["line_start"], n["line_end"]) for n in snap2_l1_nodes}

        # Check line shift of +15 for blocks located after the inserted padding
        for block_id in ("L1_B001", "L1_B002", "L1_B003", "L1_B004"):
            s1, e1 = l1_lines_run1[block_id]
            s2, e2 = l1_lines_run2[block_id]
            assert s2 == s1 + 15, f"{block_id} start line should shift by +15 (was {s1}, now {s2})"
            assert e2 == e1 + 15, f"{block_id} end line should shift by +15 (was {e1}, now {e2})"

    finally:
        db.close()
