"""Real-world pipeline E2E test suite matching the 5-phase verification specification."""

from __future__ import annotations

import subprocess
from pathlib import Path
import pytest

from hascd.digester_loop import MockLLMClient
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.main import main
from hascd.storage_db import DigestDatabase

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"


def setup_git_repo(repo_dir: Path, filename: str, content: str, commit_msg: str) -> str:
    """Initialize a git repo and commit the initial file without requiring GPG keys."""
    file_path = repo_dir / filename
    file_path.write_text(content, encoding="utf-8")

    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "ci@hascd.local"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "HASCD Test Runner"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=repo_dir, check=True)
    subprocess.run(["git", "add", filename], cwd=repo_dir, check=True)
    r = subprocess.run(["git", "commit", "-m", commit_msg], cwd=repo_dir, check=True, capture_output=True, text=True)

    # Get commit hash
    r_hash = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
    return r_hash.stdout.strip()


def test_real_world_legacy_pipeline_phases_1_to_5(tmp_path: Path) -> None:
    """Execute complete 5-phase pipeline verification on legacy_order_spaghetti.php."""
    assert FIXTURE_PATH.is_file(), f"Test fixture not found: {FIXTURE_PATH}"
    initial_code = FIXTURE_PATH.read_text(encoding="utf-8")

    repo_dir = tmp_path / "hascd_test_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)
    filename = "legacy_order_spaghetti.php"
    file_path = repo_dir / filename
    db_path = repo_dir / "digests.sqlite"
    report_path = repo_dir / "report.md"

    # =========================================================================
    # Phase 1: Initialize Git Repo for Provenance Testing
    # =========================================================================
    initial_commit_sha = setup_git_repo(
        repo_dir=repo_dir,
        filename=filename,
        content=initial_code,
        commit_msg="Initial legacy order processor commit",
    )
    assert len(initial_commit_sha) == 40

    db = DigestDatabase(str(db_path))

    try:
        # =====================================================================
        # Phase 2: Cold Run with --mock-llm (Verify Slicing, AST Spines & Schema)
        # =====================================================================
        mock_p2 = MockLLMClient()
        res_p2 = run_pipeline_with_incremental_cache(
            file_path=str(file_path),
            db=db,
            llm_client=mock_p2,
            domain_hint="Legacy B2B and government contract order adjudication & ERP sync script",
            max_active_tokens=350,
        )

        prov_p2 = res_p2["provenance"]
        assert prov_p2["git_is_dirty"] == 0, "Expected git_is_dirty to be 0 on clean commit"
        assert prov_p2["git_commit_hash"] == initial_commit_sha
        assert res_p2["l1_hits"] == 0, "Cold run should have 0 L1 hits"
        assert res_p2["l1_misses"] >= 5, f"Expected >= 5 L1 slices with max_tokens=350, got {res_p2['l1_misses']}"
        assert res_p2["max_level"] in (2, 3), f"Expected max_level 2 or 3, got {res_p2['max_level']}"

        snap1_id = res_p2["snapshot_id"]

        # Verify SQLite Symbols (file_symbols table)
        sym_rows = db.conn.execute("SELECT symbol_type, symbol_name, line_start, line_end FROM file_symbols WHERE snapshot_id = ?", (snap1_id,)).fetchall()
        sym_names = [s["symbol_name"] for s in sym_rows]
        sym_types = [s["symbol_type"] for s in sym_rows]

        # 1. PHP functions
        assert any("calculate_regional_tariff" in name for name in sym_names), "Expected calculate_regional_tariff function symbol"
        assert any("apply_legacy_ledger_lock" in name for name in sym_names), "Expected apply_legacy_ledger_lock function symbol"

        # 2. Superglobals
        assert any("$_POST" in name for name in sym_names), "Expected $_POST superglobal access"
        assert any("$_SESSION" in name for name in sym_names), "Expected $_SESSION superglobal access"

        # 3. Inline JS bridge function & endpoints
        assert any("syncLegacyOrderToERP" in name for name in sym_names), "Expected syncLegacyOrderToERP inline JS function"
        assert any("legacy_escalation_queue.php" in name or "commit_invoice_ledger.php" in name for name in sym_names), "Expected ERP endpoint bridge"

        # Line 95 Lookup: verify exact L1 block, L2 parent, and L3 Root node
        line_95_chain = db.find_nodes_by_line(snap1_id, 95)
        assert len(line_95_chain) >= 2, f"Expected at least 2 nodes in line 95 chain, got {len(line_95_chain)}"
        assert line_95_chain[0]["level"] == 1
        assert line_95_chain[0]["line_start"] <= 95 <= line_95_chain[0]["line_end"]
        assert line_95_chain[-1]["is_root"] == 1
        for n in line_95_chain:
            assert n["last_modified_commit"] == initial_commit_sha

        # Record snapshot 1 node boundaries for Phase 3 comparison
        snap1_l1_nodes = db.get_nodes_by_level(snap1_id, 1)
        snap1_bounds = {n["block_id"]: (n["line_start"], n["line_end"], n["content_hash"]) for n in snap1_l1_nodes}

        # =====================================================================
        # Phase 3: Test Line-Drift Immunity (Shift Lines by +10)
        # =====================================================================
        comment_padding = "\n".join([f"// Line-drift immunity test comment padding line {i + 1}" for i in range(10)]) + "\n"
        code_phase3 = initial_code.replace("<?php\n", "<?php\n" + comment_padding, 1)
        file_path.write_text(code_phase3, encoding="utf-8")

        mock_p3 = MockLLMClient()
        res_p3 = run_pipeline_with_incremental_cache(
            file_path=str(file_path),
            db=db,
            llm_client=mock_p3,
            domain_hint="Legacy B2B and government contract order adjudication & ERP sync script",
            max_active_tokens=350,
        )

        assert mock_p3.call_count == 0, f"Expected 0 LLM calls on line-drift shifted file, got {mock_p3.call_count}"
        assert res_p3["l1_misses"] == 0, f"Expected 0 L1 misses, got {res_p3['l1_misses']}"
        assert res_p3["l1_hits"] == len(snap1_l1_nodes), f"Expected 100% L1 cache hits ({len(snap1_l1_nodes)}), got {res_p3['l1_hits']}"
        assert res_p3["higher_misses"] == 0
        assert res_p3["higher_hits"] > 0

        snap2_id = res_p3["snapshot_id"]
        assert snap2_id != snap1_id
        snap2_l1_nodes = db.get_nodes_by_level(snap2_id, 1)
        assert len(snap2_l1_nodes) == len(snap1_l1_nodes)

        # Verify all line_start and line_end values in new snapshot are shifted by +10
        for n2 in snap2_l1_nodes:
            b_id = n2["block_id"]
            s1, e1, h1 = snap1_bounds[b_id]
            assert n2["content_hash"] == h1, f"Content hash for {b_id} should be identical despite +10 line shift"
            assert n2["line_start"] == s1 + 10, f"{b_id} start line should shift by +10 (was {s1}, now {n2['line_start']})"
            assert n2["line_end"] == e1 + 10, f"{b_id} end line should shift by +10 (was {e1}, now {n2['line_end']})"

        # =====================================================================
        # Phase 4: Test Incremental Delta Re-Digestion (Modify 1 Branch & Commit)
        # =====================================================================
        # Modify $order_total > 100000 to $order_total > 50000
        assert "$order_total > 100000" in code_phase3
        code_phase4 = code_phase3.replace("$order_total > 100000", "$order_total > 50000", 1)
        file_path.write_text(code_phase4, encoding="utf-8")

        # Commit to Git
        subprocess.run(["git", "commit", "-am", "Lower gov contract escrow threshold to 50k"], cwd=repo_dir, check=True)
        r_hash4 = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, check=True, capture_output=True, text=True)
        mutated_commit_sha = r_hash4.stdout.strip()
        assert mutated_commit_sha != initial_commit_sha

        mock_p4 = MockLLMClient()
        res_p4 = run_pipeline_with_incremental_cache(
            file_path=str(file_path),
            db=db,
            llm_client=mock_p4,
            domain_hint="Legacy B2B and government contract order adjudication & ERP sync script",
            max_active_tokens=350,
        )

        # Assert: l1_misses MUST equal 1 (only the slice containing $order_total > 50000 was re-digested)
        assert res_p4["l1_misses"] == 1, f"Expected exactly 1 L1 cache miss, got {res_p4['l1_misses']}"
        assert res_p4["l1_hits"] == len(snap1_l1_nodes) - 1, f"Expected {len(snap1_l1_nodes) - 1} L1 hits, got {res_p4['l1_hits']}"
        # Assert: higher_misses MUST equal 1 per ancestor level (parent L2 and Root)
        assert res_p4["higher_misses"] == res_p4["max_level"] - 1, f"Expected 1 miss per ancestor level, got {res_p4['higher_misses']}"

        snap3_id = res_p4["snapshot_id"]
        snap3_l1_nodes = db.get_nodes_by_level(snap3_id, 1)

        # In SQLite, the mutated L1 block's last_modified_commit will now show the new commit hash,
        # while all untouched L1 blocks still show the initial commit hash!
        mutated_found = False
        for n3 in snap3_l1_nodes:
            b_id = n3["block_id"]
            if n3["content_hash"] != snap1_bounds[b_id][2]:
                mutated_found = True
                assert n3["last_modified_commit"] == mutated_commit_sha, f"Mutated block {b_id} should have new commit hash"
            else:
                assert n3["last_modified_commit"] == initial_commit_sha, f"Untouched block {b_id} should retain initial commit hash"

        assert mutated_found, "Expected to find the mutated block with new commit hash"

        # =====================================================================
        # Phase 5: CLI Execution & Markdown Export Verification
        # =====================================================================
        cli_rc = main([
            "--file", str(file_path),
            "--db", str(db_path),
            "--hint", "Legacy B2B and government contract order adjudication & ERP sync script",
            "--max-active-tokens", "350",
            "--mock-llm",
            "--export-md", str(report_path),
        ])
        assert cli_rc == 0

        assert report_path.is_file(), "Report markdown file should be exported"
        report_text = report_path.read_text(encoding="utf-8")
        assert "# HASCD Code Digest:" in report_text
        assert "Root Business Objective" in report_text
        assert "Hierarchical Node Tree" in report_text
        assert "Level 1" in report_text
        assert "Level 2" in report_text

    finally:
        db.close()
