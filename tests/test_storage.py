"""Test Suite 2: SQLite Lineage, Git Provenance Metadata, and FTS5 Search Index."""

from __future__ import annotations

import tempfile
from pathlib import Path
import pytest

from hascd.storage_db import DigestDatabase, DigestNode, get_git_provenance


def test_storage_lineage_and_fts5(tmp_path: Path) -> None:
    """Verify 3-level hierarchy storage, lineage traversal, line query, and FTS5 search."""
    db_file = str(tmp_path / "test_digests.sqlite")
    db = DigestDatabase(db_file)

    try:
        # Create file snapshot
        snap_id, complete = db.create_or_get_snapshot(
            file_path="claims_processor.php",
            file_sha256="dummy_sha256_hash",
            git_commit_hash="abc1234567890",
            git_commit_time="2026-10-20T10:00:00Z",
            git_is_dirty=0,
            language="php",
            domain_hint="Insurance claims",
            generator_fingerprint="test-generator",
        )
        assert not complete
        assert snap_id > 0

        # 1. Insert 4 Level 1 nodes (spanning lines 1-100)
        l1_nodes = [
            DigestNode(
                block_id="L1_B001",
                level=1,
                source_anchors=["L1-L25"],
                preconditions=["$init == true"],
                inputs_and_state_reads=["$_POST['claim_id']"],
                mutations_and_side_effects=["$claim_id assigned"],
                cross_references=["validate_id()"],
                summary_intent="Parses raw input and extracts claim identification.",
            ),
            DigestNode(
                block_id="L1_B002",
                level=1,
                source_anchors=["L26-L50"],
                preconditions=["$claim_id > 0"],
                inputs_and_state_reads=["$_POST['amount']"],
                mutations_and_side_effects=["DB write claims_table"],
                cross_references=["db_query()"],
                summary_intent="Executes claim adjudication rules against policy limits.",
            ),
            DigestNode(
                block_id="L1_B003",
                level=1,
                source_anchors=["L51-L75"],
                preconditions=["$status == 'PENDING'"],
                inputs_and_state_reads=["$policy_rules"],
                mutations_and_side_effects=["$penalty applied"],
                cross_references=["calculate_penalties()"],
                summary_intent="Applies adjudication penalty adjustments and discounts.",
            ),
            DigestNode(
                block_id="L1_B004",
                level=1,
                source_anchors=["L76-L100"],
                preconditions=["$adjudicated == true"],
                inputs_and_state_reads=["$computed_total"],
                mutations_and_side_effects=["echo response JSON"],
                cross_references=[],
                summary_intent="Emits confirmation response to client and logs transaction.",
            ),
        ]

        ranges = [(1, 25), (26, 50), (51, 75), (76, 100)]
        for node, (s_line, e_line) in zip(l1_nodes, ranges):
            db.save_digest_node(
                snapshot_id=snap_id,
                node=node,
                content_hash=f"hash_{node.block_id}",
                line_start=s_line,
                line_end=e_line,
                last_commit="abc1234567890",
                last_time="2026-10-20T10:00:00Z",
                is_root=False,
            )

        # 2. Insert 2 Level 2 nodes (L2_B001 covers L1_B001 & L1_B002; L2_B002 covers L1_B003 & L1_B004)
        l2_nodes = [
            DigestNode(
                block_id="L2_B001",
                level=2,
                source_anchors=["L1_B001", "L1_B002"],
                preconditions=["$init == true"],
                inputs_and_state_reads=["$_POST data"],
                mutations_and_side_effects=["Initial DB record inserted"],
                cross_references=["validate_id()", "db_query()"],
                summary_intent="Ingestion and initial validation workflow.",
            ),
            DigestNode(
                block_id="L2_B002",
                level=2,
                source_anchors=["L1_B003", "L1_B004"],
                preconditions=["$claim_id > 0"],
                inputs_and_state_reads=["$policy_rules", "$computed_total"],
                mutations_and_side_effects=["State finalized", "JSON output emitted"],
                cross_references=["calculate_penalties()"],
                summary_intent="Adjudication settlement and finalization workflow.",
            ),
        ]

        db.save_digest_node(
            snapshot_id=snap_id,
            node=l2_nodes[0],
            content_hash="hash_L2_B001",
            line_start=1,
            line_end=50,
            last_commit="abc1234567890",
            last_time="2026-10-20T10:00:00Z",
            is_root=False,
        )
        db.save_digest_node(
            snapshot_id=snap_id,
            node=l2_nodes[1],
            content_hash="hash_L2_B002",
            line_start=51,
            line_end=100,
            last_commit="abc1234567890",
            last_time="2026-10-20T10:00:00Z",
            is_root=False,
        )

        # 3. Insert 1 Level 3 Root node (L3_B001 covers L2_B001 & L2_B002)
        l3_root = DigestNode(
            block_id="L3_B001",
            level=3,
            source_anchors=["L2_B001", "L2_B002"],
            preconditions=["Valid HTTP POST request"],
            inputs_and_state_reads=["Claim request packet"],
            mutations_and_side_effects=["Persisted adjudication records"],
            cross_references=["Comprehensive claim service"],
            summary_intent="Main business objective: end-to-end claim adjudication engine.",
        )
        db.save_digest_node(
            snapshot_id=snap_id,
            node=l3_root,
            content_hash="hash_L3_B001",
            line_start=1,
            line_end=100,
            last_commit="abc1234567890",
            last_time="2026-10-20T10:00:00Z",
            is_root=True,
        )

        # 4. Verification: find_nodes_by_line
        # Line 35 falls within: L1_B002 (26-50), L2_B001 (1-50), and L3_B001 (1-100)
        line_35_chain = db.find_nodes_by_line(snap_id, 35)
        assert len(line_35_chain) == 3, f"Expected 3 nodes in chain for line 35, got {len(line_35_chain)}"
        assert line_35_chain[0]["block_id"] == "L1_B002"
        assert line_35_chain[0]["level"] == 1
        assert line_35_chain[1]["block_id"] == "L2_B001"
        assert line_35_chain[1]["level"] == 2
        assert line_35_chain[2]["block_id"] == "L3_B001"
        assert line_35_chain[2]["level"] == 3

        # Line 60 falls within: L1_B003 (51-75), L2_B002 (51-100), and L3_B001 (1-100)
        line_60_chain = db.find_nodes_by_line(snap_id, 60)
        assert len(line_60_chain) == 3
        assert line_60_chain[0]["block_id"] == "L1_B003"
        assert line_60_chain[1]["block_id"] == "L2_B002"
        assert line_60_chain[2]["block_id"] == "L3_B001"

        # 5. Verification: Lineage navigation
        root_children = db.get_children(snap_id, "L3_B001")
        assert len(root_children) == 2
        assert {c["block_id"] for c in root_children} == {"L2_B001", "L2_B002"}

        l2_1_children = db.get_children(snap_id, "L2_B001")
        assert len(l2_1_children) == 2
        assert {c["block_id"] for c in l2_1_children} == {"L1_B001", "L1_B002"}

        # 6. Verification: FTS5 Search
        fts_matches = db.search_fts(snap_id, "adjudication")
        assert len(fts_matches) >= 3, f"Expected multiple FTS matches for 'adjudication', got {len(fts_matches)}"
        matched_blocks = {m["block_id"] for m in fts_matches}
        assert "L1_B002" in matched_blocks
        assert "L1_B003" in matched_blocks
        assert "L3_B001" in matched_blocks

        # 7. Verification: Root Summary
        root_row = db.get_root_summary(snap_id)
        assert root_row is not None
        assert root_row["block_id"] == "L3_B001"
        assert "claim adjudication engine" in root_row["summary_intent"]

    finally:
        db.close()


def test_git_provenance_extractor(tmp_path: Path) -> None:
    """Verify Git provenance extraction on local files."""
    dummy_file = tmp_path / "sample.php"
    dummy_file.write_text("<?php echo 'hello';\n", encoding="utf-8")

    prov = get_git_provenance(str(dummy_file))
    assert "file_sha256" in prov
    assert len(prov["file_sha256"]) == 64
    assert prov["git_commit_hash"] != ""
    assert prov["git_commit_time"] != ""
