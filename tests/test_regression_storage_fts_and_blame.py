# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Strict Regression Suite: FTS5 Upsert Integrity, Adversarial Queries, Symbol Idempotency & Multi-Commit Blame."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from hascd.digester_loop import MockLLMClient
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.storage_db import DigestDatabase, DigestNode


def test_fts5_after_update_trigger_and_full_column_upsert_integrity(tmp_path: Path) -> None:
    """Upserting an existing (snapshot_id, block_id) must update ALL columns and keep FTS5 integrity intact."""
    db = DigestDatabase(str(tmp_path / "upsert_fts.sqlite"))
    try:
        snap_id, _ = db.create_or_get_snapshot(
            file_path="billing.py",
            file_sha256="sha_v1",
            git_commit_hash="commit_alpha",
            git_commit_time="2026-10-01T00:00:00Z",
            git_is_dirty=0,
            language="python",
            generator_fingerprint="test-generator",
        )

        node_v1 = DigestNode(
            block_id="L1_B001",
            level=1,
            source_anchors=["L1-L20"],
            preconditions=["old_precondition_flag"],
            inputs_and_state_reads=["OLD_ENV_ALPHA_TOKEN"],
            mutations_and_side_effects=["old_table_alpha_write"],
            cross_references=["/api/v1/old_alpha_hook"],
            summary_intent="Initial synthesis containing unique_alpha_keyword_v1.",
        )
        uid_1 = db.save_digest_node(
            snap_id,
            node_v1,
            content_hash="h1",
            line_start=1,
            line_end=20,
            last_commit="commit_alpha",
            last_time="2026-10-01T00:00:00Z",
            is_root=True,
        )
        assert uid_1 > 0
        assert len(db.search_fts(snap_id, "unique_alpha_keyword_v1")) == 1
        assert len(db.search_fts(snap_id, "OLD_ENV_ALPHA_TOKEN")) == 1

        # Upsert SAME (snapshot_id, block_id) simulating --force re-digestion with completely updated fields
        node_v2 = DigestNode(
            block_id="L1_B001",
            level=1,
            source_anchors=["L1-L22"],
            preconditions=["new_precondition_guard"],
            inputs_and_state_reads=["NEW_ENV_BETA_TOKEN"],
            mutations_and_side_effects=["new_table_beta_write"],
            cross_references=["/api/v2/new_beta_hook"],
            summary_intent="Updated synthesis containing unique_beta_keyword_v2.",
        )
        uid_2 = db.save_digest_node(
            snap_id,
            node_v2,
            content_hash="h2",
            line_start=1,
            line_end=22,
            last_commit="commit_beta",
            last_time="2026-11-01T00:00:00Z",
            is_root=True,
        )
        assert uid_2 == uid_1, f"Expected ON CONFLICT DO UPDATE to return true node_uid {uid_1}, got {uid_2}"

        # 1. Built-in SQLite FTS5 'integrity-check' command MUST pass
        db.verify_fts_integrity()

        # 2. Stale tokens from v1 MUST return 0 hits; new tokens from v2 MUST return 1 hit
        assert db.search_fts(snap_id, "unique_alpha_keyword_v1") == []
        assert db.search_fts(snap_id, "OLD_ENV_ALPHA_TOKEN") == []
        assert db.search_fts(snap_id, "/api/v1/old_alpha_hook") == []

        assert len(db.search_fts(snap_id, "unique_beta_keyword_v2")) == 1
        assert len(db.search_fts(snap_id, "NEW_ENV_BETA_TOKEN")) == 1
        assert len(db.search_fts(snap_id, "/api/v2/new_beta_hook")) == 1

        # 3. Every JSON and provenance column on digest_nodes MUST be updated
        row = db.get_node(snap_id, "L1_B001")
        assert row is not None
        assert row["last_modified_commit"] == "commit_beta"
        assert row["last_modified_time"] == "2026-11-01T00:00:00Z"
        assert json.loads(row["preconditions_json"]) == ["new_precondition_guard"]
        assert json.loads(row["inputs_reads_json"]) == ["NEW_ENV_BETA_TOKEN"]
        assert json.loads(row["mutations_effects_json"]) == ["new_table_beta_write"]
        assert json.loads(row["cross_refs_json"]) == ["/api/v2/new_beta_hook"]
    finally:
        db.close()


def test_adversarial_fts5_queries_never_raise_syntax_error(tmp_path: Path) -> None:
    """FTS5 searches with slashes, hyphens, PHP sigils, quotes, and boolean keywords must never crash."""
    db = DigestDatabase(str(tmp_path / "adversarial_fts.sqlite"))
    try:
        snap_id, _ = db.create_or_get_snapshot(
            file_path="legacy.php",
            file_sha256="sha_adv",
            git_commit_hash="c1",
            git_commit_time="2026-10-01T00:00:00Z",
            git_is_dirty=0,
            language="php",
            generator_fingerprint="test-generator",
        )
        node = DigestNode(
            block_id="L1_B001",
            level=1,
            source_anchors=["L1-L40"],
            preconditions=["strpos($id, 'GOV-DEF-99') === 0"],
            inputs_and_state_reads=["$_POST['order_total']", "window.LEGACY_APP_STATE"],
            mutations_and_side_effects=["C++ bridge FFI call"],
            cross_references=["/api/v1/audit/escalate"],
            summary_intent="Escrow check for GOV-DEF-99 orders posting to /api/v1/audit/escalate.",
        )
        db.save_digest_node(snap_id, node, content_hash="h_adv", line_start=1, line_end=40, is_root=True)

        must_hit_queries = [
            "/api/v1/audit/escalate",
            "GOV-DEF-99",
            "$_POST['order_total']",
            "window.LEGACY_APP_STATE",
        ]
        for q in must_hit_queries:
            hits = db.search_fts(snap_id, q)
            assert len(hits) == 1, f"Expected 1 hit for {q!r}, got {hits}"

        must_not_crash_queries = [
            "C++",
            '"unclosed double quote',
            "AND OR NOT * : - / () []",
            "*** --- :::",
            "",
        ]
        for q in must_not_crash_queries:
            res = db.search_fts(snap_id, q)
            assert isinstance(res, list)
    finally:
        db.close()


def test_idempotent_reruns_preserve_symbol_count_and_true_max_level(tmp_path: Path) -> None:
    """Repeated runs on an unchanged file must never duplicate file_symbols or report max_level=1."""
    src = tmp_path / "service.py"
    src.write_text(
        "\n".join(
            [
                "import os",
                *[
                    f"def step_{i}(val):\n    cfg = os.environ.get('STEP_{i}')\n    return str(val) + str(cfg)\n"
                    for i in range(1, 31)
                ],
            ]
        ),
        encoding="utf-8",
    )

    db = DigestDatabase(str(tmp_path / "idempotent.sqlite"))
    try:
        r1 = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=18)
        snap_id = r1["snapshot_id"]
        true_max_lvl = r1["max_level"]
        assert true_max_lvl >= 3, f"Expected >= 3 hierarchy levels for 30 slices, got {true_max_lvl}"

        sym_count_1 = len(db.get_file_symbols(snap_id))
        assert sym_count_1 >= 60  # 30 functions + 30 os.environ reads

        # Run 2 & Run 3: exact cache hit path (`already_complete and not force`)
        r2 = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=18)
        r3 = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=18)

        assert r2["snapshot_id"] == snap_id
        assert r3["snapshot_id"] == snap_id
        assert r2["max_level"] == true_max_lvl, f"Expected cached max_level={true_max_lvl}, got {r2['max_level']}"
        assert r3["max_level"] == true_max_lvl
        assert len(db.get_file_symbols(snap_id)) == sym_count_1, "file_symbols duplicated on idempotent rerun!"

        # Run 4: `--force` re-digestion on same snapshot must also keep symbol count constant & FTS5 valid
        r4 = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=18, force=True)
        assert r4["snapshot_id"] == snap_id
        assert len(db.get_file_symbols(snap_id)) == sym_count_1, "file_symbols duplicated on --force rerun!"
        db.verify_fts_integrity()
    finally:
        db.close()


def test_cold_run_multi_commit_git_blame_slice_provenance(tmp_path: Path) -> None:
    """A cold digestion on a 3-commit file must stamp each L1 slice with its exact historical commit SHA."""
    repo = tmp_path / "blame_repo"
    repo.mkdir()
    src = repo / "orders.py"

    def git(*args: str) -> str:
        r = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
        return r.stdout.strip()

    git("init")
    git("config", "user.email", "ci@hascd.local")
    git("config", "user.name", "HASCD Blame Test")
    git("config", "commit.gpgsign", "false")

    # Commit A: fn_alpha
    code_a = (
        "def fn_alpha(order_id):\n"
        "    alpha_tag = 'COMMIT_A_ALPHA'\n"
        "    alpha_fee = order_id * 2\n"
        "    return f'{alpha_tag}:{alpha_fee}'\n"
    )
    src.write_text(code_a, encoding="utf-8")
    git("add", "orders.py")
    git("commit", "-m", "Add fn_alpha")
    sha_a = git("rev-parse", "HEAD")

    # Commit B: append fn_beta without touching fn_alpha
    code_b = code_a + (
        "\n"
        "def fn_beta(order_id):\n"
        "    beta_tag = 'COMMIT_B_BETA'\n"
        "    beta_fee = order_id * 5\n"
        "    return f'{beta_tag}:{beta_fee}'\n"
    )
    src.write_text(code_b, encoding="utf-8")
    git("commit", "-am", "Add fn_beta")
    sha_b = git("rev-parse", "HEAD")

    # Commit C: append fn_gamma without touching fn_alpha or fn_beta
    code_c = code_b + (
        "\n"
        "def fn_gamma(order_id):\n"
        "    gamma_tag = 'COMMIT_C_GAMMA'\n"
        "    gamma_fee = order_id * 9\n"
        "    return f'{gamma_tag}:{gamma_fee}'\n"
    )
    src.write_text(code_c, encoding="utf-8")
    git("commit", "-am", "Add fn_gamma")
    sha_c = git("rev-parse", "HEAD")

    assert len({sha_a, sha_b, sha_c}) == 3

    # Single COLD run on fresh SQLite DB
    db = DigestDatabase(str(repo / "cold_blame.sqlite"))
    try:
        res = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=28)
        l1_nodes = db.get_nodes_by_level(res["snapshot_id"], 1)
        assert len(l1_nodes) == 3, f"Expected 3 L1 slices (one per function), got {len(l1_nodes)}"

        assert l1_nodes[0]["last_modified_commit"] == sha_a
        assert l1_nodes[1]["last_modified_commit"] == sha_b
        assert l1_nodes[2]["last_modified_commit"] == sha_c

        # Root node provenance must reflect the latest commit touching the file (sha_c)
        root = db.get_root_summary(res["snapshot_id"])
        assert root is not None
        assert root["last_modified_commit"] == sha_c
    finally:
        db.close()
