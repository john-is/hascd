# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression Suite: prompt context labelling, copied-summary retries, code search, and LLM timeout.

These cover the failure modes seen when digesting with a real local model (Qwen2.5-Coder 7B): summaries that
described the next-block preview or repeated a sibling's summary, and searches that missed names present
only in the code.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from hascd.ast_slicer import SlicePacket
from hascd.digester_loop import (
    DEFAULT_LLM_TIMEOUT,
    PEEK_MAX_LINES,
    SYSTEM_PROMPT_L1,
    SYSTEM_PROMPT_L2_PLUS,
    MockLLMClient,
    OpenAILLMClient,
    build_higher_level_prompt,
    build_l1_prompt,
    summaries_too_similar,
)
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.main import _build_llm_client, build_arg_parser
from hascd.storage_db import DigestDatabase, DigestNode

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"


def _packet(peek_lines: int) -> SlicePacket:
    return SlicePacket(
        block_id="L1_B003",
        language="php",
        line_start=50,
        line_end=51,
        spine_header="// === AST SPINE (ACTIVE SCOPE PATH) ===\nif ($ok) { [L50]",
        raw_code="log_legacy_audit('AUTH_PASS', $uid);",
        forthcoming_peek="\n".join(f"next_line_{i}();" for i in range(peek_lines)),
        referenced_symbols=[],
        content_hash="h",
        last_modified_commit="",
        last_modified_time="",
    )


# ---------------------------------------------------------------------------
# 1. Context sections are labelled and the next-block preview is small
# ---------------------------------------------------------------------------


def test_l1_prompt_labels_context_and_caps_the_preview() -> None:
    _, user = build_l1_prompt(_packet(12))
    assert "NEXT BLOCK PREVIEW (context only, NOT part of L1_B003)" in user
    assert "Previous Block Summaries (context only" in user
    assert f"next_line_{PEEK_MAX_LINES - 1}();" in user
    assert f"next_line_{PEEK_MAX_LINES}();" not in user, "a 12-line preview of a 2-line block invited hallucination"
    assert "[preview truncated]" in user
    assert "only the code between ACTIVE BLOCK START and ACTIVE BLOCK END" in SYSTEM_PROMPT_L1
    assert "values that decide its behavior" in SYSTEM_PROMPT_L1
    # The task is restated last, right after the code, for models with a short attention span.
    assert user.rstrip().endswith("as the JSON object described.")


def test_short_preview_is_kept_whole_and_can_be_omitted() -> None:
    _, user = build_l1_prompt(_packet(3))
    assert "next_line_2();" in user
    assert "[preview truncated]" not in user
    _, without = build_l1_prompt(_packet(3), include_peek=False)
    assert "next_line_0();" not in without


def test_higher_level_prompt_labels_sibling_summaries_as_other_parts() -> None:
    child = DigestNode(block_id="L1_B001", level=1, source_anchors=["L1-L5"], summary_intent="Sets rates.")
    _, user = build_higher_level_prompt("L2_B002", 2, [child], previous_summary="Handles B2B orders.")
    assert "Previous Batch Summary (context only, a different part of the file): Handles B2B orders." in user
    assert "describe other parts of the file: do not describe them" in SYSTEM_PROMPT_L2_PLUS
    assert user.rstrip().endswith("Task: summarize what the 1 Active Child Blocks do together as L2_B002.")


# ---------------------------------------------------------------------------
# 2. A summary copied from the prompt's context is regenerated once without that context
# ---------------------------------------------------------------------------


def test_similarity_check() -> None:
    a = "This block processes B2B order submissions and government contract claims, applying discounts."
    assert summaries_too_similar(a, a.replace("This block", "This  block").upper())
    assert not summaries_too_similar(a, "Initializes JavaScript state from PHP session data for the ERP sync.")
    assert not summaries_too_similar(a, "")


def _tag(block_id: str) -> str:
    """Distinct per-block text with no block ID in it, so only the defect under test can trigger a retry."""
    return hashlib.sha256(block_id.encode()).hexdigest()[:32]


class _CopyingModel(MockLLMClient):
    """Behaves like the 7B model did: copies the context summary it was shown, unless none is shown."""

    templated_summaries = False

    def __init__(self) -> None:
        super().__init__()
        self.prompts: list[str] = []

    def generate_digest_node(self, system_prompt: str, user_prompt: str, schema: type[DigestNode] = DigestNode) -> DigestNode:
        self.call_count += 1
        self.prompts.append(user_prompt)
        block_id = re.search(r"Target Block ID: (\S+)", user_prompt).group(1)  # type: ignore[union-attr]
        level = int(re.search(r"Level: (\d+)", user_prompt).group(1))  # type: ignore[union-attr]
        if level == 1:
            shown = re.search(r"^- Block \S+: (.+)$", user_prompt, re.MULTILINE)
        else:
            shown = re.search(r"^Previous Batch Summary \(context only[^)]*\): (.+)$", user_prompt, re.MULTILINE)
            shown = shown if shown and shown.group(1) != "None" else None
        summary = shown.group(1) if shown else f"Unique: {_tag(block_id)}"
        return schema(block_id=block_id, level=level, source_anchors=[block_id], summary_intent=summary)


def test_copied_summaries_are_regenerated_without_context(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    model = _CopyingModel()
    try:
        # These tests count the draft and retry calls only; the review pass has its own suite.
        res = run_pipeline_with_incremental_cache(str(src), db, model, max_active_tokens=120, review=False)
        nodes = db.get_all_nodes(res["snapshot_id"])
        summaries = [n["summary_intent"] for n in nodes]
        assert all(s.startswith("Unique: ") for s in summaries), summaries
        assert len(set(summaries)) == len(summaries)
        assert res["summary_retries"] > 0
        assert model.call_count == len(nodes) + res["summary_retries"]
        retry_prompts = [p for p in model.prompts if "// [Omitted]" in p]
        assert retry_prompts
        assert all("Previous Block Summaries (context only, describe other blocks):\nNone" in p for p in retry_prompts)
    finally:
        db.close()


def test_template_clients_are_not_regenerated(tmp_path: Path) -> None:
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    mock = MockLLMClient()  # its summaries differ only by block id
    try:
        res = run_pipeline_with_incremental_cache(str(FIXTURE), db, mock, max_active_tokens=120)
        assert res["summary_retries"] == 0
        assert mock.call_count == len(db.get_all_nodes(res["snapshot_id"]))
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 3. Search also covers the code of each Level 1 block
# ---------------------------------------------------------------------------


def _block_containing(rows: list[dict[str, Any]], line: int) -> bool:
    return any(r["level"] == 1 and r["line_start"] <= line <= r["line_end"] for r in rows[:3])


def test_search_finds_names_that_appear_only_in_code(tmp_path: Path) -> None:
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        res = run_pipeline_with_incremental_cache(str(FIXTURE), db, MockLLMClient(), max_active_tokens=120)
        sid = res["snapshot_id"]
        # Mock summaries never mention these; before code indexing all three searches returned nothing.
        assert _block_containing(db.search_global_fts("underwriter", snapshot_id=sid), 66)
        assert _block_containing(db.search_global_fts("defense", snapshot_id=sid), 95)
        assert _block_containing(db.search_global_fts("GOV-AWAITING-ESCROW", snapshot_id=sid), 104)
        assert all(n["code_text"] == "" for n in db.get_all_nodes(sid) if n["level"] > 1)
        db.verify_fts_integrity()
    finally:
        db.close()


def test_cached_level_1_nodes_keep_their_code_text(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=120)
        src.write_text("<?php\n// moved down\n" + FIXTURE.read_text(encoding="utf-8")[len("<?php\n"):], encoding="utf-8")
        res = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=120)
        assert res["l1_misses"] == 0
        assert _block_containing(db.search_global_fts("underwriter", snapshot_id=res["snapshot_id"]), 67)
    finally:
        db.close()


def test_existing_database_gains_code_search_on_open(tmp_path: Path) -> None:
    path = str(tmp_path / "old.sqlite")
    db = DigestDatabase(path)
    res = run_pipeline_with_incremental_cache(str(FIXTURE), db, MockLLMClient(), max_active_tokens=120)
    db.close()

    # Recreate the previous layout: no code_text column, 5-column search index and triggers.
    con = sqlite3.connect(path)
    con.executescript(
        """
        DROP TRIGGER trg_digest_nodes_ai; DROP TRIGGER trg_digest_nodes_ad; DROP TRIGGER trg_digest_nodes_au;
        DROP TABLE digest_nodes_fts;
        ALTER TABLE digest_nodes DROP COLUMN code_text;
        CREATE VIRTUAL TABLE digest_nodes_fts USING fts5(block_id UNINDEXED, summary_intent, inputs_reads_json,
            mutations_effects_json, cross_refs_json, content='digest_nodes', content_rowid='node_uid');
        INSERT INTO digest_nodes_fts(digest_nodes_fts) VALUES('rebuild');
        """
    )
    con.commit()
    con.close()

    db = DigestDatabase(path)
    try:
        sid = res["snapshot_id"]
        assert db.search_global_fts("Mechanics", snapshot_id=sid), "existing summaries must stay searchable"
        db.verify_fts_integrity()
        assert {n["code_text"] for n in db.get_all_nodes(sid)} == {""}  # old rows get code on re-digest
        forced = run_pipeline_with_incremental_cache(str(FIXTURE), db, MockLLMClient(), max_active_tokens=120, force=True)
        assert _block_containing(db.search_global_fts("underwriter", snapshot_id=forced["snapshot_id"]), 66)
        db.verify_fts_integrity()
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 4. LLM timeout is configurable and long enough for local models by default
# ---------------------------------------------------------------------------


def _client(argv: list[str]) -> Any:
    args: argparse.Namespace = build_arg_parser().parse_args(["digest", "x.php", "--ollama", *argv])
    return _build_llm_client(args)


def test_llm_timeout_default_flag_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HASCD_LLM_TIMEOUT", raising=False)
    assert DEFAULT_LLM_TIMEOUT >= 300  # 90 s was exceeded by a 7B model on an M1 MacBook
    assert OpenAILLMClient().timeout == DEFAULT_LLM_TIMEOUT
    assert _client([]).timeout == DEFAULT_LLM_TIMEOUT
    monkeypatch.setenv("HASCD_LLM_TIMEOUT", "450")
    assert _client([]).timeout == 450
    assert _client(["--llm-timeout", "600"]).timeout == 600
    with pytest.raises(ValueError):
        _client(["--llm-timeout", "-5"])
