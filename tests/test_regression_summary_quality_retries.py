# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression Suite: summary quality checks and corrective retries.

Failure modes seen in a Qwen2.5-Coder 7B digest of this repository: parent summaries that listed or copied
their children instead of synthesizing them, a summary that repeated the system prompt's own wording, and a
Level 1 summary that reproduced the output template of the code it described ("... active block L1_B001.").
"""

from __future__ import annotations

import hashlib
import re
import shutil
import sqlite3
from pathlib import Path

from hascd.ast_slicer import estimate_tokens
from hascd.digester_loop import (
    SYSTEM_PROMPT_L1,
    SYSTEM_PROMPT_L2_PLUS,
    SYSTEM_PROMPT_ROOT,
    MockLLMClient,
    deciding_values,
    restated_fraction,
    retry_note,
    source_shares,
    summary_defects,
)
from hascd.incremental_sync import (
    compute_batch_hash,
    run_pipeline_with_incremental_cache,
)
from hascd.main import export_markdown_report, main
from hascd.storage_db import DigestDatabase, DigestNode

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"

# Real child and parent summaries from the qwen2.5-coder:7b self-digest (main.py, incremental_sync.py).
CHILDREN = [
    "Resolves the default database path from environment variables or uses a default value.",
    "Generates a Markdown report for a given snapshot ID and writes it to the specified output path.",
    "Discovers files within a target directory that meet the specified minimum line count and language criteria.",
]
LISTED_PARENT = (
    "Resolves the default database path, generates a Markdown report for a given snapshot ID, and discovers "
    "files within a target directory that meet specified criteria."
)
SYNTHESIZED_PARENT = "Provides the shared plumbing of the CLI: where digests are stored, which files get digested, and how results are exported."


# ---------------------------------------------------------------------------
# 1. Defect detection
# ---------------------------------------------------------------------------


def test_listing_or_copying_children_is_detected_but_synthesis_is_not() -> None:
    assert restated_fraction(LISTED_PARENT, CHILDREN) >= 0.5
    assert restated_fraction(CHILDREN[1], CHILDREN) == 1.0
    assert restated_fraction(SYNTHESIZED_PARENT, CHILDREN) < 0.2

    assert summary_defects(LISTED_PARENT, system_prompt=SYSTEM_PROMPT_L2_PLUS, children=CHILDREN) == ["restates_children"]
    assert summary_defects(SYNTHESIZED_PARENT, system_prompt=SYSTEM_PROMPT_L2_PLUS, children=CHILDREN) == []
    # A parent of a single child necessarily restates it.
    assert summary_defects(CHILDREN[0], system_prompt=SYSTEM_PROMPT_L2_PLUS, children=CHILDREN[:1]) == []


def test_following_one_child_that_already_describes_the_whole_is_not_a_defect() -> None:
    """Real qwen roots that were wrongly flagged: each closely follows the one child that already sums up the file."""
    digester_children = [
        (
            "This block orchestrates the generation and validation of LLM summaries for source files, ensuring they "
            "are unique, well-formatted, and not overly copied from existing content."
        ),
        (
            "Generates and validates LLM summaries for source files, ensuring they adhere to a maximum token limit "
            "by trimming and adjusting inputs and previous summaries."
        ),
    ]
    digester_root = (
        "Manages the generation and validation of LLM summaries for source files, ensuring they are unique, "
        "well-formatted, and adhere to token limits."
    )
    symbol_children = [
        "Extracts structured symbol dictionary (name, ident, type, line_start, line_end) from a CST scope root.",
        "This block decodes the source bytes to UTF-8 and splits the text into lines.",
        (
            "Extracts symbols from source code, including functions, classes, state accesses, and JS/AJAX bridges, "
            "based on the provided language profile and slicing criteria."
        ),
        "This block matches symbols for a slice of code based on strict identifier boundary matching.",
    ]
    symbol_root = (
        "Extracts symbols from source code based on the provided language profile, including functions, classes, "
        "state accesses, and JS/AJAX bridges."
    )
    for root, children in ((digester_root, digester_children), (symbol_root, symbol_children)):
        assert summary_defects(root, system_prompt=SYSTEM_PROMPT_ROOT, children=children) == []


def test_stitching_many_children_is_a_defect_even_when_each_supplies_little() -> None:
    """With 10 children each supplies ~10% of a stitched summary; no per-child share threshold may hide that."""
    children = [f"Handles step {_tag(str(i))} of the order." for i in range(10)]
    stitched = " ".join(children)
    assert max(source_shares(stitched, children)) < 0.11
    assert summary_defects(stitched, system_prompt=SYSTEM_PROMPT_L2_PLUS, children=children) == ["restates_children"]


def test_a_verbatim_copy_of_one_child_is_still_a_defect() -> None:
    """run 1 incremental_sync.py: the root was its last L2 child word for word."""
    assert summary_defects(CHILDREN[2], system_prompt=SYSTEM_PROMPT_ROOT, children=CHILDREN) == ["restates_children"]


def test_prompt_echo_is_detected_unless_the_wording_comes_from_the_source() -> None:
    echo = "This block checks out a cart, granting a 10% discount on orders above 100 EUR."  # the prompt's example
    assert "echoes_prompt" in summary_defects(echo, system_prompt=SYSTEM_PROMPT_L2_PLUS)
    # Digesting code that contains the prompt text itself (e.g. this project) may legitimately quote it.
    assert summary_defects(echo, system_prompt=SYSTEM_PROMPT_L2_PLUS, source_text=SYSTEM_PROMPT_L2_PLUS) == []


def test_block_ids_not_present_in_the_code_are_detected() -> None:
    templated = "Mechanics: executes core statements for active block L1_B001."
    code = 'block_id = f"L{level}_B001"\nintent = f"Mechanics: executes core statements for active block {block_id}."'
    assert summary_defects(templated, system_prompt=SYSTEM_PROMPT_L1, source_text=code) == ["names_block_id"]
    literal = 'Defaults the block id to "L1_B001" when the prompt names none.'
    assert summary_defects(literal, system_prompt=SYSTEM_PROMPT_L1, source_text='block_id = "L1_B001"') == []


def test_neighbour_copies_are_still_detected() -> None:
    assert summary_defects(CHILDREN[0], system_prompt=SYSTEM_PROMPT_L1, context=["", CHILDREN[0]]) == ["copies_context"]


# ---------------------------------------------------------------------------
# 2. Pipeline retries with a correction and keeps the better answer
# ---------------------------------------------------------------------------


def _tag(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _active_value(user_prompt: str) -> str:
    """One deciding value of the active code block ("" above Level 1), so fake summaries name one."""
    m = re.search(r">>> ACTIVE BLOCK START[^\n]*\n(.*?)\n// >>> ACTIVE BLOCK END", user_prompt, re.DOTALL)
    values = deciding_values(m.group(1)) if m else []
    return f" (value {values[0]})" if values else ""


class _SloppyModel(MockLLMClient):
    """Lists children at Level 2+ and emits template text at Level 1, unless told why that was rejected."""

    templated_summaries = False

    def __init__(self, stubborn: bool = False) -> None:
        super().__init__()
        self.stubborn = stubborn
        self.calls: list[tuple[str, str]] = []

    def generate_digest_node(self, system_prompt: str, user_prompt: str, schema: type[DigestNode] = DigestNode) -> DigestNode:
        self.call_count += 1
        self.calls.append((system_prompt, user_prompt))
        block_id = re.search(r"Target Block ID: (\S+)", user_prompt).group(1)  # type: ignore[union-attr]
        level = int(re.search(r"Level: (\d+)", user_prompt).group(1))  # type: ignore[union-attr]
        corrected = "Your previous answer for this block was rejected" in user_prompt and not self.stubborn
        value = _active_value(user_prompt)
        if corrected:
            summary = f"Purpose {_tag(block_id)}{value}"
        elif level == 1:
            summary = f"Executes core statements for active block {block_id}, step {_tag(block_id)}{value}."
        else:
            children = re.findall(r'"summary_intent": "([^"]*)"', user_prompt)
            summary = " ".join(children)
        return schema(block_id=block_id, level=level, source_anchors=[block_id], summary_intent=summary)


def _run(tmp_path: Path, model: _SloppyModel) -> tuple[dict, list[dict]]:
    src = tmp_path / "orders.php"
    if not src.exists():
        shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        # These tests count the draft and retry calls only; the review pass has its own suite.
        res = run_pipeline_with_incremental_cache(str(src), db, model, max_active_tokens=120, max_prompt_tokens=3000, review=False)
        return res, [dict(n) for n in db.get_all_nodes(res["snapshot_id"])]
    finally:
        db.close()


def test_defective_summaries_are_regenerated_with_a_correction(tmp_path: Path) -> None:
    model = _SloppyModel()
    res, nodes = _run(tmp_path, model)

    assert all(n["summary_intent"].startswith("Purpose ") for n in nodes), [n["summary_intent"] for n in nodes]
    assert res["summary_retries"] == len(nodes)
    assert model.call_count == 2 * len(nodes)

    retries = [(s, u) for s, u in model.calls if "was rejected" in u]
    assert any("block IDs" in u for _, u in retries)  # Level 1 template output
    assert any("listed or copied the child summaries" in u for _, u in retries)  # Level 2+ listing
    for sys_p, user_p in model.calls:
        assert estimate_tokens(f"{sys_p}\n{user_p}") <= 3000


def test_a_retry_that_is_no_better_is_still_bounded_to_one(tmp_path: Path) -> None:
    model = _SloppyModel(stubborn=True)
    res, nodes = _run(tmp_path, model)
    assert res["summary_retries"] == len(nodes)
    assert model.call_count == 2 * len(nodes)


def test_retry_note_names_every_defect() -> None:
    note = retry_note(["restates_children", "echoes_prompt"])
    assert "listed or copied" in note
    assert "repeated wording" in note


# ---------------------------------------------------------------------------
# 3. The root has its own prompt and its own cache key
# ---------------------------------------------------------------------------


def test_root_is_written_with_the_whole_file_prompt(tmp_path: Path) -> None:
    model = _SloppyModel()
    _, nodes = _run(tmp_path, model)
    root_level = max(n["level"] for n in nodes)
    assert root_level >= 3, "fixture should produce intermediate levels"

    first_calls = [(sys_p, u) for sys_p, u in model.calls if "was rejected" not in u]
    root_calls = [sys_p for sys_p, u in first_calls if f"Level: {root_level}\n" in u]
    mid_calls = [sys_p for sys_p, u in first_calls if re.search(r"^Level: [2-9]$", u, re.MULTILINE) and f"Level: {root_level}\n" not in u]
    assert root_calls == [SYSTEM_PROMPT_ROOT]
    assert mid_calls
    assert set(mid_calls) == {SYSTEM_PROMPT_L2_PLUS}


def test_root_never_shares_a_cache_key_with_a_non_root_parent() -> None:
    batch = [{"content_hash": "a" * 64, "summary_intent": "x"}, {"content_hash": "b" * 64, "summary_intent": "y"}]
    assert compute_batch_hash(batch, is_root=True) != compute_batch_hash(batch, is_root=False)


# ---------------------------------------------------------------------------
# 4. Defects that survive the retry are stored, carried through the cache, and shown to users
# ---------------------------------------------------------------------------


def test_unresolved_defects_are_flagged_and_shown(tmp_path: Path, capsys) -> None:
    res, nodes = _run(tmp_path, _SloppyModel(stubborn=True))
    flagged = {n["block_id"]: n["quality_flags"] for n in nodes if n["quality_flags"]}
    assert len(flagged) == len(nodes) == res["unreliable_summaries"]
    assert all("names_block_id" in f.split(",") for b, f in flagged.items() if b.startswith("L1_"))
    assert any("restates_children" in f for b, f in flagged.items() if not b.startswith("L1_"))

    # A re-run served entirely from the cache keeps the flags.
    model = _SloppyModel(stubborn=True)
    res2, nodes2 = _run(tmp_path, model)
    assert model.call_count == 0
    assert res2["unreliable_summaries"] == len(nodes)
    assert {n["block_id"]: n["quality_flags"] for n in nodes2 if n["quality_flags"]} == flagged

    db_path, src = str(tmp_path / "d.sqlite"), str(tmp_path / "orders.php")
    l1 = min((n for n in nodes if n["level"] == 1), key=lambda n: n["line_start"])
    capsys.readouterr()
    assert main(["line", src, str(l1["line_start"]), "--db", db_path]) == 0
    assert "Unreliable summary: looks like template output, not a description." in capsys.readouterr().out
    assert main(["inspect", src, l1["block_id"], "--db", db_path]) == 0
    assert "Quality       : Unreliable summary:" in capsys.readouterr().out
    assert main(["overview", "--db", db_path]) == 0
    assert "[!] Unreliable summary: lists or copies its parts instead of summarizing them." in capsys.readouterr().out
    assert main(["overview", src, "--db", db_path]) == 0
    assert "[!] Unreliable summary:" in capsys.readouterr().out
    assert main(["search", "core statements", "--db", db_path]) == 0
    assert "[!] Unreliable summary:" in capsys.readouterr().out

    db = DigestDatabase(db_path)
    try:
        md = tmp_path / "report.md"
        export_markdown_report(db, res["snapshot_id"], str(md))
        assert "- **Warning**: Unreliable summary:" in md.read_text()
    finally:
        db.close()


def test_resolved_summaries_carry_no_warning(tmp_path: Path, capsys) -> None:
    res, nodes = _run(tmp_path, _SloppyModel())
    assert res["unreliable_summaries"] == 0
    assert all(n["quality_flags"] == "" for n in nodes)
    assert main(["overview", str(tmp_path / "orders.php"), "--db", str(tmp_path / "d.sqlite")]) == 0
    assert "Unreliable" not in capsys.readouterr().out


def test_databases_without_the_flags_column_are_migrated(tmp_path: Path) -> None:
    _run(tmp_path, _SloppyModel(stubborn=True))
    db_path = str(tmp_path / "d.sqlite")
    with sqlite3.connect(db_path) as conn:
        conn.execute("ALTER TABLE digest_nodes DROP COLUMN quality_flags")

    db = DigestDatabase(db_path)
    try:
        cols = {r["name"] for r in db.conn.execute("PRAGMA table_info(digest_nodes)")}
        assert "quality_flags" in cols
        snap = db.list_latest_snapshots()[0]
        assert db.count_unreliable_nodes(snap["snapshot_id"]) == 0  # old nodes: no flags recorded
        assert db.search_global_fts("core statements")  # search index still in sync
    finally:
        db.close()
