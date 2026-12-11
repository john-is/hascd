# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression Suite: deeply nested code, per-file error handling with resume, and scope-aligned hierarchy."""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import shutil
import time
from pathlib import Path
from typing import Any

import pytest

import hascd.main as hascd_main
from hascd.ast_slicer import ParentIndex, _collect_ancestors, slice_cst
from hascd.digester_loop import MockLLMClient, StaticOnlyLLMClient
from hascd.incremental_sync import (
    MAX_BATCH_SIZE,
    MIN_BATCH_SIZE,
    plan_level_batches,
    run_pipeline_with_incremental_cache,
)
from hascd.language_profiles import get_parser_and_profile
from hascd.main import main
from hascd.storage_db import DigestDatabase
from hascd.symbol_indexer import extract_file_symbols

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"


# ---------------------------------------------------------------------------
# 1. Deeply nested code: no RecursionError, no quadratic blow-up
# ---------------------------------------------------------------------------

_DEEP_SOURCES = {
    "chain.php": lambda: "<?php\n$x = " + " . ".join(['"a"'] * 6000) + ";\n",
    "nest.js": lambda: "function deep() {\n" + "if (a) {\n" * 1500 + "go();\n" + "}\n" * 1500 + "}\n",
    "lists.py": lambda: "x = [" + "[" * 2500 + "]" * 2500 + "]\n",
    "calls.ts": lambda: "const r = " + "f(" * 2000 + "1" + ")" * 2000 + ";\n",
}


@pytest.mark.parametrize("name", sorted(_DEEP_SOURCES))
def test_deeply_nested_code_digests_without_recursion_error(tmp_path: Path, name: str) -> None:
    src = tmp_path / name
    src.write_text(_DEEP_SOURCES[name](), encoding="utf-8")
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        started = time.perf_counter()
        res = run_pipeline_with_incremental_cache(str(src), db, StaticOnlyLLMClient(), max_active_tokens=200)
        elapsed = time.perf_counter() - started
        assert res["root_summary"], "digest must complete with a root node"
        # Previously RecursionError; the 6000-term chain also used to be quadratic (minutes at 10k terms).
        assert elapsed < 30, f"{name} took {elapsed:.1f}s"
    finally:
        db.close()


def test_symbols_found_inside_deeply_nested_blocks() -> None:
    source = ("if (a) {\n" * 1500 + "function buried() { return 1; }\n" + "}\n" * 1500).encode("utf-8")
    parser, profile = get_parser_and_profile("deep.js")
    syms = extract_file_symbols(source, parser.parse(source).root_node, profile)
    assert any(s["ident"] == "buried" for s in syms)


def test_parent_index_ancestors_match_tree_sitter_parent_walk() -> None:
    nested_py = "class A:\n    def m(self):\n        if x:\n            for i in y:\n                try:\n                    z()\n                except E:\n                    w()\n        else:\n            v()\n"
    for name, src in (("f.php", FIXTURE.read_bytes()), ("n.py", nested_py.encode("utf-8"))):
        parser, profile = get_parser_and_profile(name)
        tree = parser.parse(src)
        index = ParentIndex(tree.root_node)
        for max_tokens in (20, 60, 300):
            for s in slice_cst(tree.root_node, src, profile, max_tokens=max_tokens):
                first = s["ast_nodes"][0]
                expected = [(a.type, a.start_byte) for a in _collect_ancestors(first, profile)]
                assert [(a.type, a.start_byte) for a in _collect_ancestors(first, profile, index)] == expected
                assert [(a.type, a.start_byte) for a in _collect_ancestors(first, profile, index)] == expected  # memoized


# ---------------------------------------------------------------------------
# 2. Per-file error handling and resume
# ---------------------------------------------------------------------------


class _FailingMock(MockLLMClient):
    """Same cache identity as MockLLMClient (so the rerun resumes the same snapshot), but fails after N calls."""

    def __init__(self, fail_after: int) -> None:
        super().__init__()
        self.fail_after = fail_after

    def generate_digest_node(self, *args: Any, **kwargs: Any) -> Any:
        if self.call_count >= self.fail_after:
            raise RuntimeError("LLM server went away")
        return super().generate_digest_node(*args, **kwargs)


def _fresh_call_count(tmp_path: Path, src: Path) -> tuple[int, int]:
    db = DigestDatabase(str(tmp_path / "fresh.sqlite"))
    try:
        mock = MockLLMClient()
        res = run_pipeline_with_incremental_cache(str(src), db, mock, max_active_tokens=120)
        return mock.call_count, res["l1_misses"]
    finally:
        db.close()


@pytest.mark.parametrize("phase", ["during_level_1", "during_higher_levels"])
def test_rerun_resumes_without_repeating_finished_llm_calls(tmp_path: Path, phase: str) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    total_calls, l1_calls = _fresh_call_count(tmp_path, src)
    fail_after = l1_calls // 2 if phase == "during_level_1" else l1_calls + 1
    assert 0 < fail_after < total_calls

    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        failing, src_path = _FailingMock(fail_after), str(src)
        with pytest.raises(RuntimeError):
            run_pipeline_with_incremental_cache(src_path, db, failing, max_active_tokens=120)

        resumed = MockLLMClient()
        res = run_pipeline_with_incremental_cache(str(src), db, resumed, max_active_tokens=120)
        assert res["root_summary"]
        assert resumed.call_count == total_calls - fail_after, "resume must only make the calls that never finished"

        forced = MockLLMClient()
        run_pipeline_with_incremental_cache(str(src), db, forced, max_active_tokens=120, force=True)
        assert forced.call_count == total_calls, "--force must not reuse saved nodes"
    finally:
        db.close()


def _make_project(tmp_path: Path) -> Path:
    """a_down.php fails (simulated LLM outage), b_comments_only.py has no code, c_orders.php digests fine."""
    work = tmp_path / "proj"
    work.mkdir()
    shutil.copy(FIXTURE, work / "a_down.php")
    (work / "b_comments_only.py").write_text("# nothing but a comment\n" * 5, encoding="utf-8")
    shutil.copy(FIXTURE, work / "c_orders.php")
    return work


@pytest.fixture
def llm_down_for_a(monkeypatch: pytest.MonkeyPatch) -> None:
    real = hascd_main.run_pipeline_with_incremental_cache

    def flaky(**kwargs: Any) -> dict[str, Any]:
        if kwargs["file_path"].endswith("a_down.php"):
            raise RuntimeError("Failed to obtain valid DigestNode from LLM after 3 attempts")
        return real(**kwargs)

    monkeypatch.setattr(hascd_main, "run_pipeline_with_incremental_cache", flaky)


@pytest.mark.usefixtures("llm_down_for_a")
def test_directory_digest_continues_after_a_failing_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = _make_project(tmp_path)
    rc = main(["digest", str(work), "--min-lines", "1", "--static-only", "--db", str(tmp_path / "d.sqlite")])
    out, err = capsys.readouterr()
    assert rc == 1
    assert "c_orders.php" in out
    assert "HASCD Code Digestion Report" in out
    assert "Error digesting" in err
    assert "a_down.php" in err
    assert "Skipped" in err
    assert "b_comments_only.py" in err
    assert "Digested 1 of 3 file(s); 1 failed, 1 skipped (no code)." in err
    assert "rerun the same command to resume" in err  # an LLM failure is worth retrying


@pytest.mark.usefixtures("llm_down_for_a")
def test_fail_fast_counts_only_files_actually_digested(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    work = _make_project(tmp_path)
    rc = main(["digest", str(work), "--min-lines", "1", "--static-only", "--fail-fast", "--db", str(tmp_path / "d.sqlite")])
    out, err = capsys.readouterr()
    assert rc == 1
    assert "HASCD Code Digestion Report" not in out
    assert "Stopping (--fail-fast); 2 file(s) not attempted." in err
    # Previously reported "Digested 2 of 3" although nothing was digested.
    assert "Digested 0 of 3 file(s); 1 failed, 2 not attempted." in err


def test_comment_only_files_in_a_directory_are_skipped_not_failures(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    work = _make_project(tmp_path)
    (work / "a_down.php").unlink()
    rc = main(["digest", str(work), "--min-lines", "1", "--static-only", "--db", str(tmp_path / "d.sqlite")])
    err = capsys.readouterr().err
    assert rc == 0
    assert "Digested 1 of 2 file(s); 1 skipped (no code)." in err
    assert "Error" not in err
    assert "resume" not in err


def test_explicit_comment_only_file_is_an_error_without_resume_hint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "only_comments.py"
    bad.write_text("# x\n", encoding="utf-8")
    assert main(["digest", str(bad), "--static-only", "--db", str(tmp_path / "d.sqlite")]) == 1
    err = capsys.readouterr().err
    assert "no code to digest" in err
    assert "resume" not in err


def test_input_errors_do_not_suggest_resuming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def unparseable(**_: Any) -> dict[str, Any]:
        raise ValueError("Unknown language profile: 'cobol'")

    monkeypatch.setattr(hascd_main, "run_pipeline_with_incremental_cache", unparseable)
    assert main(["digest", str(FIXTURE), "--static-only", "--db", str(tmp_path / "d.sqlite")]) == 1
    err = capsys.readouterr().err
    assert "Error digesting" in err
    assert "resume" not in err


def test_static_summaries_ignore_fold_markers(tmp_path: Path) -> None:
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        res = run_pipeline_with_incremental_cache(str(FIXTURE), db, StaticOnlyLLMClient(), max_active_tokens=120)
        nodes = db.get_nodes_by_level(res["snapshot_id"], 1)
        conditions = [c for n in nodes for c in json.loads(n["preconditions_json"])]
        assert conditions, "fixture slices sit inside functions and branches"
        assert not [c for c in conditions if c.startswith("// ...")]
        assert not [n["summary_intent"] for n in nodes if "inside `// ..." in n["summary_intent"]]
    finally:
        db.close()


def test_keyboard_interrupt_exits_130_with_resume_hint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupted(**_: Any) -> dict[str, Any]:
        raise KeyboardInterrupt

    monkeypatch.setattr(hascd_main, "run_pipeline_with_incremental_cache", interrupted)
    rc = main(["digest", str(FIXTURE), "--static-only", "--db", str(tmp_path / "d.sqlite")])
    assert rc == 130
    assert "rerun the same command to resume" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# 3. Scope-aligned, content-defined hierarchy
# ---------------------------------------------------------------------------


def _random_items(rng: random.Random, n: int) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    scope = 0
    while len(items) < n:
        scope += 1
        size = rng.choice([1, 1, 2, 3, 5, 8, 14])
        nested = rng.random() < 0.3
        for k in range(size):
            path: tuple[str, ...] = (f"function_definition@{scope}",)
            if nested:
                path += (f"if_statement@{scope}.{k // 3}",)
            h = hashlib.sha256(f"{scope}:{k}:{rng.random()}".encode()).hexdigest()
            items.append({"block_id": f"L1_B{len(items) + 1:03d}", "content_hash": h, "boundary_key": h, "scope_path": path})
    return items[:n]


def test_batch_plans_preserve_order_and_respect_size_limits() -> None:
    rng = random.Random(42)
    for _ in range(200):
        items = _random_items(rng, rng.randint(1, 120))
        for level in (2, 3):
            batches = plan_level_batches(items, level)
            assert [it for b in batches for it in b] == items
            assert all(1 <= len(b) <= MAX_BATCH_SIZE for b in batches)
            if len(items) > MAX_BATCH_SIZE:
                assert len(batches) < len(items), "each level must shrink so the hierarchy terminates"
            if level == 3:
                assert all(len(b) >= MIN_BATCH_SIZE for b in batches[:-1])


def test_level_2_never_splits_a_scope_that_fits_in_one_batch() -> None:
    rng = random.Random(7)
    for _ in range(200):
        items = _random_items(rng, rng.randint(MAX_BATCH_SIZE + 1, 120))
        batch_of = {it["block_id"]: i for i, b in enumerate(plan_level_batches(items, 2)) for it in b}
        by_scope: dict[str, list[str]] = {}
        for it in items:
            by_scope.setdefault(it["scope_path"][0], []).append(it["block_id"])
        for scope, ids in by_scope.items():
            if len(ids) <= MAX_BATCH_SIZE:
                assert len({batch_of[i] for i in ids}) == 1, f"scope {scope} split across batches"


def _functions(n: int, edited: int | None = None) -> list[str]:
    parts = []
    for i in range(n):
        ret = "'big!'" if i == edited else "'big'"
        parts.append(
            f"def handler_{i}(order):\n    total = order.amount * {i}\n    if total > {i * 10}:\n"
            f"        return {ret}\n    return 'small'\n\n"
        )
    return parts


def _redigest(tmp_path: Path, before: list[str], after: list[str]) -> dict[str, Any]:
    src = tmp_path / "m.py"
    db = DigestDatabase(str(tmp_path / "inc.sqlite"))
    try:
        src.write_text("".join(before), encoding="utf-8")
        run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=40)
        src.write_text("".join(after), encoding="utf-8")
        return run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=40)
    finally:
        db.close()


@pytest.mark.parametrize(
    ("label", "edit"),
    [
        ("insert at top", lambda p: [_functions(1)[0].replace("handler_0", "handler_new"), *p]),
        ("insert in middle", lambda p: [*p[:20], _functions(1)[0].replace("handler_0", "handler_new"), *p[20:]]),
        ("delete in middle", lambda p: [*p[:20], *p[21:]]),
        ("edit one body", lambda p: _functions(40, edited=20)),
    ],
)
def test_local_edit_redigests_only_a_few_higher_level_nodes(tmp_path: Path, label: str, edit: Any) -> None:
    base = _functions(40)
    res = _redigest(tmp_path, base, edit(base))
    path_to_root = res["max_level"] - 1  # one ancestor per level above L1
    total_higher = res["higher_hits"] + res["higher_misses"]
    # With fixed batches of 6 an insert at the top re-digested every higher node (10/10). Individual edits
    # can still move one or two content-defined boundaries, so allow a little slack per case; the average
    # behaviour is checked in test_random_edits_redigest_close_to_the_minimum_on_average.
    assert res["higher_misses"] <= path_to_root + 3, f"{label}: {res['higher_misses']}/{total_higher} re-digested"
    assert res["higher_misses"] * 2 < total_higher, f"{label}: {res['higher_misses']}/{total_higher} re-digested"


def test_random_edits_redigest_close_to_the_minimum_on_average(tmp_path: Path) -> None:
    rng = random.Random(2026)
    excess: list[int] = []
    for trial in range(18):
        n = rng.randint(25, 60)
        base = _functions(n)
        pos = rng.randrange(n)
        new_fn = _functions(1)[0].replace("handler_0", f"handler_new_{trial}")
        kind = trial % 3
        after = (
            [*base[:pos], new_fn, *base[pos:]]
            if kind == 0
            else [*base[:pos], *base[pos + 1 :]]
            if kind == 1
            else _functions(n, edited=pos)
        )
        work = tmp_path / f"t{trial}"
        work.mkdir()
        res = _redigest(work, base, after)
        excess.append(res["higher_misses"] - (res["max_level"] - 1))
    # Measured with fixed batches of 6: inserts/deletes averaged ~6 extra re-digested nodes beyond the
    # path to the root. Scope-aligned content-defined batches stay within about one.
    assert sum(excess) / len(excess) <= 1.5, excess


def test_line_drift_redigests_nothing(tmp_path: Path) -> None:
    base = _functions(40)
    res = _redigest(tmp_path, base, ["# new header\n# comment\n\n", *base])
    assert res["l1_misses"] == 0
    assert res["higher_misses"] == 0


# ---------------------------------------------------------------------------
# 4. Every line resolves through every level up to the root
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_tokens", [40, 120, 350, 900])
def test_every_line_reaches_the_root_without_skipped_levels(tmp_path: Path, max_tokens: int) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    n_lines = len(src.read_text(encoding="utf-8").splitlines())
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        res = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=max_tokens)
        sid = res["snapshot_id"]
        top = db.get_max_level(sid)
        root = db.get_root_summary(sid)
        assert root is not None
        # Previously the root spanned only its children (L6-L182), so the `<?php` header lines had no node at all.
        assert (root["line_start"], root["line_end"]) == (1, n_lines)
        for line in range(1, n_lines + 1):
            levels = sorted({n["level"] for n in db.find_nodes_by_line(sid, line)})
            assert levels, f"line {line}: levels {levels}"
            assert levels == list(range(levels[0], top + 1)), f"line {line}: levels {levels}"
            assert levels[-1] == top
    finally:
        db.close()


def test_single_block_file_root_spans_the_whole_file(tmp_path: Path) -> None:
    src = tmp_path / "tiny.py"
    src.write_text("# header comment\n\ndef f(x):\n    return x + 1\n\n# trailing comment\n", encoding="utf-8")
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        res = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=900)
        root = db.get_root_summary(res["snapshot_id"])
        assert root is not None
        assert root["level"] == 1
        assert (root["line_start"], root["line_end"]) == (1, 6)
        assert [n["block_id"] for n in db.find_nodes_by_line(res["snapshot_id"], 6)] == [root["block_id"]]
    finally:
        db.close()


def test_line_command_explains_gap_and_shared_lines(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db_path = str(tmp_path / "d.sqlite")
    assert main(["digest", str(src), "--mock-llm", "--max-active-tokens", "40", "--db", db_path]) == 0
    capsys.readouterr()

    assert main(["line", str(src), "1", "--db", db_path]) == 0
    out = capsys.readouterr().out
    assert "[ROOT]" in out
    assert "no Level 1 block contains line 1" in out

    db = DigestDatabase(db_path)
    try:
        sid = db.list_latest_snapshots()[0]["snapshot_id"]
        l1 = db.get_nodes_by_level(sid, 1)
    finally:
        db.close()
    shared = next(a["line_end"] for a, b in itertools.pairwise(l1) if a["line_end"] == b["line_start"])
    assert main(["line", str(src), str(shared), "--db", db_path]) == 0
    assert f"line {shared} is shared by 2 Level 1 blocks" in capsys.readouterr().out

    assert main(["line", str(src), "9999", "--db", db_path]) == 1
    assert "the digest covers lines 1-" in capsys.readouterr().err
