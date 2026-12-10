# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression Suite: generator-fingerprinted cache, unambiguous file resolution, and symbol matching speed."""

from __future__ import annotations

import random
import re
import shutil
import sqlite3
import time
from pathlib import Path
from typing import Any

import pytest

from hascd.digester_loop import MockLLMClient, OpenAILLMClient, StaticOnlyLLMClient
from hascd.incremental_sync import compute_generator_fingerprint, run_pipeline_with_incremental_cache
from hascd.language_profiles import get_parser_and_profile
from hascd.main import main
from hascd.storage_db import LEGACY_GENERATOR_FINGERPRINT, AmbiguousFileError, DigestDatabase
from hascd.symbol_indexer import _extract_name_from_signature, extract_file_symbols, match_symbols_for_slice

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"


# ---------------------------------------------------------------------------
# 1. Cache is keyed by generator (client/model, prompts, hint, slicing)
# ---------------------------------------------------------------------------


def test_static_only_digest_does_not_satisfy_later_llm_digest(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        static_run = run_pipeline_with_incremental_cache(str(src), db, StaticOnlyLLMClient(), max_active_tokens=350)
        assert static_run["l1_misses"] > 0

        mock = MockLLMClient()
        llm_run = run_pipeline_with_incremental_cache(str(src), db, mock, max_active_tokens=350)
        assert llm_run["snapshot_id"] != static_run["snapshot_id"]
        assert llm_run["l1_hits"] == 0
        assert mock.call_count == llm_run["l1_misses"] + llm_run["higher_misses"] > 0
        assert not llm_run["root_summary"].startswith("[Static")

        # Same generator again -> fully cached, zero calls
        mock_again = MockLLMClient()
        rerun = run_pipeline_with_incremental_cache(str(src), db, mock_again, max_active_tokens=350)
        assert rerun["snapshot_id"] == llm_run["snapshot_id"]
        assert mock_again.call_count == 0
    finally:
        db.close()


def test_incremental_cache_only_reuses_same_generator(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=350)

        # Edit the file, then digest with --static-only: must NOT reuse mock nodes...
        src.write_text("<?php\n// header comment\n" + FIXTURE.read_text(encoding="utf-8")[len("<?php\n") :], encoding="utf-8")
        static_run = run_pipeline_with_incremental_cache(str(src), db, StaticOnlyLLMClient(), max_active_tokens=350)
        assert static_run["l1_hits"] == 0

        # ...while a mock re-digest of the edited file reuses the earlier mock snapshot's L1 nodes.
        mock = MockLLMClient()
        mock_run = run_pipeline_with_incremental_cache(str(src), db, mock, max_active_tokens=350)
        assert mock_run["l1_hits"] > 0
        assert mock_run["l1_misses"] < mock_run["l1_hits"] + mock_run["l1_misses"]
    finally:
        db.close()


def test_changing_hint_triggers_redigest(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), domain_hint="A", max_active_tokens=350)
        mock = MockLLMClient()
        run_pipeline_with_incremental_cache(str(src), db, mock, domain_hint="B", max_active_tokens=350)
        assert mock.call_count > 0
    finally:
        db.close()


def test_fingerprint_distinguishes_generators() -> None:
    def fp(client: Any, **kw: Any) -> str:
        base = {"language": "php", "domain_hint": "", "max_active_tokens": 900, "max_prompt_tokens": 3000}
        base.update(kw)
        return compute_generator_fingerprint(client, **base)

    a = OpenAILLMClient(base_url="http://h:1/v1/chat/completions", model_name="m1")
    b = OpenAILLMClient(base_url="http://h:1/v1/chat/completions", model_name="m2")
    c = OpenAILLMClient(base_url="http://h:2/v1/chat/completions", model_name="m1")
    fps = {fp(a), fp(b), fp(c), fp(MockLLMClient()), fp(StaticOnlyLLMClient())}
    assert len(fps) == 5
    assert fp(a) == fp(OpenAILLMClient(base_url="http://h:1/v1/chat/completions", model_name="m1"))
    assert fp(a) != fp(a, domain_hint="x")
    assert fp(a) != fp(a, max_active_tokens=500)
    assert fp(a) != fp(a, max_prompt_tokens=2000)
    assert fp(a) != fp(a, language="javascript")


_LEGACY_SNAPSHOTS_DDL = """
CREATE TABLE file_snapshots (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    git_commit_hash TEXT NOT NULL,
    git_commit_time TEXT NOT NULL,
    git_is_dirty INTEGER NOT NULL,
    language TEXT NOT NULL,
    domain_hint TEXT,
    digested_at TEXT NOT NULL,
    UNIQUE(file_path, git_commit_hash, file_sha256)
);
"""


def test_legacy_database_is_migrated_without_losing_digests(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db_path = tmp_path / "legacy.sqlite"

    # Build a digest with the current schema, then rewrite file_snapshots into the v1 (pre-fingerprint) shape.
    db = DigestDatabase(str(db_path))
    tele = run_pipeline_with_incremental_cache(str(src), db, StaticOnlyLLMClient(), max_active_tokens=350)
    node_count = len(db.get_all_nodes(tele["snapshot_id"]))
    db.close()

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = OFF")
    # Keep child-table REFERENCES pointing at "file_snapshots" while swapping the table (true v1 layout).
    conn.execute("PRAGMA legacy_alter_table = ON")
    conn.executescript(
        "BEGIN;"
        "ALTER TABLE file_snapshots RENAME TO fs_tmp;"
        + _LEGACY_SNAPSHOTS_DDL
        + "INSERT INTO file_snapshots SELECT snapshot_id, file_path, file_sha256, git_commit_hash, git_commit_time,"
        " git_is_dirty, language, domain_hint, digested_at FROM fs_tmp;"
        "DROP TABLE fs_tmp; COMMIT;"
    )
    assert "generator_fingerprint" not in {r[1] for r in conn.execute("PRAGMA table_info(file_snapshots)")}
    assert "fs_tmp" not in "".join(r[0] or "" for r in conn.execute("SELECT sql FROM sqlite_master"))
    conn.close()

    db = DigestDatabase(str(db_path))
    try:
        snap = db.resolve_snapshot_for_file(str(src))
        assert snap is not None
        assert snap["generator_fingerprint"] == LEGACY_GENERATOR_FINGERPRINT
        assert len(db.get_all_nodes(int(snap["snapshot_id"]))) == node_count
        assert db.conn.execute("PRAGMA foreign_key_check").fetchall() == []
        db.verify_fts_integrity()

        # Legacy digests are never reused as cache; a fresh generator digest of the same file version works.
        mock = MockLLMClient()
        new = run_pipeline_with_incremental_cache(str(src), db, mock, max_active_tokens=350)
        assert new["snapshot_id"] != snap["snapshot_id"]
        assert mock.call_count > 0
    finally:
        db.close()


# ---------------------------------------------------------------------------
# 2. File resolution never silently returns a different file
# ---------------------------------------------------------------------------


def _digest_two_index_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "x").mkdir()
    (tmp_path / "y" / "orders").mkdir(parents=True)
    shutil.copy(FIXTURE, tmp_path / "x" / "index.php")
    (tmp_path / "y" / "orders" / "index.php").write_text("<?php\nfunction other_fn() { return 1; }\n", encoding="utf-8")
    db_file = "d.sqlite"
    for f in ("x/index.php", "y/orders/index.php"):
        assert main(["digest", f, "--static-only", "--db", db_file]) == 0
    return db_file


def test_resolve_matches_whole_path_components_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_file = _digest_two_index_files(tmp_path, monkeypatch)
    db = DigestDatabase(db_file)
    try:
        assert db.resolve_snapshot_for_file("z/index.php") is None
        assert db.resolve_snapshot_for_file("rders/index.php") is None
        assert db.resolve_snapshot_for_file("x/index.php")["file_path"] == "x/index.php"
        assert db.resolve_snapshot_for_file("./x/index.php")["file_path"] == "x/index.php"
        assert db.resolve_snapshot_for_file("orders/index.php")["file_path"] == "y/orders/index.php"
        assert db.resolve_snapshot_for_file(str(tmp_path / "x" / "index.php"))["file_path"] == "x/index.php"
        with pytest.raises(AmbiguousFileError) as exc:
            db.resolve_snapshot_for_file("index.php")
        assert exc.value.candidates == ["x/index.php", "y/orders/index.php"]
    finally:
        db.close()


def test_resolve_treats_sql_like_wildcards_literally(tmp_path: Path) -> None:
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        db.create_or_get_snapshot("src/aXb.php", "sha", "UNTRACKED", "t", 0, "php")
        assert db.resolve_snapshot_for_file("a_b.php") is None
        assert db.resolve_snapshot_for_file("%.php") is None
    finally:
        db.close()


def test_cli_reports_ambiguous_and_unknown_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    db_file = _digest_two_index_files(tmp_path, monkeypatch)
    capsys.readouterr()

    assert main(["overview", "z/index.php", "--db", db_file]) == 1
    assert "No snapshot found for 'z/index.php'" in capsys.readouterr().err

    for argv in (
        ["overview", "index.php"],
        ["inspect", "index.php", "L1_B001"],
        ["line", "index.php", "3"],
        ["search", "other_fn", "--file", "index.php"],
        ["symbols", "index.php"],
    ):
        assert main([*argv, "--db", db_file]) == 1, argv
        err = capsys.readouterr().err
        assert "matches multiple digested files" in err
        assert "x/index.php" in err and "y/orders/index.php" in err


def test_symbols_ignores_stale_snapshot_when_file_changed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    src = tmp_path / "svc.py"
    src.write_text("def alpha():\n    return 1\n", encoding="utf-8")
    assert main(["digest", "svc.py", "--static-only", "--db", "d.sqlite"]) == 0
    capsys.readouterr()

    src.write_text("def alpha():\n    return 1\n\n\ndef beta_added_later():\n    return 2\n", encoding="utf-8")
    assert main(["symbols", "svc.py", "--db", "d.sqlite"]) == 0
    assert "beta_added_later" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# 4. Symbol matching: same results as the per-symbol regex reference, much faster
# ---------------------------------------------------------------------------


def _reference_match_symbols_for_slice(
    raw_code: str,
    all_symbols: list[dict[str, Any]],
    max_items: int = 15,
    slice_line_start: int = 0,
    slice_line_end: int = 0,
) -> list[str]:
    """Verbatim copy of the pre-optimization implementation (one compiled regex per symbol)."""
    matched: list[str] = []
    seen_formatted: set[str] = set()
    for sym in all_symbols:
        name = sym["symbol_name"]
        stype = sym["symbol_type"]
        l_start = sym.get("line_start") or 0
        l_end = sym.get("line_end") or 0
        ident = sym.get("ident") or _extract_name_from_signature(name, stype)
        if len(ident) < 2:
            continue
        is_hit = False
        if stype == "state_access" or name.startswith("endpoint: "):
            is_hit = ident in raw_code or name in raw_code
        else:
            prefix_guard = r"(?<![a-zA-Z0-9_$])" if not ident.startswith("$") else r"(?<![a-zA-Z0-9_])"
            pat = re.compile(rf"{prefix_guard}{re.escape(ident)}(?![a-zA-Z0-9_])")
            hits = list(pat.finditer(raw_code))
            if hits:
                is_self_decl = (
                    slice_line_start > 0
                    and slice_line_end >= slice_line_start
                    and slice_line_start <= l_start <= slice_line_end
                )
                is_hit = not (is_self_decl and len(hits) <= 1)
        if is_hit:
            if stype == "function":
                fmt = f"func {name} [L{l_start}-L{l_end}]"
            elif stype == "class":
                fmt = f"class {name} [L{l_start}-L{l_end}]"
            elif stype == "state_access":
                fmt = f"{name} [State]"
            elif stype == "js_bridge":
                fmt = f"js_bridge {name} [L{l_start}-L{l_end}]"
            else:
                fmt = f"{name} [L{l_start}-L{l_end}]"
            if fmt not in seen_formatted:
                seen_formatted.add(fmt)
                matched.append(fmt)
                if len(matched) >= max_items:
                    break
    return matched


def test_symbol_matching_equivalent_to_reference_on_fixture_slices() -> None:
    from hascd.ast_slicer import slice_cst

    source = FIXTURE.read_bytes()
    parser, profile = get_parser_and_profile(str(FIXTURE))
    tree = parser.parse(source)
    syms = extract_file_symbols(source, tree.root_node, profile)
    for max_tokens in (60, 150, 350, 900):
        for s in slice_cst(tree.root_node, source, profile, max_tokens=max_tokens):
            kw = {"slice_line_start": s["line_start"], "slice_line_end": s["line_end"]}
            assert match_symbols_for_slice(s["raw_code"], syms, **kw) == _reference_match_symbols_for_slice(
                s["raw_code"], syms, **kw
            )


def test_symbol_matching_equivalent_to_reference_on_adversarial_identifiers() -> None:
    rng = random.Random(1234)
    idents = ["foo", "foo_bar", "_x", "Foo2", "bar", "$foo", "$x", "a.b", "fo", "9lives", "x"]
    syms: list[dict[str, Any]] = []
    for i, ident in enumerate(idents):
        syms.append({"symbol_name": f"function {ident}()", "ident": ident, "symbol_type": "function",
                     "line_start": i + 1, "line_end": i + 2})
        syms.append({"symbol_name": f"class {ident}", "ident": ident, "symbol_type": "class",
                     "line_start": i + 3, "line_end": i + 9})
    syms.append({"symbol_name": "function noIdent()", "symbol_type": "function", "line_start": 4, "line_end": 4})
    pieces = ["foo", "foo_bar", "$foo", "$$foo", "a.b", "fo", "9lives", "Foo2", "bar", "noIdent", "x", "$x",
              " ", "(", ")", ".", "$", "_", "\n", "->", "::", "é", "1", "foobar", "barfoo"]
    for _ in range(3000):
        code = "".join(rng.choice(pieces) for _ in range(rng.randint(0, 25)))
        start = rng.randint(0, 6)
        end = start + rng.randint(-1, 6)
        kw = {"slice_line_start": start, "slice_line_end": end, "max_items": rng.choice([3, 15, 100])}
        assert match_symbols_for_slice(code, syms, **kw) == _reference_match_symbols_for_slice(code, syms, **kw), code


def test_symbol_matching_scales_to_thousands_of_symbols() -> None:
    lines = ["<?php"]
    for i in range(4000):
        lines += [f"function f{i}($a) {{", f"  $x = $_POST['k{i}'];", f"  return f{(i + 1) % 4000}($x);", "}"]
    source = "\n".join(lines).encode("utf-8")
    parser, profile = get_parser_and_profile("big.php")
    syms = extract_file_symbols(source, parser.parse(source).root_node, profile)
    assert len(syms) >= 8000

    chunk = "\n".join(lines[1:401])  # ~100 functions per slice, 40 slices
    started = time.perf_counter()
    for _ in range(40):
        assert match_symbols_for_slice(chunk, syms)
    # Previously ~0.1-0.27s per slice (one regex compile per symbol); now a few ms.
    assert time.perf_counter() - started < 3.0
