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
from hascd.incremental_sync import (
    compute_generator_fingerprint,
    run_pipeline_with_incremental_cache,
)
from hascd.language_profiles import get_parser_and_profile
from hascd.main import main
from hascd.storage_db import (
    LEGACY_GENERATOR_FINGERPRINT,
    AmbiguousFileError,
    DigestDatabase,
)
from hascd.symbol_indexer import (
    _extract_name_from_signature,
    extract_file_symbols,
    match_symbols_for_slice,
)

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"


# ---------------------------------------------------------------------------
# 1. Cache is keyed by generator (client/model, prompts, hint, slicing)
# ---------------------------------------------------------------------------


def _resolved(db: DigestDatabase, query: str) -> dict[str, Any]:
    """resolve_snapshot_for_file, failing the test if no snapshot matches."""
    snap = db.resolve_snapshot_for_file(query)
    assert snap is not None, f"no snapshot for {query!r}"
    return snap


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
        # Reused nodes must carry mock summaries, never the static ones digested in between.
        l1_rows = db.get_nodes_by_level(mock_run["snapshot_id"], 1)
        assert l1_rows
        assert not any(r["summary_intent"].startswith("[Static") for r in l1_rows)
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
        assert _resolved(db, "x/index.php")["file_path"] == "x/index.php"
        assert _resolved(db, "./x/index.php")["file_path"] == "x/index.php"
        assert _resolved(db, "orders/index.php")["file_path"] == "y/orders/index.php"
        assert _resolved(db, str(tmp_path / "x" / "index.php"))["file_path"] == "x/index.php"
        with pytest.raises(AmbiguousFileError) as exc:
            db.resolve_snapshot_for_file("index.php")
        assert exc.value.candidates == ["x/index.php", "y/orders/index.php"]
    finally:
        db.close()


def test_resolve_treats_sql_like_wildcards_literally(tmp_path: Path) -> None:
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        db.create_or_get_snapshot("src/aXb.php", "sha", "UNTRACKED", "t", 0, "php", generator_fingerprint="g")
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
        assert "x/index.php" in err
        assert "y/orders/index.php" in err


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


# ---------------------------------------------------------------------------
# Snapshot selection for queries when one file has several snapshots
# ---------------------------------------------------------------------------


class _FailAfterFirstCall(MockLLMClient):
    cache_identity = "flaky-model"

    def generate_digest_node(self, *args: Any, **kwargs: Any) -> Any:
        if self.call_count >= 1:
            raise RuntimeError("LLM server down")
        return super().generate_digest_node(*args, **kwargs)


def _root_of_resolved(db: DigestDatabase, path: str) -> str | None:
    snap = db.resolve_snapshot_for_file(path)
    assert snap is not None
    root = db.get_root_summary(int(snap["snapshot_id"]))
    return root["summary_intent"] if root else None


def test_later_static_only_digest_does_not_hide_llm_digest(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        mock_run = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=350)
        run_pipeline_with_incremental_cache(str(src), db, StaticOnlyLLMClient(), max_active_tokens=350)

        assert _resolved(db, str(src))["snapshot_id"] == mock_run["snapshot_id"]
        listed = db.list_latest_snapshots()
        assert [s["snapshot_id"] for s in listed] == [mock_run["snapshot_id"]]
        assert not listed[0]["root_summary"].startswith("[Static")
        hits = db.search_global_fts("Workflow orchestrates")
        assert hits
        assert {h["snapshot_id"] for h in hits} == {mock_run["snapshot_id"]}
    finally:
        db.close()


def test_static_digest_of_newer_file_version_wins_over_older_llm_digest(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=350)
        src.write_text(FIXTURE.read_text(encoding="utf-8") + "\n<?php echo 'v2';\n", encoding="utf-8")
        static_v2 = run_pipeline_with_incremental_cache(str(src), db, StaticOnlyLLMClient(), max_active_tokens=350)
        # Fresher content beats generator preference: the older LLM digest has stale line numbers.
        assert _resolved(db, str(src))["snapshot_id"] == static_v2["snapshot_id"]
    finally:
        db.close()


def test_failed_digest_does_not_hide_complete_digest(tmp_path: Path) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        ok = run_pipeline_with_incremental_cache(str(src), db, MockLLMClient(), max_active_tokens=350)
        failing, src_path = _FailAfterFirstCall(), str(src)
        with pytest.raises(RuntimeError):
            run_pipeline_with_incremental_cache(src_path, db, failing, max_active_tokens=350)

        assert _resolved(db, str(src))["snapshot_id"] == ok["snapshot_id"]
        assert _root_of_resolved(db, str(src)) == ok["root_summary"]
        assert [s["snapshot_id"] for s in db.list_latest_snapshots()] == [ok["snapshot_id"]]
    finally:
        db.close()


def test_incomplete_only_digest_is_still_shown_and_flagged(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    shutil.copy(FIXTURE, tmp_path / "orders.php")
    db = DigestDatabase("d.sqlite")
    try:
        failing = _FailAfterFirstCall()
        with pytest.raises(RuntimeError):
            run_pipeline_with_incremental_cache("orders.php", db, failing, max_active_tokens=350)
        assert db.resolve_snapshot_for_file("orders.php") is not None
        assert _root_of_resolved(db, "orders.php") is None
    finally:
        db.close()

    assert main(["overview", "orders.php", "--db", "d.sqlite"]) == 0
    assert "incomplete digest" in capsys.readouterr().out


def test_snapshot_api_requires_generator_fingerprint(tmp_path: Path) -> None:
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        with pytest.raises(TypeError):
            db.create_or_get_snapshot("a.php", "sha", "c", "t", 0, "php")  # type: ignore[call-arg]
        with pytest.raises(ValueError):
            db.create_or_get_snapshot("a.php", "sha", "c", "t", 0, "php", generator_fingerprint="")
        with pytest.raises(TypeError):
            db.get_latest_previous_snapshot("a.php", 1)  # type: ignore[call-arg]
    finally:
        db.close()


def test_prerelease_fingerprint_schema_gains_identity_column(tmp_path: Path) -> None:
    db_path = tmp_path / "v2.sqlite"
    db = DigestDatabase(str(db_path))
    db.create_or_get_snapshot("a.php", "sha", "c", "t", 0, "php", generator_fingerprint="g", generator_identity="mock")
    db.close()

    conn = sqlite3.connect(db_path)
    conn.execute("ALTER TABLE file_snapshots DROP COLUMN generator_identity")
    conn.commit()
    conn.close()

    db = DigestDatabase(str(db_path))
    try:
        snap = db.resolve_snapshot_for_file("a.php")
        assert snap is not None
        assert snap["generator_identity"] == ""
        assert snap["generator_fingerprint"] == "g"
    finally:
        db.close()


# ---------------------------------------------------------------------------
# Queries follow the file version that is on disk
# ---------------------------------------------------------------------------

_V1 = "def a():\n    return 1\n"
_V2 = "\n\n\ndef a():\n    return 1\n\n\ndef b():\n    return 2\n"


def test_reverted_file_resolves_to_matching_older_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "f.py"
    db_file = "d.sqlite"
    f.write_text(_V1, encoding="utf-8")
    assert main(["digest", "f.py", "--static-only", "--db", db_file]) == 0
    f.write_text(_V2, encoding="utf-8")
    assert main(["digest", "f.py", "--static-only", "--db", db_file]) == 0
    f.write_text(_V1, encoding="utf-8")  # e.g. `git checkout` of an older branch
    assert main(["digest", "f.py", "--static-only", "--db", db_file]) == 0  # "already complete": no new snapshot
    capsys.readouterr()

    db = DigestDatabase(db_file)
    try:
        snap = db.resolve_snapshot_for_file("f.py")
        assert snap is not None
        assert snap["snapshot_id"] == 1
        assert snap["is_stale"] is False
        assert [s["snapshot_id"] for s in db.list_latest_snapshots()] == [1]
    finally:
        db.close()

    assert main(["line", "f.py", "1", "--db", db_file]) == 0
    captured = capsys.readouterr()
    assert "L1_B001" in captured.out
    assert "Warning" not in captured.err


def test_changed_file_without_redigest_warns_but_still_answers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "f.py"
    f.write_text(_V2, encoding="utf-8")
    assert main(["digest", "f.py", "--static-only", "--db", "d.sqlite"]) == 0
    f.write_text(_V2 + "\n\ndef c():\n    return 3\n", encoding="utf-8")
    capsys.readouterr()

    for argv in (["overview", "f.py"], ["inspect", "f.py", "L1_B001"], ["line", "f.py", "5"], ["search", "Static", "--file", "f.py"]):
        rc = main([*argv, "--db", "d.sqlite"])
        captured = capsys.readouterr()
        assert rc == 0, argv
        assert "has changed since it was digested" in captured.err, argv
        assert captured.out.strip(), argv

    db = DigestDatabase("d.sqlite")
    try:
        assert _resolved(db, "f.py")["is_stale"] is True
    finally:
        db.close()


def test_missing_file_is_not_reported_stale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "f.py"
    f.write_text(_V1, encoding="utf-8")
    assert main(["digest", "f.py", "--static-only", "--db", "d.sqlite"]) == 0
    f.unlink()

    db = DigestDatabase("d.sqlite")
    try:
        snap = db.resolve_snapshot_for_file("f.py")
        assert snap is not None
        assert snap["is_stale"] is False
        assert snap["on_disk_sha256"] is None
    finally:
        db.close()


def test_on_disk_match_beats_generator_and_completeness_preferences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    f = tmp_path / "orders.php"
    shutil.copy(FIXTURE, f)
    db = DigestDatabase("d.sqlite")
    try:
        static_v1 = run_pipeline_with_incremental_cache("orders.php", db, StaticOnlyLLMClient(), max_active_tokens=350)
        f.write_text(FIXTURE.read_text(encoding="utf-8") + "\n<?php echo 'v2';\n", encoding="utf-8")
        run_pipeline_with_incremental_cache("orders.php", db, MockLLMClient(), max_active_tokens=350)
        shutil.copy(FIXTURE, f)
        # The only snapshot of the on-disk content is a static one; an LLM digest of other content must not win.
        assert _resolved(db, "orders.php")["snapshot_id"] == static_v1["snapshot_id"]

        # A partial digest of the on-disk content beats a complete digest of different content (correct lines).
        f.write_text(FIXTURE.read_text(encoding="utf-8") + "\n<?php echo 'v3';\n", encoding="utf-8")
        failing = _FailAfterFirstCall()
        with pytest.raises(RuntimeError):
            run_pipeline_with_incremental_cache("orders.php", db, failing, max_active_tokens=350)
        snap = _resolved(db, "orders.php")
        assert snap["is_complete"] == 0
        assert snap["is_stale"] is False
    finally:
        db.close()
