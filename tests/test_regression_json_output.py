# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression Suite: --json output of every CLI command.

With --json, stdout carries exactly one JSON object (results and errors alike), so agents and scripts can parse
it without scraping text. Results carry file paths and line ranges, never code.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from hascd import api
from hascd.embeddings import MOCK_EMBED_MODEL
from hascd.main import main

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"


def _json(capsys: pytest.CaptureFixture[str], argv: list[str], status: int = 0) -> dict[str, Any]:
    assert main(argv) == status
    out = capsys.readouterr().out
    assert len(out.strip().splitlines()) == 1, out  # one object, nothing else on stdout
    data = json.loads(out)
    assert data["schema_version"] == api.SCHEMA_VERSION
    assert data["command"] == argv[0]
    return data


@pytest.fixture
def digested(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[str, str]:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = str(tmp_path / "d.sqlite")
    assert main(["digest", str(src), "--mock-llm", "--max-active-tokens", "120", "--db", db]) == 0
    capsys.readouterr()
    return str(src), db


def test_digest_json_reports_each_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    data = _json(capsys, ["digest", str(src), "--static-only", "--json", "--db", str(tmp_path / "d.sqlite")])
    assert data["exit_code"] == 0 and data["digested"] == 1 and data["failed"] == 0
    (result,) = data["files"]
    assert result["status"] == "digested" and result["file_path"] == str(src)
    assert result["l1_misses"] > 0 and result["max_level"] >= 2
    assert result["provenance"]["file_sha256"]


def test_digest_json_reports_failures_and_bad_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    data = _json(capsys, ["digest", str(tmp_path / "missing.php"), "--static-only", "--json"], status=1)
    assert data["error"]["code"] == "file_not_found"

    (tmp_path / "empty.py").write_text("# only a comment\n")
    data = _json(capsys, ["digest", str(tmp_path / "empty.py"), "--static-only", "--json", "--db", str(tmp_path / "d.sqlite")], status=1)
    assert data["error"]["code"] == "no_code"


def test_digest_json_warns_when_export_md_is_skipped(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for name in ("a.php", "b.php"):
        shutil.copy(FIXTURE, tmp_path / name)
    out_md = tmp_path / "report.md"
    data = _json(
        capsys,
        ["digest", str(tmp_path), "--min-lines", "1", "--static-only", "--json", "--export-md", str(out_md), "--db", str(tmp_path / "d.sqlite")],
    )
    assert data["digested"] == 2
    assert any("--export-md" in w for w in data["warnings"])
    assert not out_md.exists()


def test_overview_json(digested: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    src, db = digested
    index = _json(capsys, ["overview", "--json", "--db", db])
    (entry,) = index["files"]
    assert entry["file_path"].endswith("orders.php") and entry["root_summary"]

    data = _json(capsys, ["overview", src, "--json", "--db", db])
    assert data["file"]["stale"] is False and data["warnings"] == []
    assert data["complete"] and data["root"]["is_root"]
    assert data["blocks"] and all(b["level"] == data["breakdown_level"] for b in data["blocks"])
    assert all({"line_start", "line_end", "summary", "unreliable"} <= b.keys() for b in data["blocks"])


def test_inspect_json(digested: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    src, db = digested
    root_id = _json(capsys, ["overview", src, "--json", "--db", db])["root"]["block_id"]
    data = _json(capsys, ["inspect", src, root_id, "--json", "--db", db])
    block = data["block"]
    assert block["block_id"] == root_id and block["is_root"]
    for key in ("preconditions", "inputs_and_state_reads", "mutations_and_side_effects", "cross_references"):
        assert isinstance(block[key], list)
    assert data["children"]
    assert "code_text" not in block  # line ranges only; the caller reads the code itself


def test_line_json(digested: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    src, db = digested
    data = _json(capsys, ["line", src, "56", "--json", "--db", db])
    chain = data["chain"]
    assert chain[0]["level"] == 1 and chain[-1]["is_root"]
    assert all(n["line_start"] <= 56 <= n["line_end"] for n in chain)
    assert data["line"] == 56 and isinstance(data["notes"], list)


def test_search_json(digested: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    src, db = digested
    data = _json(capsys, ["search", "order_total", "--mode", "fts", "--json", "--db", db])
    assert data["mode"] == "fts" and data["hits"]
    assert all(h["text_match"] and h["similarity"] is None for h in data["hits"])

    data = _json(capsys, ["search", "discount", "--json", "--file", src, "--db", db])
    assert data["requested_mode"] == "hybrid" and data["mode"] == "hybrid"
    assert data["file"]["file_path"].endswith("orders.php")
    assert any(h["vector_match"] for h in data["hits"])

    empty = _json(capsys, ["search", "zzzqqqnotthere", "--mode", "fts", "--json", "--db", db])
    assert empty["hits"] == []


def test_search_json_falls_back_or_fails_without_vectors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = str(tmp_path / "d.sqlite")
    assert main(["digest", str(src), "--static-only", "--db", db]) == 0
    capsys.readouterr()
    data = _json(capsys, ["search", "order_total", "--json", "--db", db])
    assert data["mode"] == "fts" and any("no embeddings yet" in w for w in data["warnings"])
    err = _json(capsys, ["search", "order_total", "--mode", "vector", "--json", "--db", db], status=1)
    assert err["error"]["code"] == "vector_unavailable"


def test_symbols_json(digested: tuple[str, str], capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    src, db = digested
    data = _json(capsys, ["symbols", src, "--json", "--db", db])
    assert data["from_digest"] and data["symbols"]
    assert {"symbol_type", "symbol_name", "line_start", "line_end"} == set(data["symbols"][0])

    fresh = _json(capsys, ["symbols", src, "--type", "function", "--json", "--db", str(tmp_path / "none.sqlite")])
    assert not fresh["from_digest"] and all(s["symbol_type"] == "function" for s in fresh["symbols"])


def test_embed_json(digested: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    _, db = digested
    data = _json(capsys, ["embed", "--json", "--db", db])
    assert data["model"] == MOCK_EMBED_MODEL and data["added"] == 0
    assert data["embedded"] == data["total"] > 0 and data["pruned"] is None

    err = _json(capsys, ["embed", "--dims", "-1", "--json", "--db", db], status=2)
    assert err["error"]["code"] == "bad_argument"


def test_errors_are_json_objects(digested: tuple[str, str], capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    src, db = digested
    cases = [
        (["inspect", src, "L9_B999", "--json", "--db", db], "block_not_found"),
        (["line", src, "1", "--json", "--db", str(tmp_path / "nope.sqlite")], "no_database"),
        (["overview", "elsewhere.php", "--json", "--db", db], "not_digested"),
        (["line", src, "99999", "--json", "--db", db], "line_not_covered"),
    ]
    for argv, code in cases:
        data = _json(capsys, argv, status=1)
        assert data["error"]["code"] == code
        assert data["error"]["message"]


def test_stale_files_are_marked(digested: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    src, db = digested
    with open(src, "a", encoding="utf-8") as fh:
        fh.write("\n// edited after the digest\n")
    data = _json(capsys, ["overview", src, "--json", "--db", db])
    assert data["file"]["stale"] is True
    assert any("has changed since it was digested" in w for w in data["warnings"])


def test_text_output_is_unchanged_without_json(digested: tuple[str, str], capsys: pytest.CaptureFixture[str]) -> None:
    src, db = digested
    assert main(["line", src, "56", "--db", db]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Semantic Lineage for ") and "[Level 1]" in out
    with pytest.raises(json.JSONDecodeError):
        json.loads(out)
