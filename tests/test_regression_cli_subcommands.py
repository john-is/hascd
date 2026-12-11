# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Strict Regression Suite: CLI Subcommands, Directory Filtering, Static-Only Mode & Exit Codes."""

from __future__ import annotations

from pathlib import Path

import pytest

from hascd.main import main


def test_cli_all_subcommands_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Verify digest (file, directory --min-lines, --static-only), overview, inspect, line, search, and symbols."""
    work = tmp_path / "project"
    work.mkdir()
    db_file = tmp_path / ".generated" / "hascd" / "code_digests.sqlite"

    small_py = work / "tiny_helper.py"
    small_py.write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")

    large_py = work / "order_engine.py"
    large_lines = [
        "import os",
        "class OrderEngine:",
    ]
    for i in range(1, 14):
        large_lines.extend(
            [
                f"    def stage_{i}_handler(self, order_id: int) -> str:",
                f"        env_key = os.environ.get('ORDER_STAGE_{i}_FLAG')",
                f"        if order_id > {i * 100} and env_key:",
                f"            return f'ESCALATED_STAGE_{i}:{{order_id}}'",
                f"        return f'STANDARD_STAGE_{i}:{{order_id}}'",
                "",
            ]
        )
    large_py.write_text("\n".join(large_lines), encoding="utf-8")
    assert len(large_lines) >= 75

    # 1. `symbols` works zero-LLM BEFORE any database exists!
    rc = main(["symbols", str(large_py), "--db", str(db_file)])
    assert rc == 0
    out_sym = capsys.readouterr().out
    assert "Static Symbols for" in out_sym
    assert "OrderEngine" in out_sym
    assert "ORDER_STAGE_1_FLAG" in out_sym

    # 2. `digest` on directory with `--min-lines 50` must digest `order_engine.py` and skip `tiny_helper.py`
    rc = main([
        "digest",
        str(work),
        "--min-lines",
        "50",
        "--max-active-tokens",
        "80",
        "--mock-llm",
        "--db",
        str(db_file),
    ])
    assert rc == 0
    out_dig = capsys.readouterr().out
    assert "order_engine.py" in out_dig
    assert "tiny_helper.py" not in out_dig

    # 3. `overview` (repo-wide list) and `overview <file>`
    rc = main(["overview", "--db", str(db_file)])
    assert rc == 0
    out_ov_all = capsys.readouterr().out
    assert "Digested Files (1):" in out_ov_all
    assert "order_engine.py" in out_ov_all

    rc = main(["overview", "order_engine.py", "--db", str(db_file)])
    assert rc == 0
    out_ov_file = capsys.readouterr().out
    assert "Max Level" in out_ov_file
    assert "Breakdown" in out_ov_file

    # 4. `inspect` on L1_B001 and on non-existent block
    rc = main(["inspect", "order_engine.py", "L1_B001", "--db", str(db_file)])
    assert rc == 0
    out_insp = capsys.readouterr().out
    assert "Block         : L1_B001" in out_insp

    rc_bad_blk = main(["inspect", "order_engine.py", "L99_B999", "--db", str(db_file)])
    assert rc_bad_blk == 1
    capsys.readouterr()

    # 5. `line` lookup (valid line -> 0, out-of-range line -> 1)
    rc = main(["line", "order_engine.py", "15", "--db", str(db_file)])
    assert rc == 0
    out_line = capsys.readouterr().out
    assert "Semantic Lineage for" in out_line
    assert "[ROOT]" in out_line

    rc_bad_line = main(["line", "order_engine.py", "99999", "--db", str(db_file)])
    assert rc_bad_line == 1
    capsys.readouterr()

    # 6. `search` with special characters / env var token
    rc = main(["search", "ORDER_STAGE_1_FLAG", "--db", str(db_file)])
    assert rc == 0
    out_search = capsys.readouterr().out
    assert "Hybrid (FTS5 + vector) Matches" in out_search
    assert "order_engine.py" in out_search

    # 7. `--static-only` digestion mode works completely offline without MockLLM or live server
    static_db = tmp_path / "static_only.sqlite"
    rc_static = main([
        "digest",
        str(small_py),
        "--static-only",
        "--db",
        str(static_db),
    ])
    assert rc_static == 0
    out_static = capsys.readouterr().out
    assert "[Static L1]" in out_static

    # 8. Missing target path returns exit code 1
    rc_missing = main(["digest", str(tmp_path / "does_not_exist.py"), "--mock-llm", "--db", str(static_db)])
    assert rc_missing == 1
