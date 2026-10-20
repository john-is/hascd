"""Git provenance extractor and SQLite + FTS5 persistence engine for HASCD."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


class DigestNode(BaseModel):
    """Pydantic model validating all LLM responses across Level 1, 2, and N (Root)."""

    block_id: str = Field(description="e.g. 'L1_B014', 'L2_B003', 'L3_B001'")
    level: int = Field(description="Hierarchy level: 1 (mechanics), 2 (workflow), 3+ (business logic)")
    source_anchors: list[str] = Field(description="['L2400-L2550'] for L1; child block_ids ['L1_B013', 'L1_B014'] for L2+")
    preconditions: list[str] = Field(default_factory=list, description="Exact ancestor boolean/scope conditions required to reach this block")
    inputs_and_state_reads: list[str] = Field(default_factory=list, description="Superglobals, parameters, globals, DOM nodes, or DB tables read")
    mutations_and_side_effects: list[str] = Field(default_factory=list, description="DB writes, state mutations, echoed HTML/JS, returns")
    cross_references: list[str] = Field(default_factory=list, description="Helper functions called, AJAX endpoints, or external scripts triggered")
    summary_intent: str = Field(description="Strict 1-2 sentence synthesis: code mechanics at L1, workflow at L2, business logic at L3+")


def get_git_provenance(file_path: str, line_range: tuple[int, int] | None = None) -> dict[str, Any]:
    """Extract Git commit provenance, dirty state, and file SHA-256."""
    p = Path(file_path)
    file_bytes = p.read_bytes() if p.exists() else b""
    file_sha256 = hashlib.sha256(file_bytes).hexdigest()
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    commit_hash = "UNTRACKED"
    commit_time = now_iso
    git_is_dirty = 0

    file_dir = str(p.parent.resolve()) if p.exists() else None
    file_name = p.name

    try:
        # Check last commit of file
        r_log = subprocess.run(
            ["git", "log", "-n", "1", "--format=%H|%cI", "--", file_name],
            cwd=file_dir,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r_log.returncode == 0 and r_log.stdout.strip():
            parts = r_log.stdout.strip().split("|")
            if len(parts) == 2:
                commit_hash, commit_time = parts[0], parts[1]

        # Check dirty state
        r_status = subprocess.run(
            ["git", "status", "--porcelain", "--", file_name],
            cwd=file_dir,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r_status.returncode == 0 and r_status.stdout.strip():
            git_is_dirty = 1

        last_modified_commit = commit_hash
        last_modified_time = commit_time

        # Line-range provenance if tracked and line_range provided
        if line_range and commit_hash != "UNTRACKED":
            start_l, end_l = line_range
            r_line = subprocess.run(
                ["git", "log", "-n", "1", "-L", f"{start_l},{end_l}:{file_name}", "--format=%H|%cI", "--no-patch"],
                cwd=file_dir,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r_line.returncode == 0 and r_line.stdout.strip():
                line_parts = r_line.stdout.strip().split("|")
                if len(line_parts) == 2:
                    last_modified_commit, last_modified_time = line_parts[0], line_parts[1]

    except Exception:
        # Fallback for non-git environments or timeouts
        last_modified_commit = commit_hash
        last_modified_time = commit_time

    return {
        "file_sha256": file_sha256,
        "git_commit_hash": commit_hash,
        "git_commit_time": commit_time,
        "git_is_dirty": git_is_dirty,
        "last_modified_commit": last_modified_commit,
        "last_modified_time": last_modified_time,
    }


INIT_DDL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS file_snapshots (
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

CREATE TABLE IF NOT EXISTS digest_nodes (
    node_uid INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id INTEGER NOT NULL REFERENCES file_snapshots(snapshot_id) ON DELETE CASCADE,
    block_id TEXT NOT NULL,
    level INTEGER NOT NULL,
    is_root INTEGER NOT NULL DEFAULT 0,
    line_start INTEGER NOT NULL,
    line_end INTEGER NOT NULL,
    last_modified_commit TEXT,
    last_modified_time TEXT,
    content_hash TEXT NOT NULL,
    preconditions_json TEXT NOT NULL,
    inputs_reads_json TEXT NOT NULL,
    mutations_effects_json TEXT NOT NULL,
    cross_refs_json TEXT NOT NULL,
    summary_intent TEXT NOT NULL,
    UNIQUE(snapshot_id, block_id)
);

CREATE TABLE IF NOT EXISTS node_lineage (
    snapshot_id INTEGER NOT NULL REFERENCES file_snapshots(snapshot_id) ON DELETE CASCADE,
    parent_block_id TEXT NOT NULL,
    child_block_id TEXT NOT NULL,
    PRIMARY KEY (snapshot_id, parent_block_id, child_block_id)
);

CREATE TABLE IF NOT EXISTS file_symbols (
    symbol_id INTEGER PRIMARY KEY AUTOINCREMENT,
    snapshot_id INTEGER NOT NULL REFERENCES file_snapshots(snapshot_id) ON DELETE CASCADE,
    symbol_name TEXT NOT NULL,
    symbol_type TEXT NOT NULL,
    line_start INTEGER,
    line_end INTEGER
);

CREATE INDEX IF NOT EXISTS idx_snapshots_lookup ON file_snapshots(file_path, git_commit_hash);
CREATE INDEX IF NOT EXISTS idx_nodes_level ON digest_nodes(snapshot_id, level);
CREATE INDEX IF NOT EXISTS idx_nodes_lines ON digest_nodes(snapshot_id, line_start, line_end);
CREATE INDEX IF NOT EXISTS idx_nodes_content_hash ON digest_nodes(snapshot_id, level, content_hash);
CREATE INDEX IF NOT EXISTS idx_lineage_parent ON node_lineage(snapshot_id, parent_block_id);
CREATE INDEX IF NOT EXISTS idx_lineage_child ON node_lineage(snapshot_id, child_block_id);

CREATE VIRTUAL TABLE IF NOT EXISTS digest_nodes_fts USING fts5(
    block_id UNINDEXED,
    summary_intent,
    inputs_reads_json,
    mutations_effects_json,
    cross_refs_json,
    content='digest_nodes',
    content_rowid='node_uid'
);

CREATE TRIGGER IF NOT EXISTS trg_digest_nodes_ai AFTER INSERT ON digest_nodes BEGIN
    INSERT INTO digest_nodes_fts(rowid, block_id, summary_intent, inputs_reads_json, mutations_effects_json, cross_refs_json)
    VALUES (new.node_uid, new.block_id, new.summary_intent, new.inputs_reads_json, new.mutations_effects_json, new.cross_refs_json);
END;

CREATE TRIGGER IF NOT EXISTS trg_digest_nodes_ad AFTER DELETE ON digest_nodes BEGIN
    INSERT INTO digest_nodes_fts(digest_nodes_fts, rowid, block_id, summary_intent, inputs_reads_json, mutations_effects_json, cross_refs_json)
    VALUES ('delete', old.node_uid, old.block_id, old.summary_intent, old.inputs_reads_json, old.mutations_effects_json, old.cross_refs_json);
END;
"""


class DigestDatabase:
    """SQLite + FTS5 persistence engine managing file snapshots, digest nodes, and lineage."""

    def __init__(self, db_path: str = "./code_digests.sqlite") -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.executescript(INIT_DDL)

    def close(self) -> None:
        self.conn.close()

    def create_or_get_snapshot(
        self,
        file_path: str,
        file_sha256: str,
        git_commit_hash: str,
        git_commit_time: str,
        git_is_dirty: int,
        language: str,
        domain_hint: str = "",
    ) -> tuple[int, bool]:
        """Insert or fetch file snapshot. Returns (snapshot_id, already_complete)."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self.conn:
            row = self.conn.execute(
                """
                SELECT snapshot_id FROM file_snapshots
                WHERE file_path = ? AND git_commit_hash = ? AND file_sha256 = ?
                """,
                (file_path, git_commit_hash, file_sha256),
            ).fetchone()

            if row:
                snap_id = row["snapshot_id"]
                # Check if digestion previously finished (has a root node)
                has_root = self.conn.execute(
                    "SELECT 1 FROM digest_nodes WHERE snapshot_id = ? AND is_root = 1",
                    (snap_id,),
                ).fetchone()
                return snap_id, bool(has_root)

            cur = self.conn.execute(
                """
                INSERT INTO file_snapshots (
                    file_path, file_sha256, git_commit_hash, git_commit_time,
                    git_is_dirty, language, domain_hint, digested_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    file_path,
                    file_sha256,
                    git_commit_hash,
                    git_commit_time,
                    git_is_dirty,
                    language,
                    domain_hint,
                    now_iso,
                ),
            )
            return cur.lastrowid, False

    def get_latest_previous_snapshot(self, file_path: str, exclude_snapshot_id: int) -> int | None:
        """Return the most recent completed snapshot_id for file_path to power incremental sync."""
        row = self.conn.execute(
            """
            SELECT s.snapshot_id FROM file_snapshots s
            JOIN digest_nodes d ON s.snapshot_id = d.snapshot_id
            WHERE s.file_path = ? AND s.snapshot_id != ? AND d.is_root = 1
            ORDER BY s.snapshot_id DESC LIMIT 1
            """,
            (file_path, exclude_snapshot_id),
        ).fetchone()
        return row["snapshot_id"] if row else None

    def save_file_symbols(self, snapshot_id: int, symbols: list[dict[str, Any]]) -> None:
        """Persist extracted file symbols."""
        with self.conn:
            for s in symbols:
                self.conn.execute(
                    """
                    INSERT INTO file_symbols (snapshot_id, symbol_name, symbol_type, line_start, line_end)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        snapshot_id,
                        s["symbol_name"],
                        s["symbol_type"],
                        s.get("line_start"),
                        s.get("line_end"),
                    ),
                )

    def save_digest_node(
        self,
        snapshot_id: int,
        node: DigestNode,
        content_hash: str,
        line_start: int,
        line_end: int,
        last_commit: str = "",
        last_time: str = "",
        is_root: bool = False,
    ) -> int:
        """Persist a single DigestNode and its lineage edges."""
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO digest_nodes (
                    snapshot_id, block_id, level, is_root, line_start, line_end,
                    last_modified_commit, last_modified_time, content_hash,
                    preconditions_json, inputs_reads_json, mutations_effects_json,
                    cross_refs_json, summary_intent
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_id, block_id) DO UPDATE SET
                    line_start = excluded.line_start,
                    line_end = excluded.line_end,
                    content_hash = excluded.content_hash,
                    summary_intent = excluded.summary_intent,
                    is_root = excluded.is_root
                """,
                (
                    snapshot_id,
                    node.block_id,
                    node.level,
                    1 if is_root else 0,
                    line_start,
                    line_end,
                    last_commit,
                    last_time,
                    content_hash,
                    json.dumps(node.preconditions),
                    json.dumps(node.inputs_and_state_reads),
                    json.dumps(node.mutations_and_side_effects),
                    json.dumps(node.cross_references),
                    node.summary_intent,
                ),
            )
            node_uid = cur.lastrowid

            # Insert lineage for Level 2+ nodes
            if node.level > 1:
                for child_id in node.source_anchors:
                    self.conn.execute(
                        """
                        INSERT OR IGNORE INTO node_lineage (snapshot_id, parent_block_id, child_block_id)
                        VALUES (?, ?, ?)
                        """,
                        (snapshot_id, node.block_id, child_id),
                    )

            return node_uid

    def get_root_summary(self, snapshot_id: int) -> dict[str, Any] | None:
        """Retrieve the Root Node summary for snapshot_id."""
        row = self.conn.execute(
            "SELECT * FROM digest_nodes WHERE snapshot_id = ? AND is_root = 1",
            (snapshot_id,),
        ).fetchone()
        return dict(row) if row else None

    def get_children(self, snapshot_id: int, parent_block_id: str) -> list[dict[str, Any]]:
        """Retrieve direct child digest nodes for parent_block_id."""
        rows = self.conn.execute(
            """
            SELECT d.* FROM digest_nodes d
            JOIN node_lineage l ON d.snapshot_id = l.snapshot_id AND d.block_id = l.child_block_id
            WHERE l.snapshot_id = ? AND l.parent_block_id = ?
            ORDER BY d.line_start ASC
            """,
            (snapshot_id, parent_block_id),
        ).fetchall()
        return [dict(r) for r in rows]

    def find_nodes_by_line(self, snapshot_id: int, line_number: int) -> list[dict[str, Any]]:
        """Find the chain of nodes (L1 up to Root) covering a given line number."""
        rows = self.conn.execute(
            """
            SELECT * FROM digest_nodes
            WHERE snapshot_id = ? AND line_start <= ? AND line_end >= ?
            ORDER BY level ASC
            """,
            (snapshot_id, line_number, line_number),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_fts(self, snapshot_id: int, fts_query: str, limit: int = 5) -> list[dict[str, Any]]:
        """Search digest nodes using FTS5 full-text search index."""
        # Clean query for FTS5 syntax safety
        safe_query = fts_query.replace('"', '""')
        rows = self.conn.execute(
            """
            SELECT d.* FROM digest_nodes d
            JOIN digest_nodes_fts f ON d.node_uid = f.rowid
            WHERE d.snapshot_id = ? AND digest_nodes_fts MATCH ?
            LIMIT ?
            """,
            (snapshot_id, safe_query, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_nodes_by_level(self, snapshot_id: int, level: int) -> list[dict[str, Any]]:
        """Fetch all digest nodes for a specific hierarchy level."""
        rows = self.conn.execute(
            "SELECT * FROM digest_nodes WHERE snapshot_id = ? AND level = ? ORDER BY line_start ASC",
            (snapshot_id, level),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_nodes(self, snapshot_id: int) -> list[dict[str, Any]]:
        """Fetch all digest nodes ordered by level descending and line_start ascending."""
        rows = self.conn.execute(
            "SELECT * FROM digest_nodes WHERE snapshot_id = ? ORDER BY level DESC, line_start ASC",
            (snapshot_id,),
        ).fetchall()
        return [dict(r) for r in rows]
