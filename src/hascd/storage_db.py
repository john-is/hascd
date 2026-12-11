# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Git provenance extractor and SQLite + FTS5 persistence engine for HASCD."""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import sqlite3
import subprocess
from collections.abc import Sequence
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


def _epoch_and_tz_to_iso(epoch_str: str, tz_str: str) -> str:
    """Convert git porcelain committer-time (epoch) and committer-tz (+HHMM) to ISO-8601."""
    try:
        epoch = int(epoch_str)
        m = re.match(r"^([+-])(\d{2})(\d{2})$", tz_str.strip())
        if m:
            sign = 1 if m.group(1) == "+" else -1
            offset = datetime.timedelta(hours=int(m.group(2)), minutes=int(m.group(3))) * sign
            tz = datetime.timezone(offset)
        else:
            tz = datetime.UTC
        return datetime.datetime.fromtimestamp(epoch, tz=tz).isoformat()
    except (ValueError, OverflowError, OSError):
        return datetime.datetime.now(datetime.UTC).isoformat()


def get_git_provenance(file_path: str, line_range: tuple[int, int] | None = None) -> dict[str, Any]:
    """Extract Git commit provenance, dirty state, and file SHA-256."""
    p = Path(file_path)
    file_bytes = p.read_bytes() if p.exists() else b""
    file_sha256 = hashlib.sha256(file_bytes).hexdigest()
    now_iso = datetime.datetime.now(datetime.UTC).isoformat()

    commit_hash = "UNTRACKED"
    commit_time = now_iso
    git_is_dirty = 0

    file_dir = str(p.parent.resolve()) if p.exists() else None
    file_name = p.name

    try:
        r_log = subprocess.run(
            ["git", "log", "-n", "1", "--format=%H|%cI", "--", file_name],
            cwd=file_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r_log.returncode == 0 and r_log.stdout.strip():
            parts = r_log.stdout.strip().split("|")
            if len(parts) == 2:
                commit_hash, commit_time = parts[0], parts[1]

        r_status = subprocess.run(
            ["git", "status", "--porcelain", "--", file_name],
            cwd=file_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r_status.returncode == 0 and r_status.stdout.strip():
            git_is_dirty = 1

        last_modified_commit = commit_hash
        last_modified_time = commit_time

        if line_range and commit_hash != "UNTRACKED":
            start_l, end_l = line_range
            r_line = subprocess.run(
                ["git", "log", "-n", "1", "-L", f"{start_l},{end_l}:{file_name}", "--format=%H|%cI", "--no-patch"],
                cwd=file_dir,
                check=False,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if r_line.returncode == 0 and r_line.stdout.strip():
                line_parts = r_line.stdout.strip().splitlines()[0].split("|")
                if len(line_parts) == 2:
                    last_modified_commit, last_modified_time = line_parts[0], line_parts[1]

    except (OSError, subprocess.SubprocessError, ValueError):
        # git missing, timed out, or emitted undecodable output: keep the file-level provenance.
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


def get_line_blame_map(
    file_path: str,
    fallback_commit: str = "UNTRACKED",
    fallback_time: str = "",
) -> dict[int, tuple[str, str, tuple[int, int]]]:
    """Run single-pass `git blame --line-porcelain` to map 1-based line -> (commit_sha, commit_iso, recency_key).

    Uses reverse topological commit rank from `git rev-list HEAD` combined with committer epoch so
    commits created within the same 1-second Unix timestamp still order deterministically (child > parent).
    Uncommitted working-tree lines ('0000...0000') fall back to (fallback_commit, fallback_time).
    """
    p = Path(file_path)
    if not p.is_file() or fallback_commit == "UNTRACKED":
        return {}

    file_dir = str(p.parent.resolve())
    file_name = p.name

    try:
        r_blame = subprocess.run(
            ["git", "blame", "--line-porcelain", "--", file_name],
            cwd=file_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if r_blame.returncode != 0 or not r_blame.stdout:
            return {}

        # Obtain deterministic commit ancestry order (HEAD first -> highest rank)
        commit_rank: dict[str, int] = {}
        r_rev = subprocess.run(
            ["git", "log", "--format=%H", "--", file_name],
            cwd=file_dir,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if r_rev.returncode == 0 and r_rev.stdout:
            shas = [ln.strip() for ln in r_rev.stdout.splitlines() if ln.strip()]
            total = len(shas)
            for idx, s_hash in enumerate(shas):
                commit_rank[s_hash] = total - idx
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}

    raw_entries: list[tuple[int, str, int, str]] = []
    curr_sha = ""
    curr_final_line = 0
    curr_epoch = 0
    curr_tz = "+0000"

    header_re = re.compile(r"^([0-9a-f]{40})\s+\d+\s+(\d+)(?:\s+\d+)?$")

    for line in r_blame.stdout.splitlines():
        m = header_re.match(line)
        if m:
            curr_sha = m.group(1)
            curr_final_line = int(m.group(2))
            curr_epoch = 0
            curr_tz = "+0000"
        elif line.startswith("committer-time "):
            try:
                curr_epoch = int(line[len("committer-time ") :].strip())
            except ValueError:
                curr_epoch = 0
        elif line.startswith("committer-tz "):
            curr_tz = line[len("committer-tz ") :].strip()
        elif line.startswith("\t"):
            if curr_final_line > 0:
                raw_entries.append((curr_final_line, curr_sha, curr_epoch, curr_tz))
            curr_final_line = 0

    zero_sha = "0" * 40
    top_rank = len(commit_rank) + 1
    result: dict[int, tuple[str, str, tuple[int, int]]] = {}
    for ln, sha, epoch, tz in raw_entries:
        if sha == zero_sha:
            result[ln] = (fallback_commit, fallback_time, (top_rank, epoch))
        else:
            iso = _epoch_and_tz_to_iso(str(epoch), tz) if epoch > 0 else fallback_time
            recency_key = (commit_rank.get(sha, 0), epoch)
            result[ln] = (sha, iso, recency_key)

    return result


def sanitize_fts_query(raw_query: str) -> str:
    """Sanitize arbitrary user query strings (paths, hyphens, PHP superglobals, operators) into safe FTS5 terms."""
    tokens = re.findall(r"[A-Za-z0-9_]+", raw_query or "")
    if not tokens:
        return ""
    return " ".join(f'"{tok}"' for tok in tokens)


def _snapshots_table_ddl(table_name: str) -> str:
    """DDL for file_snapshots; a snapshot is keyed by file content AND by how its digest was generated."""
    return f"""
CREATE TABLE IF NOT EXISTS {table_name} (
    snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
    file_path TEXT NOT NULL,
    file_sha256 TEXT NOT NULL,
    git_commit_hash TEXT NOT NULL,
    git_commit_time TEXT NOT NULL,
    git_is_dirty INTEGER NOT NULL,
    language TEXT NOT NULL,
    domain_hint TEXT,
    digested_at TEXT NOT NULL,
    generator_fingerprint TEXT NOT NULL DEFAULT '',
    generator_identity TEXT NOT NULL DEFAULT '',
    UNIQUE(file_path, git_commit_hash, file_sha256, generator_fingerprint)
);
"""


# Fingerprint assigned to snapshots created before generator fingerprints existed (schema v1).
# It never equals a real fingerprint, so legacy digests stay queryable but are never reused as cache.
LEGACY_GENERATOR_FINGERPRINT = "legacy"

# generator_identity of the zero-LLM --static-only client. Queries rank such digests below LLM digests
# of the same file version, so a later --static-only run never hides an LLM digest.
STATIC_ONLY_GENERATOR_IDENTITY = "static-only"


def file_sha256_if_exists(path: str) -> str | None:
    """Return the SHA-256 of the file at path, or None if it does not exist or cannot be read."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest() if os.path.isfile(path) else None
    except OSError:
        return None


def pick_preferred_snapshot(rows: list[dict[str, Any]], current_sha256: str | None = None) -> dict[str, Any] | None:
    """Choose which snapshot of ONE file_path queries should show.

    rows need snapshot_id, file_sha256, generator_identity and is_complete (has a root node).
    current_sha256 is the SHA-256 of the file as it is on disk now (None if unknown or missing).

    0. If some snapshots match the file on disk, consider only those: their line numbers are correct.
       This also covers reverting a file (e.g. switching git branches), where the matching snapshot is
       older than snapshots of the version that was reverted. Otherwise fall through and the caller
       marks the result stale.
    1. Take the newest complete snapshot; its file_sha256 is the freshest fully digested version.
       Incomplete snapshots (failed or interrupted digests) never hide a complete one.
    2. Among complete snapshots of that same file version, prefer LLM digests over --static-only ones,
       then the newest.
    3. If nothing is complete, fall back to the newest snapshot so partial results stay visible.
    """
    if not rows:
        return None
    if current_sha256 is not None:
        on_disk = [r for r in rows if r["file_sha256"] == current_sha256]
        if on_disk:
            rows = on_disk
    complete = [r for r in rows if r["is_complete"]]
    if not complete:
        return max(rows, key=lambda r: r["snapshot_id"])
    newest = max(complete, key=lambda r: r["snapshot_id"])
    same_version = [r for r in complete if r["file_sha256"] == newest["file_sha256"]]
    llm_made = [r for r in same_version if r["generator_identity"] != STATIC_ONLY_GENERATOR_IDENTITY]
    return max(llm_made or same_version, key=lambda r: r["snapshot_id"])


INIT_DDL = (
    """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
"""
    + _snapshots_table_ddl("file_snapshots")
    + """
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
    code_text TEXT NOT NULL DEFAULT '',
    -- Comma-separated summary defects (digester_loop.DEFECT_LABELS keys) that survived the corrective retry.
    quality_flags TEXT NOT NULL DEFAULT '',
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

-- Vectors of summaries and code chunks, keyed by the text's hash so a text is embedded once per model and size.
-- dims is the requested size (0 = the model's native size); the stored vector is L2-normalized float32.
CREATE TABLE IF NOT EXISTS node_embeddings (
    text_hash TEXT NOT NULL,
    model TEXT NOT NULL,
    dims INTEGER NOT NULL,
    vector BLOB NOT NULL,
    PRIMARY KEY (text_hash, model, dims)
);

-- The embedding model and size search uses (one row). Changed only by a completed `hascd embed` switch.
CREATE TABLE IF NOT EXISTS embedding_settings (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    model TEXT NOT NULL,
    dims INTEGER NOT NULL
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
    code_text,
    content='digest_nodes',
    content_rowid='node_uid'
);

CREATE TRIGGER IF NOT EXISTS trg_digest_nodes_ai AFTER INSERT ON digest_nodes BEGIN
    INSERT INTO digest_nodes_fts(rowid, block_id, summary_intent, inputs_reads_json, mutations_effects_json, cross_refs_json, code_text)
    VALUES (new.node_uid, new.block_id, new.summary_intent, new.inputs_reads_json, new.mutations_effects_json, new.cross_refs_json, new.code_text);
END;

CREATE TRIGGER IF NOT EXISTS trg_digest_nodes_ad AFTER DELETE ON digest_nodes BEGIN
    INSERT INTO digest_nodes_fts(digest_nodes_fts, rowid, block_id, summary_intent, inputs_reads_json, mutations_effects_json, cross_refs_json, code_text)
    VALUES ('delete', old.node_uid, old.block_id, old.summary_intent, old.inputs_reads_json, old.mutations_effects_json, old.cross_refs_json, old.code_text);
END;

CREATE TRIGGER IF NOT EXISTS trg_digest_nodes_au AFTER UPDATE ON digest_nodes BEGIN
    INSERT INTO digest_nodes_fts(digest_nodes_fts, rowid, block_id, summary_intent, inputs_reads_json, mutations_effects_json, cross_refs_json, code_text)
    VALUES ('delete', old.node_uid, old.block_id, old.summary_intent, old.inputs_reads_json, old.mutations_effects_json, old.cross_refs_json, old.code_text);
    INSERT INTO digest_nodes_fts(rowid, block_id, summary_intent, inputs_reads_json, mutations_effects_json, cross_refs_json, code_text)
    VALUES (new.node_uid, new.block_id, new.summary_intent, new.inputs_reads_json, new.mutations_effects_json, new.cross_refs_json, new.code_text);
END;
"""
)


class AmbiguousFileError(LookupError):
    """Raised when a file query matches digested snapshots of more than one distinct file path."""

    def __init__(self, query: str, candidates: list[str]) -> None:
        self.query = query
        self.candidates = candidates
        super().__init__(f"'{query}' matches multiple digested files: {', '.join(candidates)}")


def embedding_text_hash(text: str) -> str:
    """Key of an embedded text (a summary or a code chunk) in node_embeddings."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_path_for_match(path: str) -> str:
    """Normalize a path to forward-slash form without redundant './' or '..' segments."""
    return os.path.normpath(path).replace("\\", "/")


class DigestDatabase:
    """SQLite + FTS5 persistence engine managing file snapshots, digest nodes, and lineage."""

    def __init__(self, db_path: str = ".generated/hascd/code_digests.sqlite") -> None:
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        self._migrate_legacy_snapshots_table()
        rebuild_fts = self._migrate_code_text_column()
        self._migrate_quality_flags_column()
        with self.conn:
            self.conn.executescript(INIT_DDL)
            if rebuild_fts:
                self.conn.execute("INSERT INTO digest_nodes_fts(digest_nodes_fts) VALUES('rebuild')")

    def _migrate_code_text_column(self) -> bool:
        """Add digest_nodes.code_text and drop the old search index so INIT_DDL recreates it with that column.

        FTS5 tables cannot gain columns, so the index and its sync triggers are dropped and rebuilt from
        digest_nodes. Returns True when the caller must rebuild the index after recreating it.
        """
        node_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(digest_nodes)").fetchall()}
        if not node_cols:
            return False
        fts_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(digest_nodes_fts)").fetchall()}
        if "code_text" in node_cols and (not fts_cols or "code_text" in fts_cols):
            return False
        with self.conn:
            if "code_text" not in node_cols:
                self.conn.execute("ALTER TABLE digest_nodes ADD COLUMN code_text TEXT NOT NULL DEFAULT ''")
            for trigger in ("trg_digest_nodes_ai", "trg_digest_nodes_ad", "trg_digest_nodes_au"):
                self.conn.execute(f"DROP TRIGGER IF EXISTS {trigger}")
            self.conn.execute("DROP TABLE IF EXISTS digest_nodes_fts")
        return True

    def _migrate_quality_flags_column(self) -> None:
        """Add digest_nodes.quality_flags to databases created before it existed (existing nodes: no flags)."""
        node_cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(digest_nodes)").fetchall()}
        if node_cols and "quality_flags" not in node_cols:
            with self.conn:
                self.conn.execute("ALTER TABLE digest_nodes ADD COLUMN quality_flags TEXT NOT NULL DEFAULT ''")

    def _migrate_legacy_snapshots_table(self) -> None:
        """Rebuild a pre-fingerprint file_snapshots table in place, preserving all rows and child data.

        SQLite cannot alter a UNIQUE constraint, so the table is recreated following SQLite's documented
        table-rebuild procedure with foreign keys disabled (so ON DELETE CASCADE does not wipe child rows).
        """
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(file_snapshots)").fetchall()}
        if not cols:
            return
        if "generator_fingerprint" in cols:
            if "generator_identity" not in cols:
                # Pre-release v2 layout: only a plain column is missing, no constraint change needed.
                with self.conn:
                    self.conn.execute(
                        "ALTER TABLE file_snapshots ADD COLUMN generator_identity TEXT NOT NULL DEFAULT ''"
                    )
            return

        legacy_cols = (
            "snapshot_id, file_path, file_sha256, git_commit_hash, git_commit_time, "
            "git_is_dirty, language, domain_hint, digested_at"
        )
        self.conn.commit()
        self.conn.execute("PRAGMA foreign_keys = OFF")
        try:
            self.conn.executescript(
                "BEGIN;\n"
                + _snapshots_table_ddl("file_snapshots_v2")
                + f"""
INSERT INTO file_snapshots_v2 ({legacy_cols}, generator_fingerprint)
SELECT {legacy_cols}, '{LEGACY_GENERATOR_FINGERPRINT}' FROM file_snapshots;
DROP TABLE file_snapshots;
ALTER TABLE file_snapshots_v2 RENAME TO file_snapshots;
COMMIT;
"""
            )
        except sqlite3.Error:
            if self.conn.in_transaction:
                self.conn.rollback()
            raise
        finally:
            self.conn.execute("PRAGMA foreign_keys = ON")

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
        *,
        generator_fingerprint: str,
        generator_identity: str = "",
    ) -> tuple[int, bool]:
        """Insert or fetch file snapshot. Returns (snapshot_id, already_complete).

        Snapshots are keyed by file content and by generator_fingerprint (LLM client/model, prompts,
        hint, slicing and token-gate settings), so a digest made one way is never served for another.
        generator_fingerprint is required: an empty or shared value would let different generators reuse
        each other's digests. generator_identity is the human-readable client identity used to rank
        snapshots in queries (see pick_preferred_snapshot).
        """
        if not generator_fingerprint:
            raise ValueError("generator_fingerprint must be a non-empty string")
        now_iso = datetime.datetime.now(datetime.UTC).isoformat()
        with self.conn:
            row = self.conn.execute(
                """
                SELECT snapshot_id FROM file_snapshots
                WHERE file_path = ? AND git_commit_hash = ? AND file_sha256 = ?
                  AND generator_fingerprint = ?
                """,
                (file_path, git_commit_hash, file_sha256, generator_fingerprint),
            ).fetchone()

            if row:
                snap_id = int(row["snapshot_id"])
                has_root = self.conn.execute(
                    "SELECT 1 FROM digest_nodes WHERE snapshot_id = ? AND is_root = 1",
                    (snap_id,),
                ).fetchone()
                return snap_id, bool(has_root)

            cur = self.conn.execute(
                """
                INSERT INTO file_snapshots (
                    file_path, file_sha256, git_commit_hash, git_commit_time,
                    git_is_dirty, language, domain_hint, digested_at, generator_fingerprint,
                    generator_identity
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    generator_fingerprint,
                    generator_identity,
                ),
            )
            if cur.lastrowid is None:  # sqlite3 always sets it after a successful single-row INSERT
                raise RuntimeError(f"Inserting a snapshot for {file_path!r} returned no row id")
            return cur.lastrowid, False

    def get_latest_previous_snapshot(
        self,
        file_path: str,
        exclude_snapshot_id: int,
        *,
        generator_fingerprint: str,
    ) -> int | None:
        """Return the most recent completed snapshot_id for file_path to power incremental sync.

        Only snapshots produced by the same generator are eligible, so cached nodes from e.g.
        --static-only or a different model are never reused.
        """
        row = self.conn.execute(
            """
            SELECT s.snapshot_id FROM file_snapshots s
            JOIN digest_nodes d ON s.snapshot_id = d.snapshot_id
            WHERE s.file_path = ? AND s.snapshot_id != ? AND d.is_root = 1 AND s.generator_fingerprint = ?
            ORDER BY s.snapshot_id DESC LIMIT 1
            """,
            (file_path, exclude_snapshot_id, generator_fingerprint),
        ).fetchone()
        return int(row["snapshot_id"]) if row else None

    def resolve_snapshot_for_file(self, file_path: str) -> dict[str, Any] | None:
        """Resolve the preferred snapshot row for file_path (see pick_preferred_snapshot).

        When file_path exists on disk, snapshots of its current content are preferred, and the returned
        row carries `is_stale` (True if the file changed since the chosen snapshot was digested) and
        `on_disk_sha256` (None when the file is not on disk, in which case is_stale is False).

        Tries exact matches first (as given, normalized, absolute, and cwd-relative). Otherwise matches
        stored paths that end with the query on a whole path-component boundary, so `orders/index.php`
        matches `src/orders/index.php` but `z/index.php` never matches `x/index.php`.

        Raises AmbiguousFileError when the suffix match hits more than one distinct stored path.
        """
        abs_path = os.path.abspath(file_path)
        candidates = [file_path, os.path.normpath(file_path), abs_path, os.path.relpath(abs_path)]
        if os.path.exists(file_path):
            candidates.append(str(Path(file_path).resolve()))
        on_disk_sha = file_sha256_if_exists(file_path)

        seen: set[str] = set()
        for cand in candidates:
            if cand in seen:
                continue
            seen.add(cand)
            row = self._latest_snapshot_for_exact_path(cand, on_disk_sha)
            if row is not None:
                return row

        query = _normalize_path_for_match(file_path)
        if query in ("", ".") or query.startswith("../"):
            return None

        stored_paths = [r["file_path"] for r in self.conn.execute("SELECT DISTINCT file_path FROM file_snapshots")]
        matches = sorted(
            p
            for p in stored_paths
            if (norm := _normalize_path_for_match(p)) == query or norm.endswith("/" + query)
        )
        if not matches:
            return None
        if len(matches) > 1:
            raise AmbiguousFileError(file_path, matches)
        return self._latest_snapshot_for_exact_path(matches[0], on_disk_sha)

    _SNAPSHOT_WITH_COMPLETENESS_SQL = """
        SELECT s.*,
               EXISTS(SELECT 1 FROM digest_nodes d WHERE d.snapshot_id = s.snapshot_id AND d.is_root = 1)
                   AS is_complete
        FROM file_snapshots s
    """

    def _latest_snapshot_for_exact_path(self, file_path: str, on_disk_sha256: str | None) -> dict[str, Any] | None:
        """Return the preferred snapshot stored under exactly file_path, annotated with staleness."""
        rows = self.conn.execute(
            self._SNAPSHOT_WITH_COMPLETENESS_SQL + " WHERE s.file_path = ?",
            (file_path,),
        ).fetchall()
        chosen = pick_preferred_snapshot([dict(r) for r in rows], on_disk_sha256)
        if chosen is not None:
            chosen["on_disk_sha256"] = on_disk_sha256
            chosen["is_stale"] = on_disk_sha256 is not None and chosen["file_sha256"] != on_disk_sha256
        return chosen

    def preferred_snapshot_ids(self) -> list[int]:
        """Return the preferred snapshot_id of every digested file_path (see pick_preferred_snapshot).

        Stored paths are resolved against the current working directory to find the on-disk version; a
        path that does not exist there (or holds content no snapshot matches) simply gets no disk preference.
        """
        by_path: dict[str, list[dict[str, Any]]] = {}
        for r in self.conn.execute(self._SNAPSHOT_WITH_COMPLETENESS_SQL).fetchall():
            by_path.setdefault(r["file_path"], []).append(dict(r))
        ids: list[int] = []
        for path, rows in by_path.items():
            chosen = pick_preferred_snapshot(rows, file_sha256_if_exists(path))
            if chosen is not None:
                ids.append(int(chosen["snapshot_id"]))
        return ids

    def list_latest_snapshots(self) -> list[dict[str, Any]]:
        """List the preferred snapshot per file_path along with node counts and max hierarchy level."""
        rows = self.conn.execute(
            """
            SELECT s.*,
                   COUNT(d.node_uid) AS node_count,
                   COALESCE(MAX(d.level), 0) AS max_level,
                   MAX(CASE WHEN d.is_root = 1 THEN d.summary_intent ELSE NULL END) AS root_summary,
                   MAX(CASE WHEN d.is_root = 1 THEN d.quality_flags ELSE NULL END) AS root_quality_flags
            FROM file_snapshots s
            LEFT JOIN digest_nodes d ON s.snapshot_id = d.snapshot_id
            WHERE s.snapshot_id IN (SELECT value FROM json_each(?))
            GROUP BY s.snapshot_id
            ORDER BY s.file_path ASC
            """,
            (json.dumps(self.preferred_snapshot_ids()),),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_max_level(self, snapshot_id: int) -> int:
        """Return MAX(level) for snapshot_id (defaults to 1 if empty)."""
        row = self.conn.execute(
            "SELECT COALESCE(MAX(level), 1) AS max_lvl FROM digest_nodes WHERE snapshot_id = ?",
            (snapshot_id,),
        ).fetchone()
        return int(row["max_lvl"]) if row else 1

    def save_file_symbols(self, snapshot_id: int, symbols: list[dict[str, Any]]) -> None:
        """Idempotently replace extracted file symbols for snapshot_id."""
        with self.conn:
            self.conn.execute("DELETE FROM file_symbols WHERE snapshot_id = ?", (snapshot_id,))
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

    def get_file_symbols(self, snapshot_id: int, symbol_type: str | None = None) -> list[dict[str, Any]]:
        """Retrieve stored file symbols for snapshot_id, optionally filtered by symbol_type."""
        if symbol_type:
            rows = self.conn.execute(
                """
                SELECT * FROM file_symbols
                WHERE snapshot_id = ? AND symbol_type = ?
                ORDER BY line_start ASC, symbol_id ASC
                """,
                (snapshot_id, symbol_type),
            ).fetchall()
        else:
            rows = self.conn.execute(
                """
                SELECT * FROM file_symbols
                WHERE snapshot_id = ?
                ORDER BY line_start ASC, symbol_id ASC
                """,
                (snapshot_id,),
            ).fetchall()
        return [dict(r) for r in rows]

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
        code_text: str = "",
        quality_flags: list[str] | tuple[str, ...] = (),
    ) -> int:
        """Persist or update a DigestNode (keeping FTS5 strictly synchronized) and its lineage edges.

        `code_text` is the source of a Level 1 slice. It is full-text indexed so searches also find literal
        names in the code (status codes, keys, comments) that the summary does not mention.
        `quality_flags` are the summary defects that survived the corrective retry, shown to users as warnings.
        """
        with self.conn:
            if is_root:
                # Ensure only one root flag exists per snapshot upon re-digestion
                self.conn.execute(
                    "UPDATE digest_nodes SET is_root = 0 WHERE snapshot_id = ? AND block_id != ? AND is_root = 1",
                    (snapshot_id, node.block_id),
                )

            self.conn.execute(
                """
                INSERT INTO digest_nodes (
                    snapshot_id, block_id, level, is_root, line_start, line_end,
                    last_modified_commit, last_modified_time, content_hash,
                    preconditions_json, inputs_reads_json, mutations_effects_json,
                    cross_refs_json, summary_intent, code_text, quality_flags
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(snapshot_id, block_id) DO UPDATE SET
                    level = excluded.level,
                    is_root = excluded.is_root,
                    line_start = excluded.line_start,
                    line_end = excluded.line_end,
                    last_modified_commit = excluded.last_modified_commit,
                    last_modified_time = excluded.last_modified_time,
                    content_hash = excluded.content_hash,
                    preconditions_json = excluded.preconditions_json,
                    inputs_reads_json = excluded.inputs_reads_json,
                    mutations_effects_json = excluded.mutations_effects_json,
                    cross_refs_json = excluded.cross_refs_json,
                    summary_intent = excluded.summary_intent,
                    code_text = excluded.code_text,
                    quality_flags = excluded.quality_flags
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
                    code_text,
                    ",".join(quality_flags),
                ),
            )

            uid_row = self.conn.execute(
                "SELECT node_uid FROM digest_nodes WHERE snapshot_id = ? AND block_id = ?",
                (snapshot_id, node.block_id),
            ).fetchone()
            node_uid = int(uid_row["node_uid"])

            # Refresh lineage edges for Level 2+ nodes
            self.conn.execute(
                "DELETE FROM node_lineage WHERE snapshot_id = ? AND parent_block_id = ?",
                (snapshot_id, node.block_id),
            )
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

    def prune_stale_nodes(self, snapshot_id: int, valid_block_ids: set[str]) -> None:
        """Delete any leftover nodes/lineage from a prior --force run that no longer exist in valid_block_ids."""
        if not valid_block_ids:
            return
        placeholders = ",".join("?" for _ in valid_block_ids)
        params: list[Any] = [snapshot_id, *sorted(valid_block_ids)]
        with self.conn:
            self.conn.execute(
                f"DELETE FROM digest_nodes WHERE snapshot_id = ? AND block_id NOT IN ({placeholders})",
                params,
            )
            self.conn.execute(
                f"DELETE FROM node_lineage WHERE snapshot_id = ? AND parent_block_id NOT IN ({placeholders})",
                params,
            )

    def verify_fts_integrity(self) -> None:
        """Execute SQLite FTS5 built-in 'integrity-check' command (raises DatabaseError if out of sync)."""
        with self.conn:
            self.conn.execute("INSERT INTO digest_nodes_fts(digest_nodes_fts) VALUES('integrity-check')")

    def get_node(self, snapshot_id: int, block_id: str) -> dict[str, Any] | None:
        """Retrieve a single DigestNode row by (snapshot_id, block_id)."""
        row = self.conn.execute(
            "SELECT * FROM digest_nodes WHERE snapshot_id = ? AND block_id = ?",
            (snapshot_id, block_id),
        ).fetchone()
        return dict(row) if row else None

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
        """Search digest nodes within snapshot_id using sanitized FTS5 full-text search."""
        safe_query = sanitize_fts_query(fts_query)
        if not safe_query:
            return []
        rows = self.conn.execute(
            """
            SELECT d.* FROM digest_nodes d
            JOIN digest_nodes_fts f ON d.node_uid = f.rowid
            WHERE d.snapshot_id = ? AND digest_nodes_fts MATCH ?
            ORDER BY bm25(digest_nodes_fts), d.level ASC, d.line_start ASC
            LIMIT ?
            """,
            (snapshot_id, safe_query, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def search_global_fts(
        self,
        fts_query: str,
        snapshot_id: int | None = None,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """Search across a single snapshot_id or across the preferred snapshot of every digested file."""
        safe_query = sanitize_fts_query(fts_query)
        if not safe_query:
            return []

        if snapshot_id is not None:
            rows = self.conn.execute(
                """
                SELECT d.*, s.file_path, s.language
                FROM digest_nodes d
                JOIN file_snapshots s ON d.snapshot_id = s.snapshot_id
                JOIN digest_nodes_fts f ON d.node_uid = f.rowid
                WHERE d.snapshot_id = ? AND digest_nodes_fts MATCH ?
                ORDER BY bm25(digest_nodes_fts), d.level ASC, d.line_start ASC
                LIMIT ?
                """,
                (snapshot_id, safe_query, limit),
            ).fetchall()
            return [dict(r) for r in rows]

        rows = self.conn.execute(
            """
            SELECT d.*, s.file_path, s.language
            FROM digest_nodes d
            JOIN file_snapshots s ON d.snapshot_id = s.snapshot_id
            JOIN digest_nodes_fts f ON d.node_uid = f.rowid
            WHERE s.snapshot_id IN (SELECT value FROM json_each(?))
            AND digest_nodes_fts MATCH ?
            ORDER BY bm25(digest_nodes_fts), s.file_path ASC, d.level ASC, d.line_start ASC
            LIMIT ?
            """,
            (json.dumps(self.preferred_snapshot_ids()), safe_query, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_nodes_by_level(self, snapshot_id: int, level: int) -> list[dict[str, Any]]:
        """Fetch all digest nodes for a specific hierarchy level."""
        rows = self.conn.execute(
            "SELECT * FROM digest_nodes WHERE snapshot_id = ? AND level = ? ORDER BY line_start ASC",
            (snapshot_id, level),
        ).fetchall()
        return [dict(r) for r in rows]

    def count_unreliable_nodes(self, snapshot_id: int) -> int:
        """Number of nodes whose summary defects survived the corrective retry."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS n FROM digest_nodes WHERE snapshot_id = ? AND quality_flags != ''", (snapshot_id,)
        ).fetchone()
        return int(row["n"])

    def get_all_nodes(self, snapshot_id: int) -> list[dict[str, Any]]:
        """Fetch all digest nodes ordered by level descending and line_start ascending."""
        rows = self.conn.execute(
            "SELECT * FROM digest_nodes WHERE snapshot_id = ? ORDER BY level DESC, line_start ASC",
            (snapshot_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_embedding_settings(self) -> tuple[str, int] | None:
        """The (model, dims) search embeds queries with, or None before anything was embedded."""
        row = self.conn.execute("SELECT model, dims FROM embedding_settings WHERE id = 1").fetchone()
        return (str(row["model"]), int(row["dims"])) if row else None

    def set_embedding_settings(self, model: str, dims: int) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO embedding_settings (id, model, dims) VALUES (1, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET model = excluded.model, dims = excluded.dims",
                (model, dims),
            )

    def embedding_sources(self, snapshot_ids: Sequence[int]) -> list[dict[str, Any]]:
        """node_uid, summary_intent and code_text of every node in snapshot_ids (the texts that get embedded)."""
        rows = self.conn.execute(
            """
            SELECT node_uid, summary_intent, code_text FROM digest_nodes
            WHERE snapshot_id IN (SELECT value FROM json_each(?))
            ORDER BY node_uid
            """,
            (json.dumps(list(snapshot_ids)),),
        ).fetchall()
        return [dict(r) for r in rows]

    def stored_embedding_hashes(self, model: str, dims: int) -> set[str]:
        rows = self.conn.execute("SELECT text_hash FROM node_embeddings WHERE model = ? AND dims = ?", (model, dims))
        return {str(r["text_hash"]) for r in rows}

    def load_embeddings(self, model: str, dims: int) -> dict[str, bytes]:
        """text_hash -> packed vector for every stored vector of (model, dims)."""
        rows = self.conn.execute(
            "SELECT text_hash, vector FROM node_embeddings WHERE model = ? AND dims = ?", (model, dims)
        )
        return {str(r["text_hash"]): bytes(r["vector"]) for r in rows}

    def embedding_vector_length(self, model: str, dims: int) -> int | None:
        """Length of the vectors already stored for (model, dims), or None when there are none."""
        row = self.conn.execute(
            "SELECT length(vector) AS n FROM node_embeddings WHERE model = ? AND dims = ? LIMIT 1", (model, dims)
        ).fetchone()
        return int(row["n"]) // 4 if row else None

    def save_embeddings(self, model: str, dims: int, rows: list[tuple[str, bytes]]) -> None:
        with self.conn:
            self.conn.executemany(
                "INSERT OR REPLACE INTO node_embeddings (text_hash, model, dims, vector) VALUES (?, ?, ?, ?)",
                [(text_hash, model, dims, blob) for text_hash, blob in rows],
            )

    def nodes_with_files(self, node_uids: Sequence[int]) -> dict[int, dict[str, Any]]:
        """node_uid -> node row plus file_path and language."""
        rows = self.conn.execute(
            """
            SELECT d.*, s.file_path, s.language
            FROM digest_nodes d JOIN file_snapshots s ON d.snapshot_id = s.snapshot_id
            WHERE d.node_uid IN (SELECT value FROM json_each(?))
            """,
            (json.dumps(list(node_uids)),),
        ).fetchall()
        return {int(r["node_uid"]): dict(r) for r in rows}

    def prune_embeddings(self, keep_model: str, keep_dims: int, keep_hashes: set[str]) -> int:
        """Delete vectors of every other model/size, and vectors whose text_hash is not in keep_hashes."""
        with self.conn:
            self.conn.execute("CREATE TEMP TABLE IF NOT EXISTS keep_hashes (text_hash TEXT PRIMARY KEY)")
            self.conn.execute("DELETE FROM keep_hashes")
            self.conn.executemany("INSERT OR IGNORE INTO keep_hashes VALUES (?)", [(h,) for h in keep_hashes])
            cur = self.conn.execute(
                """
                DELETE FROM node_embeddings
                WHERE NOT (model = ? AND dims = ?)
                OR text_hash NOT IN (SELECT text_hash FROM keep_hashes)
                """,
                (keep_model, keep_dims),
            )
            self.conn.execute("DROP TABLE keep_hashes")
        return cur.rowcount

    def all_snapshot_ids(self) -> list[int]:
        return [int(r["snapshot_id"]) for r in self.conn.execute("SELECT snapshot_id FROM file_snapshots")]
