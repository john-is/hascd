# HASCD MCP Server: Implementation Plan

Goal: one local MCP server that gives AI coding agents in Claude Code, Antigravity, OpenCode and IntelliJ IDEA
(AI Assistant / Junie) compact, line-anchored summaries of the code they work on, instead of whole files.

## Approach

- **Transport:** stdio. Each client launches its own `hascd mcp` process (`uvx hascd mcp`). No ports, no auth,
  no service to manage. All four clients support local stdio MCP servers. Verify each client's config format
  against its current docs during rollout.
- **Language:** Python, using the official `mcp` SDK (FastMCP). HASCD is already Python, so there is no rewrite.
- **Storage:** one SQLite database per project, shared by every client process. WAL mode allows many readers;
  a per-project lock allows exactly one digester at a time.
- **Results:** compact JSON with line ranges, never code. The agent reads exact lines with its own file tools.
  Every summary carries its staleness and unreliable-summary flags.
- **Latency:** tool calls never wait for LLM summaries. The static digest (seconds) comes first, and LLM
  summaries from local Ollama fill in in the background.
- **Fallback, only if needed:** a single shared server over HTTP on `127.0.0.1`, if multiple stdio processes
  cause real problems.

## Phases

Each phase ships on its own, with tests, before the next starts. Estimates are working days.

### Phase 1: Query API with JSON output (~1 day)

- New module `src/hascd/api.py` with pure functions returning plain dicts:
  `overview(db, path=None)`, `search(db, query, file=None, limit=10)`, `inspect(db, file, block_id)`,
  `line(db, file, line)`, `symbols(...)`, `status(db)`. No printing.
- The existing CLI commands become thin printers over these functions, and each gets `--json`.
- Every result includes file, block ID, level, line range, summary, `quality_flags`, commit and snapshot ID.
  Code text only on request.
- Tests: `--json` output matches the current text output, so behaviour stays the same.

### Phase 2: Stale results and output limits (~0.5–1 day)

- **Staleness:** compare each file's on-disk SHA-256 with its snapshot; mark results `stale: true` with a
  re-digest hint.
- **Line remapping (optional here, may move to Phase 6):** re-slice an edited file statically (under a
  second) and map old blocks to new line ranges by content hash, so `line` stays correct after edits.
- **Limits:** hard caps on result count and characters per response, with a `truncated` flag and a cursor
  for the next page.

### Phase 3: Concurrency and background digests (~1–1.5 days)

- WAL mode and `busy_timeout` on every connection.
- Per-project lock file `<db>.lock` (PID and start time), recovered when the holding process is dead.
- A worker thread runs the pipeline. A new `progress` callback in the pipeline reports blocks done/total and
  the current file to a `digest_jobs` table, which also holds cancellation requests.
- Static digest first, then LLM summaries. Readers always see the latest complete snapshot.
- Tests: concurrent readers during a digest, lock takeover after a crash, cancellation.

### Phase 4: MCP server (~1 day)

- Command: `hascd mcp [--db PATH] [--root PATH]`, shipped as the optional extra `hascd[mcp]`.
- Tools (short descriptions; they cost tokens on every turn):

  | Tool | Returns |
  |---|---|
  | `hascd_overview(path?)` | One-line summary per file, or a file's top-level parts |
  | `hascd_search(query, file?, limit≤10)` | Matching blocks with line ranges |
  | `hascd_inspect(file, block_id)` | Summary, reads/writes, calls, children, reliability |
  | `hascd_line(file, line)` | Summary chain from the block up to the file |
  | `hascd_digest(path, static_only=True)` | Starts a background digest, returns a job ID |
  | `hascd_status(job_id?)` | Progress of digests |
  | `hascd_cancel(job_id)` | Cancels a digest |

- Logs to stderr only; stdout carries the protocol.
- Paths resolved against the project root; paths outside it are refused.
- LLM settings from `HASCD_LLM_URL` and `HASCD_LLM_MODEL`, defaulting to local Ollama.
- Tests: protocol-level tests with the SDK's in-memory client; manual check with MCP Inspector.

### Phase 5: Client rollout (~1 day)

- Until the package is on PyPI: `uvx --from /path/to/hascd hascd mcp`; afterwards `uvx hascd mcp`.
- **Claude Code:** `claude mcp add hascd -- uvx hascd mcp`, plus a short skill describing the workflow:
  overview → search → inspect → read the exact lines.
- **OpenCode:** local `mcp` entry in `opencode.json`; workflow text in `AGENTS.md`.
- **Antigravity:** entry in its MCP config; same workflow text in its rules.
- **IntelliJ IDEA:** same command under MCP servers in AI Assistant / Junie settings.
- README section with copy-paste configuration for all four.

### Phase 6: Field validation (~1 day, then ongoing)

- Use it on this repository and on one legacy PHP codebase, in at least two clients at the same time.
- Measure tokens per task with and without HASCD, how often the agent's file reads hit the right lines,
  and how often results are stale or flagged unreliable.
- Adjust tool descriptions, limits, and whether Phase 2 line remapping is needed.

## Decisions needed before starting

1. **Database location:** `<repo>/.generated/hascd/` (needs a `.gitignore` entry) or one database in the
   home directory.
2. **Automatic LLM digests:** may `hascd_digest` start LLM summaries by itself, or only static digests unless
   asked?
3. **PyPI:** publish, and when. Until then every client config points at the local checkout.

## Prerequisite

Finish and commit the in-progress SonarQube fixes and refactors first; they touch the same modules.
