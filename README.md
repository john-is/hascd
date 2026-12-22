# HASCD — Hierarchical AST-Spine Code Digester

[![Regression Suite](https://github.com/john-is/hascd/actions/workflows/regression.yml/badge.svg)](https://github.com/john-is/hascd/actions/workflows/regression.yml)

**HASCD** digests large, monolithic, legacy multi-language source files into a **content-addressed SQLite + FTS5 hierarchy of summaries**: code-mechanics summaries per slice (L1), workflow summaries per group of slices (L2), and broader summaries above that up to a single root that states the file's responsibility. Instructions are short (about 250 tokens per prompt, with the task restated after the code), and every LLM prompt is kept within an estimated **3,000-token budget**, so the pipeline fits 7B–12B local coding models (Ollama, `llama.cpp`, `vLLM`) and AI coding agents working with tight (~16k) context windows.

---

## Key Capabilities

- **Multi-Language Tree-sitter CST Engine:** Supports **PHP** (including inline HTML, `<script>` JavaScript and embedded `<?php ... ?>` templates), **JavaScript / JSX**, **TypeScript / TSX**, **Python**, **C**, and **C++**. Handles deeply nested code (e.g. thousands of chained concatenations or nested blocks) without recursion limits.
- **AST Spine Scope Headers:** Each slice is shown to the model with its enclosing function/class signatures and the branch conditions actually taken to reach it (untaken `if` / `elseif` / `elif` / `#ifdef` branches are suppressed), plus folded-sibling markers and a peek at the next slice.
- **Incremental, Content-Addressed Cache:**
  - L1 slices are keyed by a hash of their code and scope header, not their line numbers. Shifting code with header edits or comments re-digests nothing (0 LLM calls) and only updates stored line numbers.
  - L2 nodes group whole functions, classes or branches where they fit. Higher levels are built with content-defined batches, so an insert, delete or edit re-shapes only nearby batches rather than everything after it.
  - On randomized edits to 25–80-function files, an edit re-digested on average about one node per level above the changed slice (≈3–5 of ~15–20 higher-level nodes). Fixed-size batches re-digested most of the tree for inserts and deletes.
  - The cache is keyed by the generator too: LLM client and model, prompts, domain hint, and slicing and token settings. A `--static-only` or different-model digest is never reused for, or confused with, another generator's digest.
- **Per-Slice Git Blame Provenance:** A single `git blame --line-porcelain` pass stamps every L1 slice with the most recent commit (SHA and timestamp) that touched its lines; higher levels inherit the newest commit among their children.
- **Prompt Budget & Reasoning-Model Output Handling:** Prompts at every level are trimmed (symbols, previous summaries, peek, spine, and finally oversized literals) to fit the budget. Tokens are *estimated* at ~4 characters per token, so dense code or non-ASCII text can exceed the nominal budget; leave headroom in the model's context. Responses are cleaned of `<think>...</think>` blocks and markdown fences, then validated against a JSON schema, with retries on invalid output.
- **Summary Quality Checks:** Every digest from a real model is checked, without an LLM call, for six defects: describing a neighbouring block, listing or copying its child summaries instead of summarizing them, repeating the prompt's own wording, naming block IDs (template output rather than a description), an L1 summary that names none of the block's deciding values (non-trivial numbers and compared strings, so `* 0.8` counts as named by "0.8", "80%" or "20%"), and lists made mostly of vague labels (`"user actions"`) instead of exact names. Filler list items (`"none"`, `"N/A"`) and duplicates are dropped. A defective digest is regenerated once, with neighbouring context removed and the reason stated. A summary that names no deciding value is only flagged, not regenerated: small models rarely fix it on a retry, so each L1 prompt lists the block's values up front instead (`Values in this block: 'SPRING20', 0.8 (= 80%; as a price factor, 20% off), 50`), which costs a few tokens to read. Defects that survive the retry are stored, and `line`, `inspect`, `search`, `overview` and `--export-md` show the summary as **unreliable**. The digest report counts retries and unreliable summaries.
- **Zero-LLM Offline Mode (`--static-only` & `symbols`):** Builds CST-sliced, symbol-indexed, FTS5-searchable digests without any LLM server. Typically under a second for normal files, a few seconds for very large ones (≈3 s for a 28k-line file).

---

## Installation

Install globally on `PATH` with [`uv`](https://docs.astral.sh/uv/):

```bash
uv tool install "git+https://github.com/john-is/hascd.git@v0.2.0"
```

Or run ephemerally without installing:

```bash
uvx --from "git+https://github.com/john-is/hascd.git@v0.2.0" hascd --help
```

---

## CLI Usage

By default, HASCD stores its SQLite WAL + FTS5 database at `.generated/hascd/code_digests.sqlite` (overridable via `--db` or `HASCD_DB`).

### 1. Digest Files or Directories

```bash
# Digest a single monolithic file using local Ollama (http://127.0.0.1:11434/v1/chat/completions)
hascd digest src/legacy_orders.php --ollama --llm-model qwen2.5-coder:7b \
  --hint "B2B and government order adjudication controller"

# Recursively digest all supported files >= 400 lines in a repository
hascd digest src/ --min-lines 400 --ollama

# Zero-LLM static CST + symbol digestion (works completely offline)
hascd digest src/legacy_orders.php --static-only
```

**Failures and resuming.** Every finished block is saved immediately.
- If a file fails (LLM server down, invalid responses after retries, unparseable input), the error is reported and the directory digest continues with the next file. The command exits with status 1 and lists the failed files.
- Rerunning the same command resumes: blocks that already finished are reused, not sent to the LLM again.
- Files with no code (only comments or blank lines) found while digesting a directory are skipped and listed, not counted as failures.
- A rerun is only suggested for failures that can succeed later (e.g. the LLM server was down). Input problems, such as an unknown language, are just reported.
- Use `--fail-fast` to stop at the first failing file. Ctrl-C exits with status 130 and can also be resumed.
- Each LLM reply may take up to 300 s before it is retried; change this with `--llm-timeout` or `HASCD_LLM_TIMEOUT`. Long summaries from a 7B model on a laptop can take more than a minute.
- `--force` re-digests everything from scratch.

**Review pass (on by default).** The quality checks catch digests that copy, echo or stay vague, not digests that are wrong (for example, `$price * 0.8` described as an "80% discount"). So after each digest the LLM writes, at every level, a separate request asks the model, as a senior code analyst, to critically review the generated summary (between `### REVIEW START` and `### REVIEW END`) against its source (between `### CODE BLOCK START` and `### CODE BLOCK END`, or the child summaries above L1). It checks for wrong values, arithmetic, conditions and names, missing reads, writes, calls and values, and vague or filler items. The model replies with the problems found and **only the fields it improves**, so a correct digest costs a reply of a few tokens. Improvements are applied unless the revised summary fails the quality checks more often than the draft. (Asked as a follow-up in the draft's own conversation, `qwen2.5-coder:7b` approved all 12 drafts of a benchmark; reviewing "a generated summary" as a separate request, it corrects them.) The digest report counts reviews and corrections, and shows LLM calls, tokens in and out, and seconds for drafts and reviews separately.

The review doubles the number of LLM calls but adds little time: a local model reads prompts far faster than it writes (on an M1 with `qwen2.5-coder:7b`, about 500 tokens/s read against 10 tokens/s written), and review replies are short. Skip it with `--skip-llm-review`. Reviewed and unreviewed digests are cached separately, so switching between them never mixes the two. Static and mock digests have nothing to review. If the model cannot put its review in valid JSON, the unreviewed draft is kept and is not counted as reviewed.

```bash
hascd digest src/legacy_orders.php --ollama                     # draft + review
hascd digest src/legacy_orders.php --ollama --skip-llm-review   # draft only, about half the time
```

### 2. Navigate Top-Down (Token-Lean Agent Queries)

```bash
# List all digested files or view a file's Root summary + top-level workflow breakdown
hascd overview
hascd overview src/legacy_orders.php

# Drill down into a specific block ID and its direct children
hascd inspect src/legacy_orders.php L2_B002

# Trace bottom-up L1 mechanics -> L2 workflow -> Root business intent + Git commit for line 95
hascd line src/legacy_orders.php 95

# Full-text search over summaries, state reads ($_POST, process.env, os.environ), mutations, endpoints,
# and the code of each Level 1 block (so names like HOLD_FOR_UNDERWRITER are found even if no summary mentions them)
hascd search "/api/v1/commit_invoice_ledger.php"
hascd search "GOV-DEF" --file src/legacy_orders.php

# List extracted functions, classes, state reads, and cross-language JS/AJAX bridges (zero-LLM)
hascd symbols src/legacy_orders.php
hascd symbols src/legacy_orders.php --type js_bridge
```

`hascd line` lists one node per level from L1 up to the root, and the root spans the whole file. For blank, comment or header lines outside every code block, the chain starts above L1. When one block ends and the next starts on the same line, both blocks are listed. The output adds a note in either case, and a `[!] Unreliable summary: ...` line under any summary that failed the quality checks.

**File arguments** may be the path as digested, an absolute path, or any unique trailing part of it (`orders/index.php` matches `src/orders/index.php`). If a name matches several digested files, the command exits with status 1 and lists the candidates; pass a longer path.

**Which digest is shown** when a file has been digested several times:
1. A digest of the file's **current content on disk** (so reverting a file or switching git branches shows matching line numbers).
2. Otherwise, the newest **complete** digest (an interrupted run never hides a finished one).
3. Among those, **LLM** digests before `--static-only` ones.

If the file on disk has changed since the digest being shown, `overview`, `inspect`, `line` and `search --file` print a warning to stderr; run `hascd digest` again to refresh.

### 3. JSON Output

Every command accepts `--json`, which prints one JSON object on stdout instead of text. Errors are JSON objects too, and the exit status stays the same.

```bash
hascd line src/legacy_orders.php 95 --json
# {"schema_version": 1, "command": "line", "file": {"file_path": "...", "stale": false, ...},
#  "line": 95, "chain": [{"block_id": "L1_B007", "level": 1, "line_start": 88, "line_end": 102,
#  "summary": "...", "unreliable": false, "quality_flags": [], ...}, ...], "notes": [], "warnings": []}

hascd inspect src/legacy_orders.php L9_B999 --json   # exit status 1
# {"schema_version": 1, "command": "inspect", "error": {"code": "block_not_found", "message": "...", ...}}
```

- Every block has `block_id`, `level`, `is_root`, `line_start`, `line_end`, `summary`, `last_modified_commit`, `last_modified_time`, `unreliable`, `quality_flags` and `quality_warning`. `inspect` adds `preconditions`, `inputs_and_state_reads`, `mutations_and_side_effects` and `cross_references`.
- Results never contain code, only line ranges, so the caller reads the exact lines itself.
- `file.stale` is `true` when the file has changed since it was digested. Warnings that text mode prints to stderr are listed in `warnings`.
- `search` reports the `mode` it actually used: `hybrid` falls back to `fts` when vector search is unavailable. Each hit has `text_match`, `vector_match` and `similarity`.
- `digest --json` lists each file with its status (`digested`, `skipped` or `failed`) and its digest counts. It also gives totals and `exit_code`. Progress and errors still go to stderr.
- Error codes: `no_database`, `not_digested`, `ambiguous_file` (with `candidates`), `block_not_found`, `line_not_covered`, `vector_unavailable`, `embedding_failed`, `file_not_found`, `unsupported_language`, `no_code`, `bad_argument`.
- `schema_version` is raised only when a field is removed or changes meaning.

The same results are available in Python from `hascd.api` (`overview`, `inspect`, `line`, `search`, `symbols`, `embed`).

Block IDs (`L2_B002`, …) identify blocks within one digest of a file; they can change when the file is re-digested after edits.

---

## Limitations

- **Summary quality has been checked on one model and one codebase only:** `qwen2.5-coder:7b` digesting this repository (about 4,200 lines of Python, ~30 s per LLM call on a laptop). Level 1 summaries were accurate; at higher levels about 1 in 5 multi-child summaries still lists its parts after the retry and is flagged unreliable. The quality checks compare wording, not meaning: a regenerated summary that passes them can still be less accurate than the one it replaced. The automated test suite uses deterministic mock and static clients.
- Token counts are heuristic estimates (see above), not tokenizer counts.
- Old digests are never deleted; the database grows with each digested file version.

---

## Development & Regression Suite

```bash
uv sync --dev
uv run pytest -v
```

The digest cache fingerprint includes `PROMPT_FORMAT_VERSION` (`src/hascd/digester_loop.py`) and `DIGEST_ALGORITHM_VERSION` (`src/hascd/incremental_sync.py`). `tests/test_regression_digest_versions_golden.py` fails when prompt layout or slicing, hashing, symbol or hierarchy output changes without bumping the matching version. Bump it and add the new hash it reports, so stale cached digests are never reused.

---

## License

Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
