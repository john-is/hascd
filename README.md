# HASCD — Hierarchical AST-Spine Code Digester

[![Regression Suite](https://github.com/john-is/hascd/actions/workflows/regression.yml/badge.svg)](https://github.com/john-is/hascd/actions/workflows/regression.yml)

**HASCD** digests large, monolithic, legacy multi-language source files into a **content-addressed SQLite + FTS5 hierarchy of summaries**: code-mechanics summaries per slice (L1), workflow summaries per group of slices (L2), and broader summaries above that up to a single root that states the file's responsibility. Every LLM prompt is kept within an estimated **3,000-token budget**, so the pipeline fits 7B–12B local coding models (Ollama, `llama.cpp`, `vLLM`) and AI coding agents working with tight (~16k) context windows.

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
- **Summary Quality Checks:** Every summary from a real model is checked for four defects: describing a neighbouring block, listing or copying its child summaries instead of summarizing them, repeating the prompt's own wording, and naming block IDs (template output rather than a description). A defective summary is regenerated once, with neighbouring context removed and the reason stated. Defects that survive the retry are stored, and `line`, `inspect`, `search`, `overview` and `--export-md` show the summary as **unreliable**. The digest report counts retries and unreliable summaries.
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
