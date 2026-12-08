# HASCD — Hierarchical AST-Spine Code Digester

[![Regression Suite](https://github.com/john-is/hascd/actions/workflows/regression.yml/badge.svg)](https://github.com/john-is/hascd/actions/workflows/regression.yml)

**HASCD** digests massive, monolithic, and legacy multi-language source files into a **content-addressable, line-drift-immune SQLite + FTS5 business-logic hierarchy** under strict **3,000-token LLM input gates**—purpose-built for 7B–12B local coding models (Ollama, `llama.cpp`, `vLLM`) and AI coding agents operating under tight 16k context budgets.

---

## Key Capabilities

- **Multi-Language Tree-sitter CST Engine:** First-class support for **PHP** (including inline HTML + `<script>` JavaScript + embedded `<?php ... ?>` templates), **JavaScript / JSX**, **TypeScript / TSX**, **Python**, **C**, and **C++**.
- **AST Spine Scope Headers:** Renders active enclosing function/class signatures and exact boolean branch guards (suppressing unsatisfied `if` / `elseif` / `elif` / `#ifdef` branches) alongside scoped folded sibling markers and forthcoming edge peeks.
- **Line-Drift-Immune Merkle Delta Cache:** Shifts of +10/+100 lines from header edits or comments produce **0 LLM calls** (`100%` cache hit) while updating SQLite line numbers; mutating a single branch re-digests **only** that leaf block and its direct `L2..Root` ancestors.
- **Per-Slice Git Blame Provenance:** Single-pass `git blame --line-porcelain` stamps every `L1` slice with the exact historical commit SHA and timestamp that last modified its line span.
- **12B & Thinking-Model Ready (`<= 3,000` Token Gate):** Strict token ceiling enforced at every hierarchy level (`L1` and `L2+`), automatic `<think>...</think>` and markdown fence stripping (compatible with `Mellum2.1-12B-A2.5B-Thinking`, `Qwen2.5-Coder`, `Qwen3`, `DeepSeek-R1`), and alternating-role schema retry loops.
- **Zero-LLM Offline Fallback (`--static-only` & `symbols`):** Builds CST-sliced, symbol-indexed, FTS5-searchable digests in milliseconds even when no LLM server is running.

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

# Zero-LLM instant static CST + symbol digestion (works completely offline)
hascd digest src/legacy_orders.php --static-only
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

# Sanitized FTS5 search across intents, state reads ($_POST, process.env, os.environ), mutations, and endpoints
hascd search "/api/v1/commit_invoice_ledger.php"
hascd search "GOV-DEF" --file src/legacy_orders.php

# List extracted functions, classes, state reads, and cross-language JS/AJAX bridges (zero-LLM)
hascd symbols src/legacy_orders.php
hascd symbols src/legacy_orders.php --type js_bridge
```

---

## Development & Strict Regression Suite

```bash
uv sync --dev
uv run pytest -v
```

---

## License

Licensed under the Apache License, Version 2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
