# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Golden guards for PROMPT_FORMAT_VERSION and DIGEST_ALGORITHM_VERSION.

Both versions are folded into the generator fingerprint that keys the digest cache. If prompt layout or
digest-algorithm output changes while the version stays the same, old cached digests would silently be
reused as if they were produced by the new code. These tests hash a deterministic sample of that output
and fail until the matching version is bumped.

When a test here fails after an intentional change:
  1. Bump the version named in the failure message.
  2. Add a NEW entry for the new version to the matching EXPECTED_* dict, using the hash from the message.
     (Do not edit the hash of an existing version: that would let stale caches be reused.)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from hascd import digester_loop, incremental_sync
from hascd.ast_slicer import (
    SlicePacket,
    create_slice_packets,
    estimate_tokens,
    slice_cst,
)
from hascd.digester_loop import (
    PROMPT_FORMAT_VERSION,
    MockLLMClient,
    build_higher_level_prompt,
    build_l1_prompt,
)
from hascd.incremental_sync import (
    DIGEST_ALGORITHM_VERSION,
    compute_batch_hash,
    compute_generator_fingerprint,
    plan_level_batches,
)
from hascd.language_profiles import get_parser_and_profile
from hascd.storage_db import DigestNode
from hascd.symbol_indexer import extract_file_symbols

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"

EXPECTED_PROMPT_SHA: dict[str, str] = {
    "1": "e6144d81ff9f90df182d181493ad57de552d6a953217e3269a62be686c15974e",
    # 2: context sections labelled as context, next-block preview capped, concrete values requested.
    "2": "5ac9403732ea45ddc476d3997c5c5e548e0f393220ebf7b498b277cd74e37866",
    # 3: L2+ prompt asks for synthesis (with example); defective summaries get one corrective retry.
    "3": "d9b66b32ea5de36e98371260b013fccf6d4adc3c1deece6d07530b2423f7e81e",
    # 4: every prompt asks for concrete, brief list items and no generic or repeated entries.
    "4": "09c17c66f148d98478ac566d60f55dcbe63446bd021a25c01e97c0087e6263ff",
    # 5: shorter prompts; each user prompt ends with a one-line task; specificity checks and filler cleanup.
    "5": "63becc826efec6b5f8911090975b884e3797d55d5e8ee55d31f53873d9890566",
    # 6: the L1 prompt lists the block's deciding values before the task line.
    "6": "6e13a8e0e5de7cdc1ab24061523e1c5f1b759676f51141122a7ee32b8c840476",
}

EXPECTED_ALGORITHM_SHA: dict[str, str] = {
    "1": "36e38884e27db727fe32e3c40867ba3388d83ecc2309d68e34ae9ecdee3d6867",
    # 2: scope-aligned L2 grouping + content-defined batches (sample now also covers the batch layout).
    "2": "4f594b1de29acbdd1d8655dd7e5860d186c15c2eab6b2f05b46a8a077e70a127",
    # 3: root content hash keyed separately from a non-root parent of the same children (sample adds batch_hash).
    "3": "e3969bbc3e5d4d1b69c753156bb21a2fa6da3ab96f4a0bce201bcc72f8228287",
}


def _sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _prompt_sample() -> list[str]:
    """User prompts for a fixed packet/children at generous and tight budgets (exercises every trim step)."""
    packet = SlicePacket(
        block_id="L1_B007",
        language="php",
        line_start=120,
        line_end=160,
        raw_code="\n".join(f"    $total += $line[{i}]['qty'] * $line[{i}]['price']; // row {i}" for i in range(60)),
        spine_header="// === AST SPINE (ACTIVE SCOPE PATH) ===\n"
        + "\n".join(f"{'  ' * i}if ($cond_{i}) {{ [L{100 + i}]" for i in range(9)),
        forthcoming_peek="\n".join(f"echo $row_{i};" for i in range(12)),
        referenced_symbols=[f"func function helper_{i}($x) [L{i}-L{i + 3}]" for i in range(15)] + ["$_POST['sku'] [State]"],
        content_hash="0" * 64,
        last_modified_commit="UNTRACKED",
        last_modified_time="",
    )
    previous = [
        DigestNode(block_id=f"L1_B00{i}", level=1, source_anchors=[f"L{i}-L{i + 9}"], summary_intent=f"Computes subtotal part {i}.")
        for i in range(1, 6)
    ]
    children = [
        DigestNode(
            block_id=f"L1_B0{i:02d}",
            level=1,
            source_anchors=[f"L{i * 10}-L{i * 10 + 9}"],
            preconditions=[f"if ($mode == {i})", "function adjudicate($order)", "else"],
            inputs_and_state_reads=[f"$_POST['field_{i}']", "$GLOBALS['tax']", "orders table"],
            mutations_and_side_effects=[f"UPDATE ledger SET v{i}", "echo receipt", "return $total"],
            cross_references=[f"helper_{i}", "/api/v1/commit_invoice_ledger.php"],
            summary_intent=f"Validates order stage {i} and accumulates the government-defense surcharge. " * 3,
        )
        for i in range(1, 7)
    ]

    prompts: list[str] = []
    for budget in (3000, 700, 420, 250):
        prompts.append(build_l1_prompt(packet, domain_hint="B2B order adjudication " * 20, previous_nodes=previous, max_tokens=budget)[1])
    for budget in (3000, 600, 300, 120):
        prompts.append(
            build_higher_level_prompt(
                "L2_B003",
                2,
                children,
                domain_hint="B2B order adjudication",
                previous_summary="Prior batch reconciles invoices. " * 10,
                forthcoming_summary="Next batch emails receipts. " * 10,
                max_tokens=budget,
            )[1]
        )
    return prompts


_PY_SAMPLE = '''import os

@cached
def load(path):
    if os.environ.get("FAST"):
        return None
    elif path:
        try:
            return open(path).read()
        except OSError:
            return ""
    else:
        return "x"


class Billing:
    def charge(self, amt):
        for i in range(amt):
            if i % 2:
                print(i)
        return amt
'''

_TS_SAMPLE = '''export const fetchOrders = async (id: number): Promise<string> => {
  if (process.env.API_KEY) {
    const r = await fetch(`/api/orders/${id}`);
    return r.text();
  } else {
    return "";
  }
};
class Cart { add(item: string) { switch (item) { case "a": return 1; default: return 2; } } }
'''


def _hierarchy_layout(packets: list[SlicePacket]) -> list[list[list[str]]]:
    """Batch layout (child block ids per batch, per level) the pipeline would build above these slices."""
    items: list[dict[str, Any]] = [
        {"block_id": p.block_id, "content_hash": p.content_hash, "boundary_key": p.content_hash, "scope_path": p.scope_path}
        for p in packets
    ]
    layout: list[list[list[str]]] = []
    level = 2
    while len(items) > 1:
        batches = plan_level_batches(items, level)
        layout.append([[c["block_id"] for c in b] for b in batches])
        items = [
            {
                "block_id": f"L{level}_B{i:03d}",
                "content_hash": hashlib.sha256("".join(c["content_hash"] for c in b).encode("utf-8")).hexdigest(),
                "boundary_key": b[-1]["boundary_key"],
            }
            for i, b in enumerate(batches, start=1)
        ]
        level += 1
    return layout


def _algorithm_sample() -> dict[str, Any]:
    """Slices, spines, hashes, symbols and hierarchy layout for fixed inputs across languages and budgets."""
    sources = [
        ("fixture.php", FIXTURE.read_bytes()),
        ("sample.py", _PY_SAMPLE.encode("utf-8")),
        ("sample.ts", _TS_SAMPLE.encode("utf-8")),
    ]
    out: dict[str, Any] = {}
    for name, src in sources:
        parser, profile = get_parser_and_profile(name)
        tree = parser.parse(src)
        symbols = extract_file_symbols(src, tree.root_node, profile)
        out[f"{name}:symbols"] = [
            [s["symbol_name"], s.get("ident"), s["symbol_type"], s.get("line_start"), s.get("line_end")] for s in symbols
        ]
        for budget in (40, 120, 350, 900):
            slices = slice_cst(tree.root_node, src, profile, max_tokens=budget)
            packets = create_slice_packets(slices, src, profile, symbols)
            out[f"{name}:{budget}"] = [
                [p.block_id, p.line_start, p.line_end, p.content_hash, p.spine_header, p.forthcoming_peek, p.referenced_symbols]
                for p in packets
            ]
            out[f"{name}:{budget}:layout"] = _hierarchy_layout(packets)
    out["estimate_tokens"] = [estimate_tokens(t) for t in ("", "a", "abcd" * 7, "ünïcødé ✓" * 5)]
    batch = [{"content_hash": "a" * 64, "summary_intent": "Reads input."}, {"content_hash": "b" * 64, "summary_intent": "Writes output."}]
    out["batch_hash"] = [compute_batch_hash(batch, is_root=False), compute_batch_hash(batch, is_root=True)]
    return out


def test_prompt_format_version_matches_prompt_output() -> None:
    actual = _sha(_prompt_sample())
    expected = EXPECTED_PROMPT_SHA.get(PROMPT_FORMAT_VERSION)
    assert expected == actual, (
        f"User-prompt output changed but PROMPT_FORMAT_VERSION is still {PROMPT_FORMAT_VERSION!r}. "
        f"Bump PROMPT_FORMAT_VERSION in src/hascd/digester_loop.py and add "
        f'"<new version>": "{actual}" to EXPECTED_PROMPT_SHA (see module docstring).'
    )


def test_digest_algorithm_version_matches_algorithm_output() -> None:
    actual = _sha(_algorithm_sample())
    expected = EXPECTED_ALGORITHM_SHA.get(DIGEST_ALGORITHM_VERSION)
    assert expected == actual, (
        f"Slicing/spine/hash/symbol output changed but DIGEST_ALGORITHM_VERSION is still {DIGEST_ALGORITHM_VERSION!r}. "
        f"Bump DIGEST_ALGORITHM_VERSION in src/hascd/incremental_sync.py and add "
        f'"<new version>": "{actual}" to EXPECTED_ALGORITHM_SHA (see module docstring).'
    )


def test_golden_hashes_are_distinct_per_version() -> None:
    assert len(set(EXPECTED_PROMPT_SHA.values())) == len(EXPECTED_PROMPT_SHA)
    assert len(set(EXPECTED_ALGORITHM_SHA.values())) == len(EXPECTED_ALGORITHM_SHA)


@pytest.mark.parametrize(
    ("module", "attr"),
    [(digester_loop, "PROMPT_FORMAT_VERSION"), (incremental_sync, "DIGEST_ALGORITHM_VERSION")],
)
def test_bumping_a_version_changes_the_generator_fingerprint(monkeypatch: pytest.MonkeyPatch, module: Any, attr: str) -> None:
    def fp() -> str:
        return compute_generator_fingerprint(MockLLMClient(), "php", "", 900, 3000)

    before = fp()
    monkeypatch.setattr(module, attr, getattr(module, attr) + "-bumped")
    # incremental_sync imports PROMPT_FORMAT_VERSION by name; patch that binding too.
    if attr == "PROMPT_FORMAT_VERSION":
        monkeypatch.setattr(incremental_sync, attr, getattr(module, attr))
    assert fp() != before
