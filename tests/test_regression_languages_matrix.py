# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Strict Regression Suite: Parameterized 7-Profile Language Determinism Matrix."""

from __future__ import annotations

from pathlib import Path

import pytest

from hascd.ast_slicer import create_slice_packets, slice_cst
from hascd.digester_loop import MockLLMClient
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.language_profiles import get_parser_and_profile
from hascd.storage_db import DigestDatabase
from hascd.symbol_indexer import extract_file_symbols

LANGUAGE_FIXTURES: list[tuple[str, str, str, str]] = [
    (
        "sample.php",
        "php",
        "$_POST['qty']",
        """<?php
class InventoryController {
    public function adjustStock($sku) {
        $qty = isset($_POST['qty']) ? intval($_POST['qty']) : 0;
        if ($qty > 100) {
            $tier = 'BULK';
            $cost = $qty * 4.25;
            return $tier . ':' . $cost;
        } else {
            $tier = 'UNIT';
            $cost = $qty * 5.00;
            return $tier . ':' . $cost;
        }
    }
}
""",
    ),
    (
        "sample.js",
        "javascript",
        "window.APP_CONFIG",
        """class CartService {
    syncCart(items) {
        const cfg = window.APP_CONFIG;
        if (items.length > 10) {
            fetch('/api/cart/bulk', { method: 'POST', body: JSON.stringify({ cfg, items }) });
            return 'bulk';
        } else {
            fetch('/api/cart/single', { method: 'POST', body: JSON.stringify({ cfg, items }) });
            return 'single';
        }
    }
}
""",
    ),
    (
        "sample.ts",
        "typescript",
        "process.env.STRIPE_WEBHOOK_SECRET",
        """export interface BillingEvent {
    id: string;
    amountCents: number;
}

export class WebhookProcessor {
    public handleEvent(evt: BillingEvent): string {
        const secret = process.env.STRIPE_WEBHOOK_SECRET;
        if (evt.amountCents >= 100000 && secret) {
            const route = "high_value_settlement";
            return `${route}:${evt.id}`;
        } else {
            const route = "standard_settlement";
            return `${route}:${evt.id}`;
        }
    }
}
""",
    ),
    (
        "sample.tsx",
        "tsx",
        "localStorage.getItem('auth_token')",
        """export interface CheckoutProps {
    total: number;
}

export function CheckoutBanner(props: CheckoutProps) {
    const token = localStorage.getItem('auth_token');
    if (props.total > 500 && token) {
        return <div className="vip-checkout">VIP Total: {props.total}</div>;
    } else {
        return <div className="std-checkout">Standard Total: {props.total}</div>;
    }
}
""",
    ),
    (
        "sample.py",
        "python",
        "os.environ.get('DATABASE_URL')",
        """import os

class ReconciliationWorker:
    def execute_batch(self, records: list[dict]) -> int:
        db_url = os.environ.get('DATABASE_URL')
        processed = 0
        for rec in records:
            if rec.get("amount", 0) > 1000 and db_url:
                processed += 2
            else:
                processed += 1
        return processed
""",
    ),
    (
        "sample.c",
        "c",
        "#define MAX_PACKET_BYTES",
        """#define MAX_PACKET_BYTES 4096

struct FrameHeader {
    int magic;
    int length;
};

int validate_frame(struct FrameHeader *hdr) {
    if (hdr->length > MAX_PACKET_BYTES) {
        int err_code = -22;
        return err_code;
    } else {
        int ok_code = hdr->length;
        return ok_code;
    }
}
""",
    ),
    (
        "sample.cpp",
        "cpp",
        "std::getenv(\"CLUSTER_REGION\")",
        """#include <cstdlib>

namespace routing {
class ShardRouter {
public:
    int resolve_shard(int tenant_id) {
        const char *region = std::getenv("CLUSTER_REGION");
        if (tenant_id > 1000 && region != nullptr) {
            return (tenant_id % 16) + 100;
        } else {
            return tenant_id % 4;
        }
    }
};
}
""",
    ),
]


@pytest.mark.parametrize(("filename", "expected_lang", "expected_state_token", "code"), LANGUAGE_FIXTURES)
def test_language_profile_determinism_and_full_pipeline(
    tmp_path: Path,
    filename: str,
    expected_lang: str,
    expected_state_token: str,
    code: str,
) -> None:
    """Verify deterministic slicing, delimiter coalescing, state extraction, and L1->Root convergence."""
    src_file = tmp_path / filename
    src_file.write_text(code, encoding="utf-8")
    source_bytes = src_file.read_bytes()

    parser, profile = get_parser_and_profile(str(src_file))
    assert profile.name == expected_lang

    # Run 1 vs Run 2 CST determinism
    t1 = parser.parse(source_bytes)
    syms1 = extract_file_symbols(source_bytes, t1.root_node, profile)
    slices1 = slice_cst(t1.root_node, source_bytes, profile, max_tokens=32)
    pkts1 = create_slice_packets(slices1, source_bytes, profile, syms1)

    t2 = parser.parse(source_bytes)
    syms2 = extract_file_symbols(source_bytes, t2.root_node, profile)
    slices2 = slice_cst(t2.root_node, source_bytes, profile, max_tokens=32)
    pkts2 = create_slice_packets(slices2, source_bytes, profile, syms2)

    assert len(pkts1) >= 2, f"Expected multi-slice split for {filename}, got {len(pkts1)}"
    assert [(p.block_id, p.line_start, p.line_end, p.content_hash) for p in pkts1] == [
        (p.block_id, p.line_start, p.line_end, p.content_hash) for p in pkts2
    ]

    # Delimiter coalescing invariant
    forbidden_delims = {"{", "}", "};", ");", "})", "]);"}
    for p in pkts1:
        assert p.raw_code.strip() not in forbidden_delims, f"Uncoalesced delimiter in {filename}: {p.raw_code!r}"

    # State pattern extraction invariant
    state_names = [s["symbol_name"] for s in syms1 if s["symbol_type"] == "state_access"]
    assert any(expected_state_token in sn for sn in state_names), (
        f"Expected state token {expected_state_token!r} in {filename}, got {state_names}"
    )

    # Full pipeline convergence to unique root node in SQLite
    db = DigestDatabase(str(tmp_path / f"{expected_lang}.sqlite"))
    try:
        mock_llm = MockLLMClient()
        res = run_pipeline_with_incremental_cache(
            file_path=str(src_file),
            db=db,
            llm_client=mock_llm,
            max_active_tokens=32,
        )
        assert res["language"] == expected_lang
        assert res["l1_misses"] == len(pkts1)
        assert res["max_level"] >= 2
        root = db.get_root_summary(res["snapshot_id"])
        assert root is not None
        assert root["is_root"] == 1
        db.verify_fts_integrity()
    finally:
        db.close()
