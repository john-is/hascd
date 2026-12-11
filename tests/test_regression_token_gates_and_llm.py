# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Strict Regression Suite: L1/L2+ Token Ceilings, L2+ Forthcoming Summary, Thinking Models & Retry Roles."""

from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path
from typing import Any

from hascd.ast_slicer import SlicePacket, estimate_tokens
from hascd.digester_loop import (
    MockLLMClient,
    OpenAILLMClient,
    build_higher_level_prompt,
    build_l1_prompt,
)
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.storage_db import DigestDatabase, DigestNode


def test_l2_forthcoming_sibling_summary_is_populated(tmp_path: Path) -> None:
    """Level 2 batch 1 prompt must include batch 2's child summaries in `Forthcoming Sibling Summary`."""
    src = tmp_path / "ten_steps.py"
    src.write_text(
        "\n".join(
            f"def workflow_step_{i}(ctx):\n    step_name = 'STEP_MARKER_{i}'\n    return f'{{step_name}}:{{ctx}}'\n"
            for i in range(1, 31)
        ),
        encoding="utf-8",
    )

    db = DigestDatabase(str(tmp_path / "forth.sqlite"))
    mock = MockLLMClient()
    try:
        res = run_pipeline_with_incremental_cache(str(src), db, mock, max_active_tokens=26)
        l2_nodes = db.get_nodes_by_level(res["snapshot_id"], 2)
        assert len(l2_nodes) >= 2, "Expected >= 2 Level 2 batches"
        # Batch boundaries are content-defined, so look up which L1 block actually opens batch 2.
        next_batch_first_child = db.get_children(res["snapshot_id"], "L2_B002")[0]["block_id"]

        l2_b001_call = next(
            h for h in mock.history if "Target Block ID: L2_B001" in h["user_prompt"]
        )
        prompt_text = l2_b001_call["user_prompt"]
        assert "Forthcoming Sibling Summary (context only, a different part of the file): None" not in prompt_text, (
            f"Forthcoming Sibling Summary was dead ('None') in L2_B001 prompt:\n{prompt_text}"
        )
        assert f"{next_batch_first_child}:" in prompt_text, (
            f"Expected next batch's {next_batch_first_child} summary in lookahead:\n{prompt_text}"
        )
    finally:
        db.close()


def test_strict_token_gate_ceiling_at_l1_and_l2_plus() -> None:
    """Adversarial oversized L1 leaf literals and verbose L2 child batches must strictly obey <= max_tokens."""
    # 1. Adversarial L1 packet: 24,000-char unsplittable literal + 50 symbols + deep 25-line spine + 2 prior nodes
    giant_literal = 'SQL_BLOB = "' + ("SELECT col_a, col_b FROM legacy_ledger WHERE flag = 1; " * 450) + '"'
    deep_spine = "// === AST SPINE (ACTIVE SCOPE PATH) ===\n" + "\n".join(
        f"{'  ' * i}if (cond_guard_level_{i} == true) {{ [L{i + 1}]" for i in range(25)
    )
    fifty_symbols = [f"func helper_function_number_{i}($arg_a, $arg_b) [L{i * 10}-L{i * 10 + 8}]" for i in range(50)]
    prev_nodes = [
        DigestNode(
            block_id=f"L1_B00{i}",
            level=1,
            source_anchors=["L1-L10"],
            summary_intent="Prior summary " * 40,
        )
        for i in (1, 2)
    ]

    packet = SlicePacket(
        block_id="L1_B003",
        language="php",
        line_start=100,
        line_end=120,
        raw_code=giant_literal,
        spine_header=deep_spine,
        forthcoming_peek="next_line_peek();\n" * 12,
        referenced_symbols=fifty_symbols,
        content_hash="dummy_hash",
        last_modified_commit="UNTRACKED",
        last_modified_time="",
    )

    for budget in (3000, 1200):
        sys_p, user_p = build_l1_prompt(packet, domain_hint="Billing " * 60, previous_nodes=prev_nodes, max_tokens=budget)
        measured = estimate_tokens(f"{sys_p}\n{user_p}")
        assert measured <= budget, f"L1 token gate breached: {measured} > {budget}"

    # 2. Adversarial L2+ batch: 6 children each stuffed with huge arrays & 800-char summaries
    verbose_children = [
        DigestNode(
            block_id=f"L1_B00{i}",
            level=1,
            source_anchors=[f"L{i * 100}-L{i * 100 + 99}" for _ in range(12)],
            preconditions=[f"complex_ancestor_guard_expression_{i}_{j} == true" for j in range(20)],
            inputs_and_state_reads=[f"$_POST['massive_payload_field_identifier_{i}_{j}']" for j in range(25)],
            mutations_and_side_effects=[f"UPDATE enterprise_audit_table_{j} SET status='COMMITTED'" for j in range(25)],
            cross_references=[f"/api/v1/internal_service_endpoint_{j}" for j in range(20)],
            summary_intent=(f"Child {i} detailed operational mechanics description. " * 20),
        )
        for i in range(1, 7)
    ]

    for budget in (3000, 1000):
        sys_p2, user_p2 = build_higher_level_prompt(
            target_block_id="L2_B001",
            level=2,
            child_nodes=verbose_children,
            domain_hint="Enterprise ERP " * 40,
            previous_summary="Prev batch " * 60,
            forthcoming_summary="Next batch " * 60,
            max_tokens=budget,
        )
        measured_l2 = estimate_tokens(f"{sys_p2}\n{user_p2}")
        assert measured_l2 <= budget, f"L2+ token gate breached: {measured_l2} > {budget}"


def test_openai_client_thinking_strip_alternating_roles_and_network_retry() -> None:
    """Verify <think> + ```json stripping, alternating assistant/user retry roles, and clean HTTP 503 retries."""
    captured_requests: list[dict[str, Any]] = []
    scripted_responses: list[tuple[int, str]] = []

    class _MockServerHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            captured_requests.append(body)

            status, content = scripted_responses.pop(0)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            if status == 200:
                envelope = {"choices": [{"message": {"role": "assistant", "content": content}}]}
                self.wfile.write(json.dumps(envelope).encode("utf-8"))
            else:
                self.wfile.write(b'{"error": "service unavailable"}')

        def log_message(self, format: str, *args: Any) -> None:  # silence request logging; name must match the base
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockServerHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    valid_json = json.dumps(
        {
            "block_id": "L1_B001",
            "level": 1,
            "source_anchors": ["L1-L15"],
            "preconditions": ["role == admin"],
            "inputs_and_state_reads": ["$_POST['id']"],
            "mutations_and_side_effects": ["DB insert"],
            "cross_references": [],
            "summary_intent": "Validates admin role and inserts record.",
        }
    )

    client = OpenAILLMClient(
        base_url=f"http://127.0.0.1:{port}/v1/chat/completions",
        model_name="mellum2.1-12b-thinking-16k",
        timeout=5,
        retry_backoff=0.01,
    )

    try:
        # Case 1: <think> containing decoy invalid JSON + markdown ```json fence -> succeeds on attempt 1
        captured_requests.clear()
        scripted_responses[:] = [
            (
                200,
                (
                    "<think>\nLet me draft: {\"wrong_schema\": 123, broken}\n</think>\n"
                    f"```json\n{valid_json}\n```\n"
                ),
            )
        ]
        node1 = client.generate_digest_node("sys", "user prompt 1")
        assert node1.block_id == "L1_B001"
        assert len(captured_requests) == 1

        # Case 2: Invalid JSON on attempt 1 -> attempt 2 MUST send alternating [system, user, assistant, user]
        captured_requests.clear()
        scripted_responses[:] = [
            (200, '{"block_id": "L1_B001", "missing_required_fields": true}'),
            (200, valid_json),
        ]
        node2 = client.generate_digest_node("sys", "user prompt 2")
        assert node2.summary_intent == "Validates admin role and inserts record."
        assert len(captured_requests) == 2
        roles_attempt_2 = [m["role"] for m in captured_requests[1]["messages"]]
        assert roles_attempt_2 == ["system", "user", "assistant", "user"], (
            f"Broken chat-template role alternation on validation retry: {roles_attempt_2}"
        )

        # Case 3: HTTP 503 transient failure on attempt 1 -> attempt 2 MUST keep clean [system, user] messages
        captured_requests.clear()
        scripted_responses[:] = [
            (503, ""),
            (200, valid_json),
        ]
        node3 = client.generate_digest_node("sys", "user prompt 3")
        assert node3.block_id == "L1_B001"
        assert len(captured_requests) == 2
        roles_after_503 = [m["role"] for m in captured_requests[1]["messages"]]
        assert roles_after_503 == ["system", "user"], (
            f"HTTP 503 retry polluted messages with validation prompt: {roles_after_503}"
        )
    finally:
        server.shutdown()
        server.server_close()
