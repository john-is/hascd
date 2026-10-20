"""Pass 2 & 3 gated 12B LLM digestion loop and recursive synthesizer for HASCD."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from typing import Any, Protocol

from hascd.ast_slicer import SlicePacket, estimate_tokens
from hascd.storage_db import DigestNode


class LLMClient(Protocol):
    """Protocol for LLM clients generating structured DigestNodes."""

    def generate_digest_node(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[DigestNode] = DigestNode,
    ) -> DigestNode:
        ...


class MockLLMClient:
    """Deterministic mock LLM client for offline unit & integration testing."""

    def __init__(self) -> None:
        self.call_count: int = 0
        self.level_call_counts: dict[int, int] = {}
        self.history: list[dict[str, Any]] = []

    def generate_digest_node(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[DigestNode] = DigestNode,
    ) -> DigestNode:
        self.call_count += 1

        # Extract level from user prompt
        level = 1
        m_level = re.search(r"Level:\s*(\d+)", user_prompt, re.IGNORECASE)
        if m_level:
            level = int(m_level.group(1))

        self.level_call_counts[level] = self.level_call_counts.get(level, 0) + 1

        # Extract target block_id
        block_id = f"L{level}_B001"
        m_block = re.search(r"Target Block ID:\s*(\w+)", user_prompt, re.IGNORECASE)
        if m_block:
            block_id = m_block.group(1)
        elif m_b_start := re.search(r">> ACTIVE BLOCK START \[(\w+):", user_prompt):
            block_id = m_b_start.group(1)

        # Extract source anchors
        source_anchors: list[str] = []
        m_anchors = re.search(r"Source Anchors:\s*(\[[^\]]+\])", user_prompt, re.IGNORECASE)
        if m_anchors:
            try:
                source_anchors = json.loads(m_anchors.group(1).replace("'", '"'))
            except Exception:
                source_anchors = []

        if not source_anchors:
            if level == 1:
                m_lines = re.search(r">> ACTIVE BLOCK START \[\w+:\s*(L\d+-L\d+)\]", user_prompt)
                source_anchors = [m_lines.group(1)] if m_lines else ["L1-L10"]
            else:
                source_anchors = [f"L{level-1}_B001"]

        # Extract preconditions from spine or prompt
        preconditions: list[str] = []
        for line in user_prompt.splitlines():
            if "[L" in line and ("if (" in line or "function " in line or "class " in line):
                preconditions.append(line.split("[L")[0].strip())

        # Extract state reads
        reads: list[str] = []
        for sm in re.finditer(r"(\$_(?:GET|POST|REQUEST|SESSION|COOKIE)\s*\[[^\]]+\])", user_prompt):
            reads.append(sm.group(1))

        # Synthesize intent based on level
        if level == 1:
            intent = f"Mechanics: executes core statements for active block {block_id}."
        elif level == 2:
            intent = f"Workflow: orchestrates domain operations across {', '.join(source_anchors)}."
        else:
            intent = f"Business Logic: enforces high-level governance and policy for {', '.join(source_anchors)}."

        node = DigestNode(
            block_id=block_id,
            level=level,
            source_anchors=source_anchors,
            preconditions=preconditions[:3],
            inputs_and_state_reads=list(set(reads))[:5],
            mutations_and_side_effects=[f"State mutation in {block_id}"],
            cross_references=[],
            summary_intent=intent,
        )

        self.history.append({"user_prompt": user_prompt, "result": node})
        return node


class OpenAILLMClient:
    """OpenAI-compatible client for local 12B LLMs (llama.cpp, vLLM, Ollama v1 endpoints)."""

    def __init__(
        self,
        base_url: str = "http://localhost:8080/v1/chat/completions",
        model_name: str = "local-12b",
        timeout: int = 60,
        api_key: str = "EMPTY",
    ) -> None:
        self.base_url = base_url
        self.model_name = model_name
        self.timeout = timeout
        self.api_key = api_key

    def generate_digest_node(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[DigestNode] = DigestNode,
    ) -> DigestNode:
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
            "max_tokens": 1096,
        }

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        last_err: Exception | None = None
        for attempt in range(3):
            req = urllib.request.Request(
                self.base_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    content_str = resp_data["choices"][0]["message"]["content"]
                    return schema.model_validate_json(content_str)
            except Exception as e:
                last_err = e
                # Retry prompt with error feedback
                payload["messages"].append({"role": "user", "content": f"Schema validation error: {e}. Return strict JSON only."})

        raise RuntimeError(f"Failed to obtain valid DigestNode from LLM after 3 attempts: {last_err}")


# ==============================================================================
# Prompt Construction & Token Gate Enforcement
# ==============================================================================

SYSTEM_PROMPT_L1 = """You are an expert static analysis engine for legacy spaghetti code.
You analyze a single active code block in the context of its AST scope spine and static symbols.
You MUST output ONLY a valid flat JSON object conforming exactly to this schema:
{
  "block_id": "string",
  "level": 1,
  "source_anchors": ["L<start>-L<end>"],
  "preconditions": ["ancestor scope/branch conditions"],
  "inputs_and_state_reads": ["superglobals, globals, db reads, or params"],
  "mutations_and_side_effects": ["db writes, echoed output, returns, state changes"],
  "cross_references": ["called functions, scripts, endpoints"],
  "summary_intent": "Strict 1-2 sentence synthesis of CODE MECHANICS of ONLY the active block."
}
Do NOT include markdown fences, comments, or nested objects."""

SYSTEM_PROMPT_L2_PLUS = """You are an expert software architect synthesizing hierarchical business logic from operational code blocks.
You MUST output ONLY a valid flat JSON object conforming exactly to this schema:
{
  "block_id": "string",
  "level": <level_number>,
  "source_anchors": ["child_block_ids"],
  "preconditions": ["inherited or aggregated conditions"],
  "inputs_and_state_reads": ["aggregated inputs and state reads"],
  "mutations_and_side_effects": ["aggregated mutations and effects"],
  "cross_references": ["aggregated external references"],
  "summary_intent": "Strict 1-2 sentence synthesis of the operational workflow or overarching business rule."
}
Do NOT include markdown fences, comments, or nested objects."""


def enforce_token_gate(
    system_prompt: str,
    base_user_prompt: str,
    referenced_symbols: list[str],
    previous_summaries: list[str],
    max_tokens: int = 3000,
) -> tuple[list[str], list[str]]:
    """Enforce strict <= 3,000 input tokens by truncating symbols first, then previous summaries."""
    symbols = list(referenced_symbols)
    prev_sums = list(previous_summaries)

    def measure() -> int:
        sym_text = "\n".join(symbols)
        prev_text = "\n".join(prev_sums)
        full = f"{system_prompt}\n{base_user_prompt}\n{sym_text}\n{prev_text}"
        return estimate_tokens(full)

    # 1. Truncate referenced_symbols first
    while measure() > max_tokens and symbols:
        symbols.pop()

    # 2. Truncate previous_summaries (oldest first) if still exceeding
    while measure() > max_tokens and prev_sums:
        prev_sums.pop(0)

    return symbols, prev_sums


def build_l1_prompt(
    packet: SlicePacket,
    domain_hint: str = "",
    previous_nodes: list[DigestNode] | None = None,
    max_tokens: int = 3000,
) -> tuple[str, str]:
    """Construct token-gated prompt for Level 1 digestion."""
    prev_summaries = []
    if previous_nodes:
        for p in previous_nodes[-2:]:
            prev_summaries.append(f"Block {p.block_id}: {p.summary_intent}")

    base_prompt = (
        f"Domain Hint: {domain_hint or 'None'}\n"
        f"Target Block ID: {packet.block_id}\n"
        f"Level: 1\n"
        f"Language: {packet.language}\n"
        f"Source Line Range: L{packet.line_start}-L{packet.line_end}\n\n"
        f"{packet.spine_header}\n"
        f"// >>> ACTIVE BLOCK START [{packet.block_id}: L{packet.line_start}-L{packet.line_end}] <<<\n"
        f"{packet.raw_code}\n"
        f"// >>> ACTIVE BLOCK END [{packet.block_id}] <<<\n"
        f"// >>> FORTHCOMING EDGE PEEK <<<\n"
        f"{packet.forthcoming_peek}\n"
    )

    gated_symbols, gated_prev = enforce_token_gate(
        SYSTEM_PROMPT_L1,
        base_prompt,
        packet.referenced_symbols,
        prev_summaries,
        max_tokens=max_tokens,
    )

    sym_section = f"Referenced Static Symbols:\n" + ("\n".join(f"- {s}" for s in gated_symbols) or "None")
    prev_section = f"Previous Block Summaries:\n" + ("\n".join(f"- {s}" for s in gated_prev) or "None")

    user_prompt = f"{base_prompt}\n{sym_section}\n\n{prev_section}\n"
    return SYSTEM_PROMPT_L1, user_prompt


def build_higher_level_prompt(
    target_block_id: str,
    level: int,
    child_nodes: list[DigestNode],
    domain_hint: str = "",
    previous_summary: str = "",
    forthcoming_summary: str = "",
    max_tokens: int = 3000,
) -> tuple[str, str]:
    """Construct token-gated prompt for Level 2+ synthesis."""
    child_json_list = [
        {
            "block_id": c.block_id,
            "source_anchors": c.source_anchors,
            "summary_intent": c.summary_intent,
            "inputs": c.inputs_and_state_reads,
            "mutations": c.mutations_and_side_effects,
            "preconditions": c.preconditions,
        }
        for c in child_nodes
    ]

    base_prompt = (
        f"Domain Hint: {domain_hint or 'None'}\n"
        f"Target Block ID: {target_block_id}\n"
        f"Level: {level}\n"
        f"Source Anchors: {json.dumps([c.block_id for c in child_nodes])}\n\n"
        f"Previous Batch Summary: {previous_summary or 'None'}\n"
        f"Forthcoming Sibling Summary: {forthcoming_summary or 'None'}\n\n"
        f"Active Child Blocks to Synthesize ({len(child_nodes)} blocks):\n"
        f"{json.dumps(child_json_list, indent=2)}\n"
    )

    return SYSTEM_PROMPT_L2_PLUS, base_prompt
