# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Pass 2 & 3 gated 12B LLM digestion loop and recursive synthesizer for HASCD."""

from __future__ import annotations

import difflib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Protocol

from pydantic import ValidationError

from hascd.ast_slicer import SlicePacket, estimate_tokens
from hascd.storage_db import STATIC_ONLY_GENERATOR_IDENTITY, DigestNode

DEFAULT_OPENAI_URL = "http://localhost:8080/v1/chat/completions"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_LLM_MODEL = "local-12b"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"

# Bump whenever the user-prompt layout or token-gate trimming logic changes in a way that alters LLM output.
# (System prompt text is hashed automatically into the generator fingerprint.)
# tests/test_regression_digest_versions_golden.py fails until this is bumped after such a change.
PROMPT_FORMAT_VERSION = "3"  # 3: summary quality checks with one corrective retry; root has its own prompt

# Local 7B-12B models on laptop hardware can need well over a minute for one long reply.
DEFAULT_LLM_TIMEOUT = 300

_THINK_OPEN = "<think>"
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{[\s\S]*?\})\s*```", re.IGNORECASE)


def extract_json_payload(raw_text: str) -> str:
    """Strip <think>...</think> reasoning chains and markdown fences to isolate the JSON object."""
    cleaned = _THINK_TAG_RE.sub("", raw_text or "").strip()
    if _THINK_OPEN in cleaned.lower():
        idx = cleaned.lower().find(_THINK_OPEN)
        before = cleaned[:idx].strip()
        cleaned = before if "{" in before else cleaned[idx + len(_THINK_OPEN) :].strip()

    fence_m = _JSON_FENCE_RE.search(cleaned)
    if fence_m:
        return fence_m.group(1).strip()

    first_brace = cleaned.find("{")
    if first_brace == -1:
        return cleaned

    decoder = json.JSONDecoder()
    for pos in range(first_brace, len(cleaned)):
        if cleaned[pos] != "{":
            continue
        try:
            _, end_idx = decoder.raw_decode(cleaned, pos)
            return cleaned[pos:end_idx]
        except json.JSONDecodeError:
            continue

    last_brace = cleaned.rfind("}")
    if last_brace > first_brace:
        return cleaned[first_brace : last_brace + 1]
    return cleaned


class LLMClient(Protocol):
    """Protocol for LLM clients generating structured DigestNodes.

    Clients should also expose a `cache_identity: str` attribute naming the generator (e.g. model and
    endpoint); it is folded into the cache fingerprint. Clients without one fall back to their class name.
    Template-based clients set `templated_summaries = True` so the pipeline does not treat their repeated
    wording as a summary copied from a neighbouring block.
    """

    def generate_digest_node(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[DigestNode] = DigestNode,
    ) -> DigestNode:
        ...


class MockLLMClient:
    """Deterministic mock LLM client for offline unit & integration testing."""

    cache_identity = "mock"
    templated_summaries = True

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

        level = 1
        m_level = re.search(r"Level:\s*(\d+)", user_prompt, re.IGNORECASE)
        if m_level:
            level = int(m_level.group(1))

        self.level_call_counts[level] = self.level_call_counts.get(level, 0) + 1

        block_id = f"L{level}_B001"
        m_block = re.search(r"Target Block ID:\s*(\w+)", user_prompt, re.IGNORECASE)
        if m_block:
            block_id = m_block.group(1)
        elif m_b_start := re.search(r">> ACTIVE BLOCK START \[(\w+):", user_prompt):
            block_id = m_b_start.group(1)

        source_anchors: list[str] = []
        m_anchors = re.search(r"Source Anchors:\s*(\[[^\]]+\])", user_prompt, re.IGNORECASE)
        if m_anchors:
            try:
                source_anchors = json.loads(m_anchors.group(1).replace("'", '"'))
            except json.JSONDecodeError:
                source_anchors = []

        if not source_anchors:
            if level == 1:
                m_lines = re.search(r">> ACTIVE BLOCK START \[\w+:\s*(L\d+-L\d+)\]", user_prompt)
                source_anchors = [m_lines.group(1)] if m_lines else ["L1-L10"]
            else:
                source_anchors = [f"L{level - 1}_B001"]

        preconditions: list[str] = []
        for line in user_prompt.splitlines():
            if "[L" in line and any(
                kw in line for kw in ("if (", "if ", "elif ", "elseif ", "function ", "def ", "class ")
            ):
                preconditions.append(line.split("[L")[0].strip())

        reads: list[str] = []
        for sm in re.finditer(
            r"(\$_(?:GET|POST|REQUEST|SESSION|COOKIE|SERVER)\s*\[[^\]]+\]"
            r"|os\.environ(?:\.get)?\s*[\[\(][^\])\n]+[\]\)]"
            r"|process\.env\.[A-Za-z0-9_]+)",
            user_prompt,
        ):
            reads.append(sm.group(1))

        if level == 1:
            intent = f"Mechanics: executes core statements for active block {block_id}."
        elif level == 2:
            intent = f"Workflow: orchestrates domain operations across {', '.join(source_anchors)}."
        else:
            intent = f"Business Logic: enforces high-level governance and policy for {', '.join(source_anchors)}."

        node = schema(
            block_id=block_id,
            level=level,
            source_anchors=source_anchors,
            preconditions=preconditions[:3],
            inputs_and_state_reads=sorted(set(reads))[:5],
            mutations_and_side_effects=[f"State mutation in {block_id}"],
            cross_references=[],
            summary_intent=intent,
        )

        self.history.append({"system_prompt": system_prompt, "user_prompt": user_prompt, "result": node})
        return node


class StaticOnlyLLMClient:
    """Zero-LLM static synthesizer extracting CST preconditions, state reads, and symbol edges offline."""

    cache_identity = STATIC_ONLY_GENERATOR_IDENTITY
    templated_summaries = True

    def generate_digest_node(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[DigestNode] = DigestNode,
    ) -> DigestNode:
        level = 1
        if m_lvl := re.search(r"Level:\s*(\d+)", user_prompt):
            level = int(m_lvl.group(1))

        block_id = f"L{level}_B001"
        if m_blk := re.search(r"Target Block ID:\s*(\w+)", user_prompt):
            block_id = m_blk.group(1)

        anchors: list[str] = []
        if m_anc := re.search(r"Source Anchors:\s*(\[[^\]]+\])", user_prompt):
            try:
                anchors = json.loads(m_anc.group(1))
            except json.JSONDecodeError:
                anchors = []
        if not anchors and (m_rng := re.search(r"Source Line Range:\s*(L\d+-L\d+)", user_prompt)):
            anchors = [m_rng.group(1)]

        preconds: list[str] = []
        reads: list[str] = []
        refs: list[str] = []

        if level == 1:
            in_spine = False
            in_syms = False
            for line in user_prompt.splitlines():
                if line.startswith("// === AST SPINE"):
                    in_spine = True
                    continue
                if line.startswith("// >>> ACTIVE BLOCK START"):
                    in_spine = False
                    continue
                if line.startswith("Referenced Static Symbols:"):
                    in_syms = True
                    continue
                if line.startswith("Previous Block Summaries"):
                    in_syms = False
                    continue

                # Fold/elision markers ("// ... [Lines 49-50 folded -> ...] ...") are not scope conditions.
                if in_spine and "[L" in line and not line.strip().startswith("// ..."):
                    preconds.append(line.split("[L")[0].strip())
                elif in_syms and line.startswith("- "):
                    item = line[2:].strip()
                    if item.endswith("[State]"):
                        reads.append(item[: -len("[State]")].strip())
                    else:
                        refs.append(item)

            scope_hint = preconds[-1] if preconds else "file root scope"
            summary = f"[Static L1] Block {block_id} ({', '.join(anchors)}) inside `{scope_hint}`."
        else:
            summary = f"[Static L{level}] Structural group covering {', '.join(anchors)}."

        return schema(
            block_id=block_id,
            level=level,
            source_anchors=anchors or [block_id],
            preconditions=preconds[:5],
            inputs_and_state_reads=reads[:8],
            mutations_and_side_effects=[],
            cross_references=refs[:8],
            summary_intent=summary,
        )


class OpenAILLMClient:
    """OpenAI-compatible client for local 7B-12B LLMs (Ollama, llama.cpp, vLLM) & Thinking models."""

    def __init__(
        self,
        base_url: str | None = None,
        model_name: str | None = None,
        timeout: int = DEFAULT_LLM_TIMEOUT,
        api_key: str | None = None,
        max_attempts: int = 3,
        retry_backoff: float = 0.25,
    ) -> None:
        self.base_url = base_url or os.environ.get("HASCD_LLM_URL") or DEFAULT_OPENAI_URL
        self.model_name = model_name or os.environ.get("HASCD_LLM_MODEL") or DEFAULT_LLM_MODEL
        self.timeout = timeout
        self.api_key = api_key or os.environ.get("HASCD_LLM_API_KEY") or "EMPTY"
        self.max_attempts = max(1, max_attempts)
        self.retry_backoff = max(0.0, retry_backoff)

    @property
    def cache_identity(self) -> str:
        # The endpoint is included because some servers (e.g. llama.cpp) ignore the model name.
        return f"openai-compatible|{self.base_url}|{self.model_name}"

    def generate_digest_node(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[DigestNode] = DigestNode,
    ) -> DigestNode:
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

        host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({}))
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.build_opener()
        )

        last_err: Exception | None = None
        for attempt in range(self.max_attempts):
            payload = {
                "model": self.model_name,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
                "max_tokens": 1200,
            }
            req = urllib.request.Request(
                self.base_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )

            content_str = ""
            try:
                with opener.open(req, timeout=self.timeout) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    content_str = resp_data["choices"][0]["message"]["content"] or ""
            # OSError covers urllib's HTTPError/URLError and TimeoutError.
            except (OSError, KeyError, json.JSONDecodeError) as net_err:
                last_err = net_err
                # Transient network/HTTP error: do NOT pollute messages with consecutive user turns
                if attempt + 1 < self.max_attempts and self.retry_backoff > 0:
                    time.sleep(self.retry_backoff * (2 ** attempt))
                continue

            try:
                json_str = extract_json_payload(content_str)
                return schema.model_validate_json(json_str)
            except (ValidationError, ValueError) as val_err:  # ValueError includes json.JSONDecodeError
                last_err = val_err
                # Maintain strict alternating system -> user -> assistant -> user role sequence
                messages.append({"role": "assistant", "content": content_str or "{}"})
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Schema validation error: {val_err}. "
                            "Return ONLY a flat JSON object matching the exact schema with no extra text."
                        ),
                    }
                )

        raise RuntimeError(f"Failed to obtain valid DigestNode from LLM after {self.max_attempts} attempts: {last_err}")


# ==============================================================================
# Prompt Construction & Strict Token Gate Enforcement (L1 and L2+)
# ==============================================================================

# Lines of the next block shown after the active block. Enough to show how a split statement continues;
# more invites the model to describe code that is not in the active block.
PEEK_MAX_LINES = 4

SYSTEM_PROMPT_L1 = """You are an expert static analysis engine for legacy and monolithic code.
You analyze a single active code block in the context of its AST scope spine and static symbols.
You MUST output ONLY a valid flat JSON object conforming exactly to this schema:
{
  "block_id": "string",
  "level": 1,
  "source_anchors": ["L<start>-L<end>"],
  "preconditions": ["ancestor scope/branch conditions"],
  "inputs_and_state_reads": ["superglobals, env vars, globals, db reads, or params"],
  "mutations_and_side_effects": ["db writes, echoed output, returns, state changes"],
  "cross_references": ["called functions, scripts, endpoints"],
  "summary_intent": "1-2 sentences on what ONLY the active block does, naming its concrete values."
}
Rules:
- Describe ONLY the code between ACTIVE BLOCK START and ACTIVE BLOCK END. The AST spine, the NEXT BLOCK
  PREVIEW and the previous block summaries are context only: never attribute their code or behavior to this block.
- In summary_intent, name the concrete values that decide behavior: thresholds, rates, status codes,
  string keys, endpoints and called functions.
Do NOT include markdown fences, comments, nested objects, or lengthy <think> blocks."""

SYSTEM_PROMPT_L2_PLUS = """You are an expert software architect. You are given the summaries of consecutive child blocks of one
source file, and you write the summary of the parent block that contains all of them.
You MUST output ONLY a valid flat JSON object conforming exactly to this schema:
{
  "block_id": "string",
  "level": <level_number>,
  "source_anchors": ["child_block_ids"],
  "preconditions": ["inherited or aggregated conditions"],
  "inputs_and_state_reads": ["aggregated inputs and state reads"],
  "mutations_and_side_effects": ["aggregated mutations and effects"],
  "cross_references": ["aggregated external references"],
  "summary_intent": "1-2 sentences stating the one purpose the active child blocks serve together."
}
Rules:
- Do NOT list or copy the child summaries. Work out what the children accomplish together and state that.
  Level 2: the workflow they implement. Level 3 and above: the responsibility of this part of the file.
- Example. Children: "Reads the cart total from the session." / "Applies a 10% discount above 100 EUR." /
  "Writes the invoice row." Bad: "Reads the cart total, applies a discount, and writes the invoice row."
  Good: "Checks out a cart, granting a 10% discount on orders above 100 EUR."
- Summarize ONLY the Active Child Blocks. The Previous Batch Summary and Forthcoming Sibling Summary describe
  OTHER parts of the file: use them only for continuity and never repeat or paraphrase them.
- Name the key business rules with their concrete values (thresholds, statuses, endpoints).
Do NOT include markdown fences, comments, nested objects, or lengthy <think> blocks."""


SYSTEM_PROMPT_ROOT = """You are an expert software architect. You are given the summaries of the top-level parts of one source
file, and you write the summary of the whole file: what it is responsible for in the system it belongs to.
You MUST output ONLY a valid flat JSON object conforming exactly to this schema:
{
  "block_id": "string",
  "level": <level_number>,
  "source_anchors": ["child_block_ids"],
  "preconditions": ["conditions under which the file's behavior applies"],
  "inputs_and_state_reads": ["the file's main inputs and state reads"],
  "mutations_and_side_effects": ["the file's main mutations and effects"],
  "cross_references": ["the file's main external references"],
  "summary_intent": "1-2 sentences naming the file's single responsibility, not the steps that carry it out."
}
Rules:
- Do NOT list the parts or their activities. Name the one responsibility that explains why the file exists,
  then at most the one or two rules that matter most to it.
- Example. Parts: "Validates the cart and applies discounts." / "Charges the card through the payment
  gateway." / "Emails the receipt and updates stock." Bad: "Validates the cart, charges the card, and emails
  the receipt." Good: "Implements the web shop's checkout, turning a cart into a paid, confirmed order."
Do NOT include markdown fences, comments, nested objects, or lengthy <think> blocks."""

# Plain-language meaning of each summary_defects key, shown to users for nodes whose defect survived the retry.
DEFECT_LABELS = {
    "copies_context": "may describe a neighbouring block",
    "restates_children": "lists or copies its parts instead of summarizing them",
    "echoes_prompt": "repeats the prompt's wording",
    "names_block_id": "looks like template output, not a description",
}


PREV_BLOCKS_HEADER ="Previous Block Summaries (context only, describe other blocks):"


def cap_peek(peek: str, max_lines: int = PEEK_MAX_LINES) -> str:
    """Keep only the first lines of the next block, so the preview stays smaller than typical active blocks."""
    lines = peek.splitlines()
    if len(lines) <= max_lines:
        return peek
    return "\n".join([*lines[:max_lines], "// ... [preview truncated]"])


def summaries_too_similar(a: str, b: str, threshold: float = 0.85) -> bool:
    """True when a generated summary is (nearly) a copy of a context summary it was shown."""
    a_norm, b_norm = " ".join(a.lower().split()), " ".join(b.lower().split())
    if not a_norm or not b_norm:
        return False
    return difflib.SequenceMatcher(None, a_norm, b_norm).ratio() >= threshold


# ==============================================================================
# Summary quality checks (real models only; template clients repeat their wording by design)
# ==============================================================================
# Thresholds were set on qwen2.5-coder:7b digests of this repository. Summaries stitched from their children
# take 0.58-1.00 of their text from at least two children (in wide batches each child may supply under 10%, so
# any copied run counts as a contribution); real syntheses take 0.00-0.49. A parent may closely
# follow ONE child when that child already describes the whole (seen at similarity ratios 0.72-0.79), so a
# single child only counts as copied at the near-copy ratio used for neighbours (0.85; a verbatim copy is 1.00).
# Prompt echoes share a 57-character run with the system prompt, every other summary at most 16.

RESTATED_MIN_RUN = 20
RESTATED_MAX_FRACTION = 0.5
PROMPT_ECHO_MIN_CHARS = 30
BLOCK_ID_RE = re.compile(r"\bL\d+_B\d{3}\b")

RETRY_NOTES = {
    "copies_context": "It described a neighbouring block. Describe only the active block(s).",
    "restates_children": (
        "It listed or copied the child summaries. Do not list them: state in 1-2 sentences the one purpose "
        "they serve together."
    ),
    "echoes_prompt": "It repeated wording from these instructions. Describe the code in your own words.",
    "names_block_id": (
        "It contained block IDs or text the code produces instead of a description of the code. Describe what "
        "the code does, without block IDs."
    ),
}


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def source_shares(summary: str, sources: list[str], min_run: int = RESTATED_MIN_RUN) -> list[float]:
    """Per source, the share of the summary's characters copied from it in verbatim runs of >= min_run characters.

    A character covered by runs from several sources is credited only to the source with the longest run, so
    wording that sources share with each other is not counted twice.
    """
    s = _norm(summary)
    if not s:
        return [0.0] * len(sources)
    best: list[tuple[int, int]] = [(0, -1)] * len(s)  # (run length, source index) per summary character
    for idx, src in enumerate(sources):
        matcher = difflib.SequenceMatcher(None, s, _norm(src), autojunk=False)
        for block in matcher.get_matching_blocks():
            if block.size >= min_run:
                for pos in range(block.a, block.a + block.size):
                    if block.size > best[pos][0]:
                        best[pos] = (block.size, idx)
    counts = [0] * len(sources)
    for _, idx in best:
        if idx >= 0:
            counts[idx] += 1
    return [c / len(s) for c in counts]


def restated_fraction(summary: str, sources: list[str], min_run: int = RESTATED_MIN_RUN) -> float:
    """Share of the summary's characters inside runs of >= min_run characters copied verbatim from any source."""
    return sum(source_shares(summary, sources, min_run))


def restates_children(summary: str, children: list[str]) -> bool:
    """True when a parent summary is stitched together from two or more children, or nearly copies one child."""
    shares = source_shares(summary, children)
    stitched = sum(shares) >= RESTATED_MAX_FRACTION and sum(x > 0 for x in shares) >= 2
    return stitched or any(summaries_too_similar(summary, c) for c in children)


def _longest_shared_run(a: str, b: str) -> str:
    a_norm, b_norm = _norm(a), _norm(b)
    m = difflib.SequenceMatcher(None, a_norm, b_norm, autojunk=False).find_longest_match(0, len(a_norm), 0, len(b_norm))
    return a_norm[m.a : m.a + m.size]


def summary_defects(
    summary: str,
    *,
    system_prompt: str,
    context: list[str] | tuple[str, ...] = (),
    children: list[str] | tuple[str, ...] = (),
    source_text: str = "",
) -> list[str]:
    """Return the RETRY_NOTES keys of every defect found in a generated summary (empty list: no defects).

    context: summaries of neighbouring blocks shown to the model; children: summaries the parent was built from;
    source_text: what the summary describes (code at L1, child summaries above), so wording or block IDs that
    genuinely occur there are not mistaken for prompt echoes or template output.
    """
    defects: list[str] = []
    if any(summaries_too_similar(summary, t) for t in context if t):
        defects.append("copies_context")
    if len(children) > 1 and restates_children(summary, list(children)):
        defects.append("restates_children")
    echo = _longest_shared_run(summary, system_prompt)
    if len(echo) >= PROMPT_ECHO_MIN_CHARS and echo not in _norm(source_text):
        defects.append("echoes_prompt")
    if any(block_id not in source_text for block_id in BLOCK_ID_RE.findall(summary)):
        defects.append("names_block_id")
    return defects


def retry_note(defects: list[str]) -> str:
    """Correction appended to the user prompt of the single retry after a defective summary."""
    lines = "\n".join(f"- {RETRY_NOTES[d]}" for d in defects)
    return f"\n\nYour previous answer for this block was rejected:\n{lines}\n"


def _assemble_l1_user_prompt(
    domain_hint: str,
    block_id: str,
    language: str,
    line_start: int,
    line_end: int,
    spine_header: str,
    raw_code: str,
    forthcoming_peek: str,
    symbols: list[str],
    prev_summaries: list[str],
) -> str:
    sym_section = "Referenced Static Symbols:\n" + ("\n".join(f"- {s}" for s in symbols) or "None")
    prev_section = PREV_BLOCKS_HEADER + "\n" + ("\n".join(f"- {s}" for s in prev_summaries) or "None")
    return (
        f"Domain Hint: {domain_hint or 'None'}\n"
        f"Target Block ID: {block_id}\n"
        f"Level: 1\n"
        f"Language: {language}\n"
        f"Source Line Range: L{line_start}-L{line_end}\n\n"
        f"{spine_header}\n"
        f"// >>> ACTIVE BLOCK START [{block_id}: L{line_start}-L{line_end}] <<<\n"
        f"{raw_code}\n"
        f"// >>> ACTIVE BLOCK END [{block_id}] <<<\n"
        f"// >>> NEXT BLOCK PREVIEW (context only, NOT part of {block_id}) <<<\n"
        f"{forthcoming_peek}\n\n"
        f"{sym_section}\n\n"
        f"{prev_section}\n"
    )


def enforce_token_gate(
    system_prompt: str,
    base_user_prompt: str,
    referenced_symbols: list[str],
    previous_summaries: list[str],
    max_tokens: int = 3000,
) -> tuple[list[str], list[str]]:
    """Enforce <= max_tokens on auxiliary symbol and summary lists."""
    symbols = list(referenced_symbols)
    prev_sums = list(previous_summaries)

    def measure() -> int:
        sym_section = "Referenced Static Symbols:\n" + ("\n".join(f"- {s}" for s in symbols) or "None")
        prev_section = PREV_BLOCKS_HEADER + "\n" + ("\n".join(f"- {s}" for s in prev_sums) or "None")
        full = f"{system_prompt}\n{base_user_prompt}\n{sym_section}\n\n{prev_section}\n"
        return estimate_tokens(full)

    while measure() > max_tokens and symbols:
        symbols.pop()

    while measure() > max_tokens and prev_sums:
        prev_sums.pop(0)

    return symbols, prev_sums


def build_l1_prompt(
    packet: SlicePacket,
    domain_hint: str = "",
    previous_nodes: list[DigestNode] | None = None,
    max_tokens: int = 3000,
    include_peek: bool = True,
) -> tuple[str, str]:
    """Construct strictly token-gated prompt (<= max_tokens) for Level 1 digestion."""
    prev_summaries: list[str] = []
    if previous_nodes:
        for p in previous_nodes[-2:]:
            prev_summaries.append(f"Block {p.block_id}: {p.summary_intent}")

    symbols = list(packet.referenced_symbols)
    spine = packet.spine_header
    raw_code = packet.raw_code
    peek = cap_peek(packet.forthcoming_peek) if include_peek else "// [Omitted]"
    hint = (domain_hint or "")[:240]

    def current_prompt() -> str:
        return _assemble_l1_user_prompt(
            domain_hint=hint,
            block_id=packet.block_id,
            language=packet.language,
            line_start=packet.line_start,
            line_end=packet.line_end,
            spine_header=spine,
            raw_code=raw_code,
            forthcoming_peek=peek,
            symbols=symbols,
            prev_summaries=prev_summaries,
        )

    def total_tokens(up: str) -> int:
        return estimate_tokens(f"{SYSTEM_PROMPT_L1}\n{up}")

    user_prompt = current_prompt()

    # 1. Trim referenced static symbols first
    while total_tokens(user_prompt) > max_tokens and symbols:
        symbols.pop()
        user_prompt = current_prompt()

    # 2. Trim previous block summaries (oldest first)
    while total_tokens(user_prompt) > max_tokens and prev_summaries:
        prev_summaries.pop(0)
        user_prompt = current_prompt()

    # 3. Collapse forthcoming peek if still exceeding budget
    if total_tokens(user_prompt) > max_tokens and peek != "// [Omitted for token gate]":
        peek = "// [Omitted for token gate]"
        user_prompt = current_prompt()

    # 4. Compact ultra-deep spine header if still exceeding budget
    if total_tokens(user_prompt) > max_tokens:
        spine_lines = spine.splitlines()
        if len(spine_lines) > 6:
            spine = "\n".join([*spine_lines[:3], "  // ... [middle spine elided] ...", *spine_lines[-3:]])
        if len(spine) > 400:
            spine = spine[:397] + "..."
        user_prompt = current_prompt()

    # 5. Hard clamp unsplittable oversized leaf literals in raw_code to guarantee <= max_tokens
    if total_tokens(user_prompt) > max_tokens:
        empty_shell = _assemble_l1_user_prompt(
            domain_hint=hint,
            block_id=packet.block_id,
            language=packet.language,
            line_start=packet.line_start,
            line_end=packet.line_end,
            spine_header=spine,
            raw_code="",
            forthcoming_peek=peek,
            symbols=symbols,
            prev_summaries=prev_summaries,
        )
        marker = "\n/* ... [oversized leaf truncated for token gate] ... */\n"
        max_total_chars = max_tokens * 4
        used_chars = len(SYSTEM_PROMPT_L1) + 1 + len(empty_shell) + len(marker)
        avail_chars = max(80, max_total_chars - used_chars)
        head_len = (avail_chars * 2) // 3
        tail_len = max(20, avail_chars - head_len)
        raw_code = raw_code[:head_len] + marker + raw_code[-tail_len:]
        user_prompt = current_prompt()
        # Final safety trim if marker pushed 1-2 tokens over
        while total_tokens(user_prompt) > max_tokens and len(raw_code) > 40:
            raw_code = raw_code[: max(20, len(raw_code) - 80)]
            user_prompt = current_prompt()

    return SYSTEM_PROMPT_L1, user_prompt


def build_higher_level_prompt(
    target_block_id: str,
    level: int,
    child_nodes: list[DigestNode],
    domain_hint: str = "",
    previous_summary: str = "",
    forthcoming_summary: str = "",
    max_tokens: int = 3000,
    is_root: bool = False,
) -> tuple[str, str]:
    """Construct strictly token-gated prompt (<= max_tokens) for Level 2+ synthesis.

    is_root selects SYSTEM_PROMPT_ROOT, which asks for the file's responsibility instead of a workflow.
    """
    system_prompt = SYSTEM_PROMPT_ROOT if is_root else SYSTEM_PROMPT_L2_PLUS
    hint = (domain_hint or "")[:240]
    prev_sum = previous_summary or ""
    forth_sum = forthcoming_summary or ""
    anchors_json = json.dumps([c.block_id for c in child_nodes])

    child_dicts: list[dict[str, Any]] = [
        {
            "block_id": c.block_id,
            "source_anchors": list(c.source_anchors),
            "summary_intent": c.summary_intent,
            "inputs": list(c.inputs_and_state_reads),
            "mutations": list(c.mutations_and_side_effects),
            "preconditions": list(c.preconditions),
        }
        for c in child_nodes
    ]

    indent: int | None = 2

    def render() -> str:
        serialized = (
            json.dumps(child_dicts, indent=indent)
            if indent is not None
            else json.dumps(child_dicts, separators=(",", ":"))
        )
        return (
            f"Domain Hint: {hint or 'None'}\n"
            f"Target Block ID: {target_block_id}\n"
            f"Level: {level}\n"
            f"Source Anchors: {anchors_json}\n\n"
            f"Previous Batch Summary (context only, a different part of the file): {prev_sum or 'None'}\n"
            f"Forthcoming Sibling Summary (context only, a different part of the file): {forth_sum or 'None'}\n\n"
            f"Active Child Blocks to Synthesize ({len(child_dicts)} blocks):\n"
            f"{serialized}\n"
        )

    def total_tokens(up: str) -> int:
        return estimate_tokens(f"{system_prompt}\n{up}")

    user_prompt = render()

    # 1. Switch to compact JSON serialization if exceeding budget
    if total_tokens(user_prompt) > max_tokens:
        indent = None
        prev_sum = prev_sum[:160]
        forth_sum = forth_sum[:160]
        user_prompt = render()

    # 2. Trim auxiliary lists per child (preconditions -> inputs -> mutations -> excess source_anchors)
    for field_key, keep_cap in (("preconditions", 2), ("inputs", 2), ("mutations", 2), ("source_anchors", 4)):
        if total_tokens(user_prompt) <= max_tokens:
            break
        for cd in child_dicts:
            cd[field_key] = [str(x)[:80] for x in cd[field_key][:keep_cap]]
        user_prompt = render()

    # 3. Drop auxiliary arrays entirely if still over budget
    for field_key in ("preconditions", "inputs", "mutations"):
        if total_tokens(user_prompt) <= max_tokens:
            break
        for cd in child_dicts:
            cd.pop(field_key, None)
        user_prompt = render()

    # 4. Drop sibling summaries and clamp summary_intent proportionally as hard guarantee
    if total_tokens(user_prompt) > max_tokens:
        prev_sum = ""
        forth_sum = ""
        user_prompt = render()

    while total_tokens(user_prompt) > max_tokens:
        longest = max((len(cd["summary_intent"]) for cd in child_dicts), default=0)
        if longest <= 24:
            break
        new_cap = max(24, int(longest * 0.7))
        for cd in child_dicts:
            if len(cd["summary_intent"]) > new_cap:
                cd["summary_intent"] = cd["summary_intent"][: new_cap - 3] + "..."
        user_prompt = render()

    return system_prompt, user_prompt
