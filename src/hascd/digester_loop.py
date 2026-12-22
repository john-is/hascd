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
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from hascd.ast_slicer import SlicePacket, estimate_tokens
from hascd.storage_db import STATIC_ONLY_GENERATOR_IDENTITY, DigestNode

DEFAULT_OPENAI_URL = "http://localhost:8080/v1/chat/completions"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1/chat/completions"
DEFAULT_LLM_MODEL = "local-12b"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"

# Bump whenever the user-prompt layout or token-gate trimming logic changes in a way that alters LLM output.
# (System prompt text is hashed automatically into the generator fingerprint.)
# tests/test_regression_digest_versions_golden.py fails until this is bumped after such a change.
PROMPT_FORMAT_VERSION = "6"  # 6: L1 prompt lists the deciding values; lacks_specifics flagged, not retried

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


class InvalidReplyError(RuntimeError):
    """The model answered every attempt, but never with JSON that matches the schema."""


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


@dataclass
class LLMUsage:
    """What LLM calls cost: requests sent (validation retries included), tokens in and out, wall-clock seconds."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0

    def add(self, prompt_tokens: int, completion_tokens: int, seconds: float) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.seconds += seconds

    def minus(self, earlier: LLMUsage) -> LLMUsage:
        return LLMUsage(
            self.calls - earlier.calls,
            self.prompt_tokens - earlier.prompt_tokens,
            self.completion_tokens - earlier.completion_tokens,
            self.seconds - earlier.seconds,
        )

    def as_dict(self) -> dict[str, Any]:
        return {**asdict(self), "seconds": round(self.seconds, 1)}


# Kinds of LLM call that usage is reported for.
USAGE_KINDS = ("draft", "review")


def usage_snapshot(llm_client: object) -> dict[str, LLMUsage]:
    """A copy of a client's usage per kind of call (empty for clients that do not record usage)."""
    usage = getattr(llm_client, "usage", None)
    if not isinstance(usage, dict):
        return {}
    return {k: LLMUsage(**asdict(v)) for k, v in usage.items()}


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
        self.usage: dict[str, LLMUsage] = {k: LLMUsage() for k in USAGE_KINDS}

    @property
    def cache_identity(self) -> str:
        # The endpoint is included because some servers (e.g. llama.cpp) ignore the model name.
        return f"openai-compatible|{self.base_url}|{self.model_name}"

    def generate_digest_node(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[Any] = DigestNode,
    ) -> Any:
        """Send one chat and validate the reply against schema; usage is recorded per kind of call."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        usage = self.usage["review" if system_prompt == SYSTEM_PROMPT_REVIEW else "draft"]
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
        invalid_reply = False
        for attempt in range(self.max_attempts):
            payload = {
                "model": self.model_name,
                "messages": messages,
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
                "max_tokens": 1200,
                # Thinking uses up max_tokens before the JSON is complete. Only sent to Ollama: others may reject it.
                **({"reasoning_effort": "none"} if ":11434" in self.base_url else {}),
            }
            req = urllib.request.Request(
                self.base_url,
                data=json.dumps(payload).encode("utf-8"),
                headers=headers,
                method="POST",
            )

            content_str = ""
            started = time.monotonic()
            try:
                with opener.open(req, timeout=self.timeout) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))
                    content_str = resp_data["choices"][0]["message"]["content"] or ""
                    tokens = resp_data.get("usage") or {}
                    usage.add(
                        int(tokens.get("prompt_tokens") or 0),
                        int(tokens.get("completion_tokens") or 0),
                        time.monotonic() - started,
                    )
            # OSError covers urllib's HTTPError/URLError and TimeoutError.
            except (OSError, KeyError, json.JSONDecodeError) as net_err:
                last_err = net_err
                invalid_reply = False
                # Transient network/HTTP error: do NOT pollute messages with consecutive user turns
                if attempt + 1 < self.max_attempts and self.retry_backoff > 0:
                    time.sleep(self.retry_backoff * (2 ** attempt))
                continue

            try:
                json_str = extract_json_payload(content_str)
                return schema.model_validate_json(json_str)
            except (ValidationError, ValueError) as val_err:  # ValueError includes json.JSONDecodeError
                last_err = val_err
                invalid_reply = True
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

        failure = InvalidReplyError if invalid_reply else RuntimeError
        raise failure(f"Failed to obtain valid {schema.__name__} from LLM after {self.max_attempts} attempts: {last_err}")


# ==============================================================================
# Prompt Construction & Strict Token Gate Enforcement (L1 and L2+)
# ==============================================================================

# Lines of the next block shown after the active block. Enough to show how a split statement continues;
# more invites the model to describe code that is not in the active block.
PEEK_MAX_LINES = 4

# Prompts are kept short (about 200 tokens each): small local models follow a few plain rules better than a
# long list. Each user prompt also ends with a one-line task, right after the code it refers to.

_JSON_SHAPE = """{{"block_id": "{block_id}", "level": {level}, "source_anchors": [{anchors}],
 "preconditions": [], "inputs_and_state_reads": [], "mutations_and_side_effects": [],
 "cross_references": [], "summary_intent": ""}}"""

_LIST_RULE_L1 = """- List items are exact names or short code-like phrases, e.g. "$_POST['total']",
  "UPDATE orders SET status = 'PAID'", "send_invoice()". Use [] when there is nothing; never filler like
  "none" or vague labels like "user data"."""

_LIST_RULE_HIGHER = """- Lists: the most important exact items from the blocks (names, keys, endpoints, values), at most
  8 each. Never vague labels like "user data" or "session variables"; use [] when there is nothing."""

SYSTEM_PROMPT_L1 = f"""You summarize one block of source code for a code index. Reply with one flat JSON object:
{_JSON_SHAPE.format(block_id="...", level=1, anchors='"L<start>-L<end>"')}
- summary_intent: 1-2 sentences on what the block does, naming the values that decide its behavior
  (amounts, rates, limits, keys, statuses, endpoints).
- preconditions: conditions that must hold to reach the block. inputs_and_state_reads: what it reads.
  mutations_and_side_effects: what it writes, outputs or returns. cross_references: what it calls.
{_LIST_RULE_L1}
- Describe only the code between ACTIVE BLOCK START and ACTIVE BLOCK END. Everything else is context."""

SYSTEM_PROMPT_L2_PLUS = f"""You summarize one part of a source file from the summaries of its blocks. Reply with one flat JSON object:
{_JSON_SHAPE.format(block_id="...", level="<level>", anchors='"<child block IDs>"')}
- summary_intent: 1-2 sentences on the one job the blocks do together (level 2: the workflow; level 3 and
  up: the responsibility of this part of the file), with its key rules and values. Do not go block by block.
  Bad: "Reads the cart total, applies a discount, and writes the invoice row."
  Good: "Checks out a cart, granting a 10% discount on orders above 100 EUR."
{_LIST_RULE_HIGHER}
- The previous and forthcoming summaries describe other parts of the file: do not describe them."""

SYSTEM_PROMPT_ROOT = f"""You state the responsibility of a whole source file from the summaries of its top-level parts. Reply with
one flat JSON object:
{_JSON_SHAPE.format(block_id="...", level="<level>", anchors='"<child block IDs>"')}
- summary_intent: 1-2 sentences naming the one responsibility the file has in its system, plus at most the
  one or two rules that matter most. Do not list the parts.
  Bad: "Validates the cart, charges the card, and emails the receipt."
  Good: "Implements the web shop's checkout, turning a cart into a paid, confirmed order."
{_LIST_RULE_HIGHER}"""

# Plain-language meaning of each summary_defects key, shown to users for nodes whose defect survived the retry.
DEFECT_LABELS = {
    "copies_context": "may describe a neighbouring block",
    "restates_children": "lists or copies its parts instead of summarizing them",
    "echoes_prompt": "repeats the prompt's wording",
    "names_block_id": "looks like template output, not a description",
    "lacks_specifics": "names none of the values that decide the block's behavior",
    "vague_items": "lists vague labels instead of exact names",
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
    "lacks_specifics": "Its summary named none of the values that decide what the code does. Name them.",  # flag only
    "vague_items": (
        "Its lists used vague labels. List exact names, keys, endpoints or values, or leave a list empty."
    ),
}


# ------------------------------------------------------------------------------------------------------------
# Specificity: deterministic checks that a digest names concrete things (no LLM call)
# ------------------------------------------------------------------------------------------------------------

# A number not part of an identifier or a longer number. 0, 1 and 2 are too common (indices, booleans,
# rounding) to say anything about what a block decides.
_NUMBER_RE = re.compile(r"(?<![\w.$])(\d+(?:\.\d+)?)(?![\w.])")
# The same in prose, where a number may carry a currency sign or unit, or end the sentence ("over $50.").
_PROSE_NUMBER_RE = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?!\d|\.\d)")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_TRIVIAL_NUMBERS = {0.0, 1.0, 2.0}
# A short string literal compared against: == 'X', === "X", != 'X', case 'X', in ('X', ...), 'X' == ...
_COMPARED_STRING_RE = re.compile(
    r"""(?:[!=]==?|\bcase\b|\bin\b)\s*[(\[]?\s*(['"])([^'"\n]{1,40})\1|(['"])([^'"\n]{1,40})\3\s*[!=]==?"""
)
MAX_DECIDING_VALUES = 8


def deciding_values(code: str) -> list[str]:
    """Literal values a block's behavior depends on: non-trivial numbers and strings it compares against."""
    found: list[str] = []
    for m in _COMPARED_STRING_RE.finditer(code):
        found.append(m.group(2) or m.group(4))
    for m in _NUMBER_RE.finditer(code):
        if float(m.group(1)) not in _TRIVIAL_NUMBERS:
            found.append(m.group(1))
    return list(dict.fromkeys(v for v in found if v.strip()))[:MAX_DECIDING_VALUES]


def format_values(values: Sequence[str]) -> str:
    """Values for a prompt line: strings quoted; a factor below 1 also as a percentage, since small models
    misread `x * 0.8` as an 80% discount."""
    out: list[str] = []
    for v in values:
        try:
            x = float(v)
        except ValueError:
            out.append(f"'{v}'")
            continue
        if 0 < x < 1:
            out.append(f"{v} (= {round(x * 100, 4):g}%; as a price factor, {round((1 - x) * 100, 4):g}% off)")
        else:
            out.append(v)
    return ", ".join(out)


# Defects only flagged, never retried: a retry rarely fixes them on small models and costs a full draft.
# lacks_specifics: measured on qwen2.5-coder:7b, 5 of 7 retried summaries still named no value.
FLAG_ONLY_DEFECTS = frozenset({"lacks_specifics"})


def _numbers_in(text: str) -> set[float]:
    return {float(m.group(1)) for m in _PROSE_NUMBER_RE.finditer(_THOUSANDS_RE.sub("", text))}


def mentions_value(text: str, value: str) -> bool:
    """True when text names value: the same number (9.9 == 9.90), its percentage for a factor below 1
    (0.8 -> 80% or 20%), or the string itself (case-insensitive)."""
    try:
        number = float(value)
    except ValueError:
        return value.lower() in text.lower()
    numbers = _numbers_in(text)
    if number in numbers:
        return True
    if 0 < number < 1:
        return any(abs(n - round(number * 100, 6)) < 1e-6 or abs(n - round((1 - number) * 100, 6)) < 1e-6 for n in numbers)
    return False


# A list item that names something concrete: code punctuation, digits, quotes, snake_case, camelCase or CONSTANTS.
_CONCRETE_ITEM_RE = re.compile(r"[$_/.()\[\]'\"0-9:<>=]|[a-z][A-Z]|\b[A-Z]{2,}\b")
# "no ..." is filler only about the list itself: "no active session" is a real precondition.
_FILLER_ITEM_RE = re.compile(
    r"^\s*(?:none|n/?a|null|nil|nothing|empty|-+|no\s+(?:\w+\s+)?(?:pre)?(?:conditions?|inputs?|outputs?|reads?|writes?"
    r"|mutations?|effects?|references?|calls?|changes?))\s*\.?\s*$",
    re.IGNORECASE,
)
VAGUE_MIN_ITEMS = 3

DIGEST_LIST_FIELDS = ("preconditions", "inputs_and_state_reads", "mutations_and_side_effects", "cross_references")


def is_vague_item(item: str) -> bool:
    return not _CONCRETE_ITEM_RE.search(item)


def has_vague_items(items: Sequence[str]) -> bool:
    """True when most list items (at least VAGUE_MIN_ITEMS in all) are plain-word labels, not exact names."""
    items = [i for i in items if i.strip()]
    return len(items) >= VAGUE_MIN_ITEMS and sum(map(is_vague_item, items)) * 2 > len(items)


def clean_node(node: DigestNode) -> DigestNode:
    """Drop filler list items ("none", "N/A", ...), blanks and duplicates. Deterministic; costs no LLM call."""
    updates: dict[str, list[str]] = {}
    for field in DIGEST_LIST_FIELDS:
        items = [str(i).strip() for i in getattr(node, field)]
        kept = list(dict.fromkeys(i for i in items if i and not _FILLER_ITEM_RE.match(i)))
        if kept != getattr(node, field):
            updates[field] = kept
    return node.model_copy(update=updates) if updates else node


def node_items(node: DigestNode) -> list[str]:
    return [str(i) for field in DIGEST_LIST_FIELDS for i in getattr(node, field)]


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
    items: Sequence[str] = (),
    values: Sequence[str] = (),
) -> list[str]:
    """Return the RETRY_NOTES keys of every defect found in a generated summary (empty list: no defects).

    context: summaries of neighbouring blocks shown to the model; children: summaries the parent was built from;
    source_text: what the summary describes (code at L1, child summaries above), so wording or block IDs that
    genuinely occur there are not mistaken for prompt echoes or template output. items: the digest's list items
    (checked for vague labels); values: the block's deciding values, of which the summary must name one.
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
    if values and not any(mentions_value(summary, v) for v in values):
        defects.append("lacks_specifics")
    if has_vague_items(items):
        defects.append("vague_items")
    return defects


def retry_note(defects: list[str]) -> str:
    """Correction appended to the user prompt of the single retry after a defective summary."""
    lines = "\n".join(f"- {RETRY_NOTES[d]}" for d in defects)
    return f"\n\nYour previous answer for this block was rejected:\n{lines}\n"


# ==============================================================================
# Review pass (on by default; --skip-llm-review): a separate call critiques each digest and improves it
# ==============================================================================
# The draft checks above catch digests that copy, echo or stay vague; they cannot tell whether a digest is
# TRUE. Seen in a qwen2.5-coder:7b digest: code multiplying a price by 0.8 summarized as an "80% discount".
# The review is a separate request in which the model plays a senior analyst reviewing a GENERATED summary
# against the code (L1) or the child summaries (L2+). Measured on qwen2.5-coder:7b: as a follow-up turn in
# the draft's own conversation the model approved every draft; reviewing "a generated summary" it corrects.
# Reading the prompt is cheap (about 500 tokens/s on an M1, against about 10 tokens/s written), so the
# review sends the whole checklist and the source, and the reply holds only the fields that change.

# Bump whenever SYSTEM_PROMPT_REVIEW's user-prompt layout changes (the system prompt itself is hashed into the
# generator fingerprint of reviewed digests).
REVIEW_FORMAT_VERSION = "6"  # 6: long scopes are shortened; 5: standalone critical review; REVIEW / CODE BLOCK sections; changed fields only

# Fields the review may change. Identity fields (block_id, level, source_anchors) are set by the pipeline.
REVIEWABLE_FIELDS = (
    "preconditions",
    "inputs_and_state_reads",
    "mutations_and_side_effects",
    "cross_references",
    "summary_intent",
)

SYSTEM_PROMPT_REVIEW = """You are a senior code analyst. You are tasked with doing a critical review of a generated summary of a
code block and providing an improved summary. Check every field of the summary against the source:
- Correct: every value, name, condition and effect matches the source. Check arithmetic (x * 0.8 takes 20%
  off; it is not an 80% discount), comparisons (> versus >=), negations, and which branch leads to which
  result. Names of functions, tables, keys, statuses and endpoints exactly as in the source.
- Complete: the conditions, inputs, state reads, mutations, effects, references and deciding values the
  source shows are present. summary_intent names the values that decide the behavior.
- Specific: no vague or generic entries ("handles data", "various operations"), no filler, no duplicates,
  nothing about code outside the source.
Reply with one flat JSON object: "issues" lists each problem found, followed by only the fields you
correct, each with its complete improved value (a list, or a string for summary_intent). Fields you may
change: preconditions, inputs_and_state_reads, mutations_and_side_effects, cross_references, summary_intent.
Example: {"issues": ["0.8 is a 20% discount, not 80%"], "summary_intent": "..."}
If the summary has no problems, reply: {"issues": []}"""

REVIEW_TASK = (
    "Task: critically review the summary between REVIEW START and REVIEW END against the {label}, and reply "
    "with the JSON object described."
)


class ReviewPatch(BaseModel):
    """The review reply: problems found in the draft, and the corrected value of each field that changes."""

    issues: list[str] = Field(default_factory=list, description="Problems found in the draft")
    preconditions: list[str] | None = None
    inputs_and_state_reads: list[str] | None = None
    mutations_and_side_effects: list[str] | None = None
    cross_references: list[str] | None = None
    summary_intent: str | None = None

    def changed_fields(self) -> dict[str, Any]:
        """The fields the reviewer replaced (present and not empty for summary_intent)."""
        changes = {f: getattr(self, f) for f in REVIEWABLE_FIELDS if getattr(self, f) is not None}
        if not (changes.get("summary_intent") or "").strip():
            changes.pop("summary_intent", None)
        if not any(i.strip() for i in self.issues):
            # Small models approve a draft by returning the whole object with empty lists: that erases nothing.
            changes = {f: v for f, v in changes.items() if v}
        return changes

    def apply_to(self, draft: DigestNode) -> DigestNode:
        return draft.model_copy(update=self.changed_fields())


def _review_fields(draft: DigestNode) -> str:
    # summary_intent first: it matters most, and small models attend best to what they read first and last.
    fields = {f: getattr(draft, f) for f in ("summary_intent", *REVIEWABLE_FIELDS[:-1])}
    return json.dumps(fields, indent=1, ensure_ascii=False)


def build_review_prompt(
    draft: DigestNode,
    *,
    source_label: str,
    source: str,
    scope: str = "",
    values: Sequence[str] = (),
    max_tokens: int = 3000,
) -> tuple[str, str]:
    """The review request: the draft between REVIEW START/END, then its source between <label> START/END.

    source_label: "CODE BLOCK" at Level 1, "CHILD BLOCK SUMMARIES" above. scope: the enclosing scopes of the
    code (its spine), shown as context. The task is restated last. The source is shortened in the middle when
    the prompt would exceed max_tokens.
    """
    review = _review_fields(draft)
    # Deeply nested code can have more scope text than fits; the innermost scopes, at the end, matter most.
    if len(scope) > max_tokens:  # a quarter of the budget, at 4 characters per token
        scope = "... [outer scopes omitted for length] ...\n" + scope[-max_tokens:]
    values_line = f"Values in this block: {format_values(values)}\n" if values else ""
    scope_section = f"Enclosing scopes (context, not part of the block):\n{scope.strip()}\n\n" if scope.strip() else ""

    def render(body: str) -> str:
        return (
            f"### REVIEW START\n{review}\n### REVIEW END\n\n"
            f"{scope_section}"
            f"### {source_label} START\n{body}\n### {source_label} END\n"
            f"{values_line}\n{REVIEW_TASK.format(label=source_label)}\n"
        )

    user = render(source)
    over = estimate_tokens(f"{SYSTEM_PROMPT_REVIEW}\n{user}") - max_tokens
    if over > 0:
        marker = "\n... [middle of the source omitted for length] ...\n"
        keep = max(80, len(source) - over * 4 - len(marker) - 8)
        head = (keep * 2) // 3
        user = render(source[:head] + marker + source[len(source) - (keep - head) :])
    return SYSTEM_PROMPT_REVIEW, user


def render_children(child_nodes: Sequence[DigestNode]) -> str:
    """Child summaries as the source of a Level 2+ review: one line each, with their main reads and writes."""
    lines = []
    for c in child_nodes:
        extra = []
        if c.inputs_and_state_reads:
            extra.append("reads: " + ", ".join(c.inputs_and_state_reads[:6]))
        if c.mutations_and_side_effects:
            extra.append("writes: " + ", ".join(c.mutations_and_side_effects[:6]))
        tail = f" ({'; '.join(extra)})" if extra else ""
        lines.append(f"- {c.block_id} [{', '.join(c.source_anchors)}]: {c.summary_intent}{tail}")
    return "\n".join(lines)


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
    values: Sequence[str] = (),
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
        f"{prev_section}\n\n"
        + (f"Values in this block: {format_values(values)}\n" if values else "")
        + f"Task: summarize only {block_id} (lines L{line_start}-L{line_end}) as the JSON object described.\n"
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
    # Listed in the prompt (cheap to read) so the model names them without a retry (expensive to write).
    values = deciding_values(packet.raw_code)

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
            values=values,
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
            values=values,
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
    task = (
        "Task: state the responsibility of the whole file as the JSON object described."
        if is_root
        else f"Task: summarize what the {len(child_dicts)} Active Child Blocks do together as {target_block_id}."
    )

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
            f"{serialized}\n\n"
            f"{task}\n"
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
