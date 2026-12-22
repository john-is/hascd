# Copyright 2026 john-is <upmanis@hotmail.com>
# SPDX-License-Identifier: Apache-2.0
"""Regression Suite: the review pass (on by default; --skip-llm-review turns it off).

The draft checks catch digests that copy, echo or stay vague, but not digests that are wrong. Seen in a
qwen2.5-coder:7b digest: code multiplying a price by 0.8 summarized as an "80% discount". The review is a
separate request: a senior analyst critically reviews the generated summary (between REVIEW START and END)
against the code (CODE BLOCK) or the child summaries (CHILD BLOCK SUMMARIES), and replies with only the fields
it improves, so a correct draft costs a reply of a few tokens. (As a follow-up turn in the draft's own
conversation, the model approved all 12 drafts of a benchmark; reviewing "a generated summary" it corrects.)
"""

from __future__ import annotations

import hashlib
import http.server
import json
import re
import shutil
import threading
from pathlib import Path
from typing import Any

import pytest

from hascd.ast_slicer import estimate_tokens
from hascd.digester_loop import (
    SYSTEM_PROMPT_REVIEW,
    MockLLMClient,
    OpenAILLMClient,
    ReviewPatch,
    build_review_prompt,
    deciding_values,
)
from hascd.incremental_sync import (
    compute_generator_fingerprint,
    run_pipeline_with_incremental_cache,
)
from hascd.main import main
from hascd.storage_db import DigestDatabase, DigestNode

FIXTURE = Path(__file__).parent / "fixtures" / "legacy_order_spaghetti.php"


def _tag(block_id: str) -> str:
    return hashlib.sha256(block_id.encode()).hexdigest()[:32]  # unique per block, so no summary looks copied


def _active_value(user_prompt: str) -> str:
    """One deciding value of the active code block ("" above Level 1), so fake summaries name one."""
    m = re.search(r">>> ACTIVE BLOCK START[^\n]*\n(.*?)\n// >>> ACTIVE BLOCK END", user_prompt, re.DOTALL)
    values = deciding_values(m.group(1)) if m else []
    return f" (value {values[0]})" if values else ""


def _reviewed_summary(user_prompt: str) -> str:
    review = user_prompt.split("### REVIEW START", 1)[1].split("### REVIEW END", 1)[0]
    return json.loads(review)["summary_intent"]


class _ReviewingModel(MockLLMClient):
    """Drafts state a wrong discount and a vague effect; reviews fix them, or misbehave as configured."""

    templated_summaries = False

    def __init__(self, review_mode: str = "correct", defective_first_draft: bool = False) -> None:
        super().__init__()
        self.review_mode = review_mode  # correct | confirm | partial | echo | blank
        self.defective_first_draft = defective_first_draft
        self.calls: list[dict[str, Any]] = []

    def generate_digest_node(self, system_prompt: str, user_prompt: str, schema: type[Any] = DigestNode) -> Any:
        self.call_count += 1
        self.calls.append({"system": system_prompt, "user": user_prompt, "schema": schema})
        if system_prompt != SYSTEM_PROMPT_REVIEW:
            block_id = re.search(r"Target Block ID: (\S+)", user_prompt).group(1)  # type: ignore[union-attr]
            level = int(re.search(r"Level: (\d+)", user_prompt).group(1))  # type: ignore[union-attr]
            n = _tag(block_id) + _active_value(user_prompt)
            retried = "Your previous answer for this block was rejected" in user_prompt
            summary = f"Draft rule {n} grants an 85% discount."
            if self.defective_first_draft and not retried:
                summary = f"Draft rule {n} copies block L9_B999."  # a block ID absent from the source: defect
            return schema(
                block_id=block_id,
                level=level,
                source_anchors=[block_id],
                preconditions=[f"draft precondition {n}"],
                inputs_and_state_reads=[f"draft input {n}"],
                mutations_and_side_effects=["handles data"],
                cross_references=[f"draft_ref_{n}"],
                summary_intent=summary,
            )
        assert schema is ReviewPatch
        n = re.search(r"Draft rule (.*?) (?:grants|copies)", _reviewed_summary(user_prompt)).group(1)  # type: ignore[union-attr]
        if self.review_mode == "confirm":
            return ReviewPatch()
        if self.review_mode == "echo":
            return ReviewPatch(issues=["x"], summary_intent=SYSTEM_PROMPT_REVIEW.splitlines()[0])
        if self.review_mode == "blank":
            return ReviewPatch(issues=["nothing concrete"], summary_intent="  ")
        if self.review_mode == "partial":
            return ReviewPatch(issues=["vague effect"], mutations_and_side_effects=[f"writes row {n}"])
        return ReviewPatch(
            issues=["0.15 is a 15% discount, not 85%", "'handles data' is vague"],
            mutations_and_side_effects=[f"writes row {n}"],
            summary_intent=f"Reviewed rule {n} grants a 15% discount.",
        )

    def review_calls(self) -> list[dict[str, Any]]:
        return [c for c in self.calls if c["system"] == SYSTEM_PROMPT_REVIEW]


def _run(
    tmp_path: Path, model: MockLLMClient, *, review: bool | None = None, max_prompt_tokens: int = 3000
) -> tuple[dict, list[dict]]:
    """Digest the fixture; review=None leaves the pipeline's default (review on)."""
    src = tmp_path / "orders.php"
    if not src.exists():
        shutil.copy(FIXTURE, src)
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    kwargs = {} if review is None else {"review": review}
    try:
        res = run_pipeline_with_incremental_cache(
            str(src), db, model, max_active_tokens=120, max_prompt_tokens=max_prompt_tokens, **kwargs
        )
        return res, [dict(n) for n in db.get_all_nodes(res["snapshot_id"])]
    finally:
        db.close()


def test_review_is_on_by_default_and_applies_the_changed_fields(tmp_path: Path) -> None:
    model = _ReviewingModel()
    res, nodes = _run(tmp_path, model)
    generated = res["l1_misses"] + res["higher_misses"]
    assert res["summary_reviews"] == res["summary_corrections"] == generated == len(model.review_calls())
    assert model.call_count == 2 * generated
    for n in nodes:
        assert n["summary_intent"].startswith("Reviewed rule")
        assert json.loads(n["mutations_effects_json"])[0].startswith("writes row")
        # Fields the reviewer did not return keep the draft's value.
        assert json.loads(n["preconditions_json"])[0].startswith("draft precondition")
        assert json.loads(n["cross_refs_json"])[0].startswith("draft_ref_")


def test_review_prompt_shows_the_summary_then_its_source_then_the_task(tmp_path: Path) -> None:
    model = _ReviewingModel()
    _run(tmp_path, model)
    l1 = [c["user"] for c in model.review_calls() if "### CODE BLOCK START" in c["user"]]
    higher = [c["user"] for c in model.review_calls() if "### CHILD BLOCK SUMMARIES START" in c["user"]]
    assert l1 and higher and len(l1) + len(higher) == len(model.review_calls())
    for user in l1 + higher:
        assert user.index("### REVIEW START") < user.index("### REVIEW END") < user.index(" START\n", user.index("### REVIEW END"))
        assert _reviewed_summary(user).startswith("Draft rule")
        assert user.rstrip().endswith("and reply with the JSON object described.")
        # A separate request: no draft prompt, no neighbouring summaries.
        assert "Previous Block Summaries" not in user and "Target Block ID" not in user
    for user in l1:
        assert "against the CODE BLOCK" in user
        code = user.split("### CODE BLOCK START\n", 1)[1].split("\n### CODE BLOCK END", 1)[0]
        assert code.strip() and code.strip() in FIXTURE.read_text()
    assert sum("This block is the whole file." in u for u in higher) == 1


@pytest.mark.parametrize("budget", [3000, 1200, 700])
def test_review_prompts_stay_within_the_token_budget(tmp_path: Path, budget: int) -> None:
    model = _ReviewingModel()
    _run(tmp_path, model, max_prompt_tokens=budget)
    assert model.review_calls()
    for c in model.review_calls():
        assert estimate_tokens(f"{c['system']}\n{c['user']}") <= budget


def test_an_oversized_source_is_shortened_in_the_middle() -> None:
    draft = DigestNode(block_id="L1_B001", level=1, source_anchors=["L1-L900"], summary_intent="Draft.")
    code = "\n".join(f"$total_{i} = $base * 0.{i % 9 + 1};" for i in range(900))
    system, user = build_review_prompt(draft, source_label="CODE BLOCK", source=code, max_tokens=1500)
    assert estimate_tokens(f"{system}\n{user}") <= 1500
    assert "[middle of the source omitted for length]" in user
    assert "$total_0 = " in user and "$total_899 = " in user


def test_a_retried_draft_is_the_one_reviewed(tmp_path: Path) -> None:
    model = _ReviewingModel(defective_first_draft=True)
    res, nodes = _run(tmp_path, model)
    assert res["summary_retries"] == res["summary_reviews"] > 0
    assert all("L9_B999" not in _reviewed_summary(c["user"]) for c in model.review_calls())
    assert all(n["summary_intent"].startswith("Reviewed rule") for n in nodes)


def test_skipping_the_review_makes_no_review_call(tmp_path: Path) -> None:
    model = _ReviewingModel()
    res, nodes = _run(tmp_path, model, review=False)
    assert model.review_calls() == []
    assert res["summary_reviews"] == res["summary_corrections"] == 0
    assert all(n["summary_intent"].startswith("Draft rule") for n in nodes)


def test_a_confirmed_draft_counts_as_reviewed_but_not_corrected(tmp_path: Path) -> None:
    res, nodes = _run(tmp_path, _ReviewingModel("confirm"))
    assert res["summary_reviews"] > 0 and res["summary_corrections"] == 0
    assert all(n["summary_intent"].startswith("Draft rule") for n in nodes)


def test_only_the_returned_fields_change(tmp_path: Path) -> None:
    res, nodes = _run(tmp_path, _ReviewingModel("partial"))
    assert res["summary_corrections"] == res["summary_reviews"] > 0
    for n in nodes:
        assert n["summary_intent"].startswith("Draft rule")
        assert json.loads(n["mutations_effects_json"])[0].startswith("writes row")


@pytest.mark.parametrize("mode", ["echo", "blank"])
def test_a_worse_or_empty_revision_is_rejected(tmp_path: Path, mode: str) -> None:
    res, nodes = _run(tmp_path, _ReviewingModel(mode))
    assert res["summary_reviews"] > 0 and res["summary_corrections"] == 0
    assert all(n["summary_intent"].startswith("Draft rule") for n in nodes)
    assert all(not n["quality_flags"] for n in nodes)


def test_review_patch_ignores_identity_fields_and_blank_summaries() -> None:
    draft = DigestNode(block_id="L1_B001", level=1, source_anchors=["L1-L9"], summary_intent="Draft.")
    patch = ReviewPatch.model_validate_json(
        '{"issues": ["a"], "block_id": "L9_B9", "level": 7, "summary_intent": "", "cross_references": ["f()"]}'
    )
    assert patch.changed_fields() == {"cross_references": ["f()"]}
    revised = patch.apply_to(draft)
    assert (revised.block_id, revised.level, revised.summary_intent) == ("L1_B001", 1, "Draft.")
    assert revised.cross_references == ["f()"]
    assert ReviewPatch.model_validate_json('{"issues": []}').changed_fields() == {}


def test_review_gets_its_own_cache_and_leaves_unreviewed_fingerprints_unchanged(tmp_path: Path) -> None:
    client = _ReviewingModel()
    plain = compute_generator_fingerprint(client, "php", "", 900, 3000)
    assert compute_generator_fingerprint(client, "php", "", 900, 3000, review=False) == plain
    assert compute_generator_fingerprint(client, "php", "", 900, 3000, review=True) != plain

    first, _ = _run(tmp_path, _ReviewingModel(), review=False)
    reviewed, _ = _run(tmp_path, _ReviewingModel(), review=True)
    assert reviewed["snapshot_id"] != first["snapshot_id"]
    assert reviewed["l1_misses"] > 0
    model = _ReviewingModel()
    again, _ = _run(tmp_path, model, review=True)
    assert again["snapshot_id"] == reviewed["snapshot_id"]
    assert model.call_count == 0


def test_template_clients_are_never_reviewed(tmp_path: Path) -> None:
    model = MockLLMClient()
    res, _ = _run(tmp_path, model)
    assert res["summary_reviews"] == 0
    assert all(h["system_prompt"] != SYSTEM_PROMPT_REVIEW for h in model.history)


def test_cli_reviews_by_default_and_skip_llm_review_turns_it_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import hascd.main as hascd_main

    seen: list[bool] = []
    real = hascd_main.run_pipeline_with_incremental_cache

    def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
        seen.append(kwargs["review"])
        return real(*args, **kwargs)

    monkeypatch.setattr(hascd_main, "run_pipeline_with_incremental_cache", spy)
    src = tmp_path / "orders.php"
    shutil.copy(FIXTURE, src)
    db = str(tmp_path / "cli.sqlite")
    assert main(["digest", str(src), "--mock-llm", "--no-embed", "--db", db]) == 0
    assert main(["digest", str(src), "--mock-llm", "--no-embed", "--skip-llm-review", "--db", db]) == 0
    assert seen == [True, False]


def test_openai_client_records_usage_per_kind_of_call() -> None:
    requests: list[dict[str, Any]] = []
    replies = [
        ('{"block_id": "L1_B001", "level": 1, "source_anchors": ["L1-L2"], "summary_intent": "Draft."}', 900, 60),
        ('{"issues": []}', 640, 5),
    ]

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
            requests.append(body)
            content, prompt_tokens, completion_tokens = replies.pop(0)
            envelope = {
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens},
            }
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(envelope).encode("utf-8"))

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        client = OpenAILLMClient(base_url=f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions", timeout=5)
        draft = client.generate_digest_node("sys", "user")
        _, review_user = build_review_prompt(draft, source_label="CODE BLOCK", source="$a = 1;")
        patch = client.generate_digest_node(SYSTEM_PROMPT_REVIEW, review_user, ReviewPatch)
    finally:
        server.shutdown()
        server.server_close()

    assert patch.issues == [] and patch.changed_fields() == {}
    assert [m["role"] for m in requests[1]["messages"]] == ["system", "user"]
    draft_use, review_use = client.usage["draft"], client.usage["review"]
    assert (draft_use.calls, draft_use.prompt_tokens, draft_use.completion_tokens) == (1, 900, 60)
    assert (review_use.calls, review_use.prompt_tokens, review_use.completion_tokens) == (1, 640, 5)
