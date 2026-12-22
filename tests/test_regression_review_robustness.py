"""Regression: defects found when reviewing the summary review pass and JSON output before release."""

import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from hascd.ast_slicer import estimate_tokens
from hascd.digester_loop import (
    InvalidReplyError,
    MockLLMClient,
    OpenAILLMClient,
    ReviewPatch,
    build_review_prompt,
    clean_node,
    mentions_value,
)
from hascd.incremental_sync import run_pipeline_with_incremental_cache
from hascd.main import main
from hascd.storage_db import DigestDatabase, DigestNode


def _node(**fields: object) -> DigestNode:
    return DigestNode(**{"block_id": "L1_B001", "level": 1, "source_anchors": ["L1-L2"], "summary_intent": "S.", **fields})


class _BrokenReviewer(MockLLMClient):
    templated_summaries = False

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def generate_digest_node(self, system_prompt, user_prompt, schema=DigestNode):  # type: ignore[no-untyped-def]
        if schema is ReviewPatch:
            raise self.error
        return super().generate_digest_node(system_prompt, user_prompt)


def _digest(tmp_path: Path, error: Exception) -> dict:
    src = tmp_path / "a.py"
    src.write_text("def f(x):\n    return x * 50\n")
    db = DigestDatabase(str(tmp_path / "d.sqlite"))
    try:
        return run_pipeline_with_incremental_cache(str(src), db, _BrokenReviewer(error))
    finally:
        db.close()


def test_an_invalid_review_reply_keeps_the_draft(tmp_path: Path) -> None:
    res = _digest(tmp_path, InvalidReplyError("not JSON"))
    assert res["root_summary"] and res["l1_misses"] == 1
    assert res["summary_reviews"] == res["summary_corrections"] == 0


def test_a_lost_server_during_review_still_fails_so_a_rerun_resumes(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="server down"):
        _digest(tmp_path, RuntimeError("server down"))


@pytest.mark.parametrize("reachable", [True, False])
def test_the_client_tells_invalid_replies_from_a_lost_server(monkeypatch: pytest.MonkeyPatch, reachable: bool) -> None:
    import io

    def fake_open(self, req, data=None, timeout=None):  # type: ignore[no-untyped-def]
        if not reachable:
            raise urllib.error.URLError("refused")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "not JSON"}}]}).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    client = OpenAILLMClient(base_url="http://127.0.0.1:9/v1", model_name="m", retry_backoff=0)
    with pytest.raises(RuntimeError) as caught:
        client.generate_digest_node("s", "u")
    assert isinstance(caught.value, InvalidReplyError) == reachable


def test_approval_with_empty_lists_erases_nothing() -> None:
    draft = _node(inputs_and_state_reads=["$_POST['x']"], cross_references=["f()"])
    empty = {"preconditions": [], "inputs_and_state_reads": [], "cross_references": [], "summary_intent": ""}
    assert ReviewPatch(issues=[], **empty).apply_to(draft) == draft
    # With a stated problem, emptying a list is a real correction.
    assert ReviewPatch(issues=["f() is not called"], cross_references=[]).apply_to(draft).cross_references == []


@pytest.mark.parametrize("text", ["Free above 50.", "Free over $50", "Waits 50ms", "Takes 50% off", "50, then stops"])
def test_numbers_in_prose_are_recognised(text: str) -> None:
    assert mentions_value(text, "50")


def test_other_numbers_are_not_mistaken_for_the_value() -> None:
    assert not any(mentions_value(t, "50") for t in ("over 500", "at 50.5", "v50", "1.50.2", "over 1,500"))
    assert mentions_value("over 1,500 rows", "1500")


def test_real_conditions_starting_with_no_are_kept() -> None:
    items = ["no active session", "no discount", "No side effects.", "no inputs", "none"]
    assert clean_node(_node(preconditions=items)).preconditions == ["no active session", "no discount"]


def test_a_long_scope_keeps_the_review_within_budget_and_the_code_visible() -> None:
    code = "\n".join(f"total_{i} = {i}" for i in range(500))
    scope = "outermost {\n" + "if (cond) {\n" * 1200 + "innermost {"
    system, user = build_review_prompt(_node(), source_label="CODE BLOCK", source=code, scope=scope)
    assert estimate_tokens(f"{system}\n{user}") <= 3000
    assert "innermost {" in user and "outermost {" not in user
    assert len(user.split("### CODE BLOCK START\n")[1]) > 2000


def test_symbols_of_an_unsupported_file_is_a_json_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "notes.md"
    path.write_text("# hi\n")
    assert main(["symbols", str(path), "--json", "--db", str(tmp_path / "none.sqlite")]) == 1
    assert json.loads(capsys.readouterr().out)["error"]["code"] == "unsupported_language"
