"""Regression: thinking models served by Ollama must not spend the reply budget on reasoning."""

import io
import json
import urllib.request

import pytest

from hascd.digester_loop import DEFAULT_OLLAMA_URL, DEFAULT_OPENAI_URL, OpenAILLMClient


@pytest.mark.parametrize(("url", "effort"), [(DEFAULT_OLLAMA_URL, "none"), (DEFAULT_OPENAI_URL, None)])
def test_thinking_is_turned_off_only_for_ollama(monkeypatch, url, effort):
    sent = []

    def fake_open(self, req, data=None, timeout=None):
        sent.append(json.loads(req.data))
        node = {"block_id": "L1_B001", "level": 1, "source_anchors": ["L1-L2"], "summary_intent": "Adds tax."}
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(node)}}]}).encode())

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    OpenAILLMClient(base_url=url, model_name="any").generate_digest_node("system", "user")
    assert [body.get("reasoning_effort") for body in sent] == [effort]
