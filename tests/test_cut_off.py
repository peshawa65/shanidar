"""An answer that was cut off says so ("length"), from the engine to the person's program. It used to look like a finished one."""
import json

import httpx
import pytest
from test_messages_api import env, worker_answers  # noqa: F401  (env is a fixture)

from shanidar.runner import chat
from shanidar.worker import runners

ASK = {"model": "local/llama3.1:8b", "messages": [{"role": "user", "content": "hi"}]}
RESULT = {"message": {"role": "assistant", "content": "It was a dark and"}, "eval_count": 5}


@pytest.mark.parametrize("more,openai,anthropic", [({"done_reason": "length"}, "length", "max_tokens"), ({"done_reason": "stop"}, "stop", "end_turn"), ({}, "stop", "end_turn")])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_the_gateway_passes_it_on(env, more, openai, anthropic, stream, path):
    c, key, bearer = env
    t, _ = worker_answers(c, bearer, {**RESULT, **more})
    r = c.post(path, json={**ASK, "max_tokens": 5, "stream": stream}, headers=bearer if "chat" in path else key)
    t.join(10)
    assert r.status_code == 200 and f'"{openai if "chat" in path else anthropic}"' in r.text and "It was a dark" in r.text
    assert more.get("done_reason") == "length" or ('"length"' not in r.text and '"max_tokens"' not in r.text)


def test_a_tool_call_stays_a_tool_call(env):
    c, _, bearer = env
    call = {"function": {"name": "f", "arguments": {}}}
    t, _ = worker_answers(c, bearer, {"message": {"role": "assistant", "content": "", "tool_calls": [call]}, "eval_count": 5, "done_reason": "length"})
    r = c.post("/v1/chat/completions", json=ASK, headers=bearer).json()
    t.join(10)
    assert r["choices"][0]["finish_reason"] == "tool_calls"


class Stream:
    status_code = 200

    def __init__(self, lines):
        self.lines = lines

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_lines(self):
        return iter(self.lines)


@pytest.mark.parametrize("why", ["length", "stop"])
def test_both_engines_report_it(monkeypatch, why):
    ours = [f"data: {json.dumps({'choices': [{'delta': {'content': 'It was'}}]})}", f"data: {json.dumps({'choices': [{'delta': {}, 'finish_reason': why}]})}", "data: [DONE]"]
    monkeypatch.setattr(chat.httpx, "stream", lambda *a, **k: Stream(ours))
    assert (chat.stream_chat("http://x", "m", {"messages": []}, lambda t: None).get("done_reason") == "length") is (why == "length")
    ollama = [json.dumps({"message": {"content": "It was"}}), json.dumps({"done": True, "done_reason": why, "eval_count": 2})]
    monkeypatch.setattr(runners.httpx, "stream", lambda *a, **k: Stream(ollama))
    monkeypatch.setattr(runners.httpx, "get", lambda *a, **k: httpx.Response(200, json={"models": []}))
    ctx = type("Ctx", (), {"log": lambda *a: None, "stream": lambda *a: None, "should_stop": lambda *a: False})()
    assert (runners.run_chat_ollama({"model": "m", "messages": []}, ctx).get("done_reason") == "length") is (why == "length")
