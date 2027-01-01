"""Thinking models in agents: thinking is turned off for agent calls to Ollama models, and a model that returns
nothing at all ends the run as failed (not as an empty success)."""
import asyncio
import json

import pytest

from fastapi.testclient import TestClient

from shanidar.coordinator import agents
from shanidar.worker import runners
from tests.test_agent_privacy import env, queued_chat, start_run  # noqa: F401  (env is a fixture)
from tests.test_agents import FakeModel, headers, make_app, wait_for
from tests.test_tools import Ctx, FakeStream

EMPTY = {"choices": [{"message": {"role": "assistant", "content": "  "}}]}


def test_empty_reply_fails_the_run_with_a_reason(tmp_path):
    app = make_app(tmp_path, FakeModel(EMPTY))
    with TestClient(app) as c:
        a = headers(tmp_path)
        run = c.post("/agents", json={"goal": "add 2 and 3", "model": "local/qwen3:4b", "tools": []}, headers=a).json()
        done = wait_for(lambda: (d := c.get(f"/agents/{run['id']}", headers=a).json())["state"] != "running" and d,
                        what="agent to stop")
        assert done["state"] == "failed" and done["error"] == agents.EMPTY_ANSWER
        assert not done["answer"]
        assert "thinking models may need more room" in done["steps"][-1]["content"]


def test_agent_model_jobs_ask_ollama_not_to_think(env):  # noqa: F811
    c, admin, user, worker = env
    alice = user("alice")
    trusted, _ = worker(admin, "platform-pc")
    run = start_run(c, alice, [])
    wait_for(lambda: queued_chat(c, alice), what="the agent's model job")
    leased = c.post("/worker/lease", params={"wait": 0}, headers=trusted).json()
    assert leased["spec"]["think"] is False
    c.post(f"/agents/{run['id']}/cancel", headers=alice)


@pytest.mark.parametrize("model, sent", [("community/qwen3:4b", True), ("local/qwen3:4b", True),
                                         ("qwen3:4b", True), ("openai/gpt-4o-mini", False)])
def test_thinking_off_is_sent_only_to_ollama_routes(monkeypatch, model, sent):
    """Outside providers get the body unchanged: many reject reasoning_effort on non-reasoning models."""
    bodies = []

    class App:
        state = type("S", (), {})()

    async def handler(request, user):
        bodies.append(json.loads(await request.body()))
        return type("R", (), {"status_code": 200, "body": b'{"choices": [{"message": {"content": "x"}}]}'})()

    monkeypatch.setattr(agents, "_gateway_handler", lambda app: handler)
    asyncio.run(agents.call_model(App(), {"id": 1}, model, [], None, asyncio.Event()))
    assert (bodies[0].get("reasoning_effort") == "none") is sent


def test_ollama_gets_think_false_and_falls_back_when_the_flag_is_rejected(monkeypatch):
    sent = []
    ok = [json.dumps({"message": {"role": "assistant", "content": "hi"}}),
          json.dumps({"message": {"content": ""}, "done": True, "eval_count": 1, "prompt_eval_count": 1})]

    def stream(*a, **kw):
        sent.append(kw["json"])
        if "think" in kw["json"]:
            return FakeStream(400, ['{"error": "\\"old:1b\\" does not support thinking"}'])
        return FakeStream(200, ok)

    monkeypatch.setattr(runners, "open_stream", stream)
    res = runners.run_chat_ollama({"model": "old:1b", "messages": [], "think": False}, Ctx())
    assert res["message"]["content"] == "hi"
    assert sent[0]["think"] is False and "think" not in sent[1]   # tried with the flag, then once without


def test_no_think_flag_when_the_job_does_not_ask(monkeypatch):
    sent = []
    ok = [json.dumps({"message": {"content": ""}, "done": True, "eval_count": 1, "prompt_eval_count": 1})]
    monkeypatch.setattr(runners, "open_stream", lambda *a, **kw: sent.append(kw["json"]) or FakeStream(200, ok))
    runners.run_chat_ollama({"model": "m", "messages": []}, Ctx())
    assert "think" not in sent[0]
