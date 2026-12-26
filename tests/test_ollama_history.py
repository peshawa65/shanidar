"""Ollama's templates for some models hide a tool call that comes with text (found 2026-12-26)."""
import json

import pytest

from shanidar.worker import runners

QWEN25 = "{{ else if eq .Role \"assistant\" }}<|im_start|>assistant\n{{ if .Content }}{{ .Content }}\n{{- else if .ToolCalls }}<tool_call>"
QWEN3 = "{{ if .Content }}{{ .Content }}{{ end }}\n{{- if .ToolCalls }}\n{{- range .ToolCalls }}"
CALL = {"function": {"name": "read_file", "arguments": {"path": "a.py"}}}
HISTORY = [{"role": "user", "content": "fix it"}, {"role": "assistant", "content": "Let me read it.", "tool_calls": [CALL]}, {"role": "tool", "content": "x = 1", "tool_name": "read_file"},
           {"role": "assistant", "content": "", "tool_calls": [CALL]}, {"role": "tool", "content": "x = 1", "tool_name": "read_file"}]


@pytest.fixture
def ollama(monkeypatch):
    sent = {}

    class Show:
        def __init__(self, template):
            self.template = template

        def json(self):
            return {"template": self.template}

    class Stream:
        status_code = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def iter_lines(self):
            yield json.dumps({"message": {"content": "ok"}, "done": True})

    def post(url, json=None, timeout=None):
        sent["asked"] = sent.get("asked", 0) + 1
        if sent.get("down"):
            raise OSError
        return Show({"q25": QWEN25, "q3": QWEN3}[json["model"]])
    monkeypatch.setattr(runners, "_hides", {})
    monkeypatch.setattr(runners.httpx, "post", post)
    monkeypatch.setattr(runners.httpx, "stream", lambda *a, json=None, **kw: sent.update(messages=json["messages"]) or Stream())
    monkeypatch.setattr(runners, "ollama_context", lambda m: 4096)
    return sent


CTX = type("Ctx", (), {"log": lambda *a: None, "stream": lambda *a: None, "should_stop": lambda *a: False})()


def test_a_call_next_to_text_is_written_into_the_text(ollama):
    for _ in range(2):
        runners.run_chat_ollama({"model": "q25", "messages": HISTORY}, CTX)
    said = ollama["messages"][1]
    assert said["content"] == 'Let me read it.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.py"}}\n</tool_call>' and "tool_calls" not in said
    assert ollama["messages"][3] == HISTORY[3] and ollama["messages"][2] == HISTORY[2]            # a call without text is shown by the template itself
    assert HISTORY[1]["tool_calls"] == [CALL] and ollama["asked"] == 1                              # nothing changed for the caller; the template is asked for once


def test_other_models_get_the_history_as_it_is(ollama):
    runners.run_chat_ollama({"model": "q3", "messages": HISTORY}, CTX)
    assert ollama["messages"] == HISTORY
    ollama["asked"] = 0
    runners.run_chat_ollama({"model": "q25", "messages": HISTORY[:1]}, CTX)                          # no such step: nobody is asked
    assert ollama["asked"] == 0


def test_without_an_answer_nothing_is_assumed(ollama):
    ollama["down"] = True
    runners.run_chat_ollama({"model": "q25", "messages": HISTORY}, CTX)
    assert ollama["messages"] == HISTORY and runners._hides == {}
