"""Talking to llama-server for the worker: job messages (stored in Ollama's format by the coordinator) to
OpenAI's format, and the answer back in the result shape the coordinator already understands."""
import base64
import json
import time

import httpx

from shanidar.runner.engine import auth

OPTIONS = {"num_predict": "max_tokens", "temperature": "temperature", "top_p": "top_p", "top_k": "top_k",
           "stop": "stop", "seed": "seed", "repeat_penalty": "repeat_penalty", "presence_penalty": "presence_penalty",
           "frequency_penalty": "frequency_penalty", "min_p": "min_p"}


class ChatError(Exception):
    """The request itself is wrong for this model (HTTP 4xx): retrying elsewhere won't help."""


def _mime(b64: str) -> str:
    head = base64.b64decode(b64[:24] + "=" * (-len(b64[:24]) % 4), validate=False)[:12]
    if head.startswith(b"\x89PNG"):
        return "image/png"
    if head.startswith(b"\xff\xd8"):
        return "image/jpeg"
    if head.startswith(b"GIF8"):
        return "image/gif"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image/webp"
    return "image/png"


def to_openai(messages: list[dict]) -> list[dict]:
    """Ollama-style messages -> OpenAI. Tool calls get ids (Ollama's format has none) and each tool result is
    matched to the oldest unanswered call with the same name."""
    out, pending = [], []
    for i, m in enumerate(messages):
        role = m.get("role", "user")
        content = m.get("content") or ""
        if m.get("images"):
            parts = ([{"type": "text", "text": content}] if content else []) + [
                {"type": "image_url", "image_url": {"url": f"data:{_mime(b)};base64,{b}"}} for b in m["images"]]
            out.append({"role": role, "content": parts})
            continue
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for j, c in enumerate(m["tool_calls"]):
                fn = c.get("function") or {}
                args = fn.get("arguments", {})
                cid = c.get("id") or f"call_{i}_{j}"
                calls.append({"id": cid, "type": "function", "function": {
                    "name": fn.get("name", ""), "arguments": args if isinstance(args, str) else json.dumps(args)}})
                pending.append((fn.get("name"), cid))
            out.append({"role": "assistant", "content": content or None, "tool_calls": calls})
            continue
        if role == "tool":
            name = m.get("tool_name")
            idx = next((k for k, (n, _) in enumerate(pending) if n == name), 0 if pending else None)
            cid = pending.pop(idx)[1] if idx is not None else m.get("tool_call_id") or f"call_{i}"
            out.append({"role": "tool", "tool_call_id": cid, "content": content})
            continue
        out.append({"role": role, "content": content})
    return out


def _error(r: httpx.Response) -> str:
    try:
        e = r.json().get("error")
        return (e.get("message") if isinstance(e, dict) else str(e)) or r.text[:300]
    except Exception:
        return r.text[:300]


def stream_chat(url: str, model: str, spec: dict, on_text, should_stop=lambda: False, read_timeout: float = 180) -> dict:
    """One streamed chat completion. Returns the coordinator's result shape (as from Ollama)."""
    body = {"model": model, "messages": to_openai(spec.get("messages") or []), "stream": True,
            "stream_options": {"include_usage": True}}
    for k, v in (spec.get("options") or {}).items():
        if k in OPTIONS and v is not None:
            body[OPTIONS[k]] = v
    if spec.get("tools"):
        body["tools"] = spec["tools"]
    if spec.get("think") is False:  # "don't think out loud" (agents): honoured by templates that support it
        body["chat_template_kwargs"] = {"enable_thinking": False}
    text, calls, usage, timings, started, finish = [], {}, {}, {}, time.monotonic(), None
    with httpx.stream("POST", f"{url}/v1/chat/completions", json=body, headers=auth(url),
                      timeout=httpx.Timeout(read_timeout, connect=5)) as r:
        if r.status_code >= 400:
            r.read()
            msg = f"llama-server {r.status_code}: {_error(r)}"
            raise (ChatError if r.status_code < 500 else RuntimeError)(msg)
        for line in r.iter_lines():
            if should_stop():
                raise InterruptedError("stopped")
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("error"):
                raise RuntimeError(str(chunk["error"]))
            usage = chunk.get("usage") or usage
            timings = chunk.get("timings") or timings
            for ch in chunk.get("choices") or []:
                d = ch.get("delta") or {}
                finish = ch.get("finish_reason") or finish
                if d.get("content"):
                    text.append(d["content"])
                    on_text(d["content"])
                for tc in d.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
    tool_calls = []
    for _, c in sorted(calls.items()):
        try:
            args = json.loads(c["arguments"] or "{}")
        except ValueError:
            args = {"input": c["arguments"]}
        tool_calls.append({"function": {"name": c["name"], "arguments": args}})
    out = {"model": model,
           "message": {"role": "assistant", "content": "".join(text), **({"tool_calls": tool_calls} if tool_calls else {})},
           "eval_count": usage.get("completion_tokens", timings.get("predicted_n", 0)),
           "prompt_eval_count": usage.get("prompt_tokens", timings.get("prompt_n", 0)),
           "total_duration_s": round(time.monotonic() - started, 3), "engine": "shanidar"}
    if finish == "length":
        out["done_reason"] = finish                        # the same name as Ollama's
    if timings.get("predicted_per_second"):
        out["tokens_per_s"] = round(timings["predicted_per_second"], 1)
    return out


def embed(url: str, model: str, inputs: list[str], timeout: float = 180) -> dict:
    r = httpx.post(f"{url}/v1/embeddings", json={"model": model, "input": inputs}, headers=auth(url),
                   timeout=httpx.Timeout(timeout, connect=5))
    if r.status_code >= 400:
        raise (ChatError if r.status_code < 500 else RuntimeError)(f"llama-server {r.status_code}: {_error(r)}")
    d = r.json()
    vecs = [e["embedding"] for e in sorted(d.get("data") or [], key=lambda e: e.get("index", 0))]
    return {"embeddings": vecs, "prompt_eval_count": (d.get("usage") or {}).get("prompt_tokens", 0)}
