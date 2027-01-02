"""Model gateway: one OpenAI-compatible API for every model, wherever it runs.

  local/<model>      -> the caller's OWN worker(s) only (their PC). Free, earns no credits.
  community/<model>  -> community workers (bare model names too). Free tier / credits.
  <provider>/<model> -> external provider using the caller's own key. Billed by the provider.

Any tool that speaks the OpenAI API can point at  <coordinator>/v1  with a platform key.
"""
import asyncio
import base64
import json
import struct
import time

import httpx
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from shanidar import config
from shanidar.coordinator import access, anthropic_api, auth, brief, chats, groups, jobs, providers, scheduler, training, waiting, webchat, websearch
from shanidar.coordinator.db import now, row, tx

# Generation options passed through to Ollama on local/community routes (OpenAI name -> Ollama name).
OLLAMA_OPTIONS = {"temperature": "temperature", "top_p": "top_p", "seed": "seed", "stop": "stop",
                  "max_tokens": "num_predict", "max_completion_tokens": "num_predict"}
MODELS_CACHE_S = 600
MAX_EMBED_INPUTS = 256
MAX_EMBED_CHARS = 400_000


class Connect(BaseModel):
    api_key: str = Field(min_length=8, max_length=500)
    base_url: str | None = None


# ---------- fallback routing ----------
# Opt-in only: a request falls back only to models the user listed (per request or as a saved rule).
# Privacy order: your own PC > community workers (volunteers may see the prompt) > an outside provider
# (a third-party company). Falling back to a LESS private route needs explicit allow_less_private.
PRIVACY = {"local": 2, "community": 1, "provider": 0}
PRIVACY_NAME = {"local": "your own PC", "community": "community workers", "provider": "an outside provider"}
RETRYABLE_UPSTREAM = {408, 409, 425, 429, 500, 502, 503, 504, 529}
DEFAULT_FALLBACK_WAIT_S = 20.0
MAX_CHAIN = 5

RULES_SCHEMA = """
CREATE TABLE IF NOT EXISTS fallback_rules (
    user_id INTEGER NOT NULL REFERENCES users(id),
    model TEXT NOT NULL,
    chain TEXT NOT NULL,                    -- json list of model ids, in order
    allow_less_private INTEGER NOT NULL DEFAULT 0,
    wait_s REAL,
    PRIMARY KEY (user_id, model)
);
"""


class Skip:
    """This route can't serve the request right now; try the next model in the fallback chain."""
    def __init__(self, reason: str):
        self.reason = reason


class FallbackRule(BaseModel):
    model: str = Field(min_length=1, max_length=200)
    fallback: list[str] = Field(min_length=1, max_length=MAX_CHAIN - 1)
    allow_less_private: bool = False
    wait_s: float | None = Field(None, ge=1, le=120)


def check_chain(chain: list[str], allow_less_private: bool) -> None:
    first = providers.route(chain[0]).kind
    for mid in chain[1:]:
        kind = providers.route(mid).kind
        if PRIVACY[kind] < PRIVACY[first] and not allow_less_private:
            raise ValueError(
                f"falling back from {chain[0]} to {mid} would send your conversation from {PRIVACY_NAME[first]} "
                f"to {PRIVACY_NAME[kind]}. Set allow_less_private to allow that.")


def fallback_chain(conn, user: dict, model_id: str, body: dict) -> tuple[list[str], float]:
    """[model, fallback1, ...] for this request: the request's own `fallback` list, else the user's saved rule."""
    conn.executescript(RULES_SCHEMA)
    fb, allow, wait_s = body.get("fallback"), bool(body.get("fallback_allow_less_private")), body.get("fallback_wait_s")
    if fb is None:
        rule = conn.execute("SELECT * FROM fallback_rules WHERE user_id = ? AND model = ?",
                            (user["id"], model_id)).fetchone()
        if rule:
            fb, allow, wait_s = json.loads(rule["chain"]), bool(rule["allow_less_private"]), rule["wait_s"]
    if fb is None:
        return [model_id], DEFAULT_FALLBACK_WAIT_S
    if not isinstance(fb, list) or not all(isinstance(m, str) and m for m in fb):
        raise ValueError("fallback must be a list of model ids")
    chain = list(dict.fromkeys([model_id, *fb]))[:MAX_CHAIN]
    check_chain(chain, allow)
    wait = float(wait_s) if wait_s is not None else DEFAULT_FALLBACK_WAIT_S
    return chain, min(max(wait, 1.0), 120.0)


def serving(user_id: int | None, private: bool = False) -> tuple[str, tuple]:
    """SQL condition for workers that would run a model job for this user: online PCs, plus the user's OWN
    PCs that are low on memory or that they are using right now (owner first protects owners from strangers' jobs, never from their own).
    private: only PCs allowed to see private work, i.e. trusted ones or the user's own (as scheduler.feasible)."""
    if user_id is None:
        return ("state = 'online' AND trusted = 1", ()) if private else ("state = 'online'", ())
    cond, args = "(state = 'online' OR (state IN ('low_memory', 'in_use') AND owner_user_id = ?))", (user_id,)
    if private:
        return cond + " AND (trusted = 1 OR owner_user_id = ?)", args + (user_id,)
    return cond, args


def community_has_model(conn, model: str, job_type: str = "chat", user_id: int | None = None,
                        private: bool = False, ignore_rule: bool = False) -> bool:
    """ignore_rule: would it be there if this account could use volunteers' computers? Only to explain a refusal."""
    cond, args = serving(user_id, private)
    may = ignore_rule or access.may_use_volunteers(conn, user_id)
    for r in conn.execute(f"SELECT * FROM workers WHERE {cond}", args):
        caps = json.loads(r["caps"])
        own = user_id is not None and r["owner_user_id"] == user_id
        # the same rule the scheduler applies, so a request is never queued for a PC that may not take it
        if not scheduler.open_to(dict(r), caps, user_id, may)[0]:
            continue
        if job_type in caps.get("job_types", []) and scheduler.can_answer(job_type, model, caps, bool(r["trusted"]), own):
            return True
    return False


def only_volunteers_have(conn, model: str, job_type: str, user_id: int) -> bool:
    """True if this model is there, but only on volunteers' computers that this account may not use."""
    return (not community_has_model(conn, model, job_type, user_id)
            and community_has_model(conn, model, job_type, user_id, ignore_rule=True))


LOW_MEMORY_WARNING = "your PC is low on memory; this may be slow"
# Set by in-process callers (agents) on the ASGI scope to keep a request on trusted PCs; see _run_on_workers.
PRIVATE_SCOPE_KEY = "shanidar_private"


def low_memory_warning(conn, user_id: int, model: str, job_type: str) -> dict:
    """Header for a local/ request when none of the user's PCs that have the model has memory to spare."""
    have = [w for w in conn.execute("SELECT state, caps FROM workers WHERE owner_user_id = ? AND state IN "
                                    "('online', 'low_memory', 'in_use')", (user_id,))
            if job_type in json.loads(w["caps"]).get("job_types", []) and scheduler.has_model(json.loads(w["caps"]), model)]
    return {"X-Shanidar-Warning": LOW_MEMORY_WARNING} if have and all(w["state"] == "low_memory" for w in have) else {}


def _skipped_header(skipped: list | None) -> dict:
    if not skipped:
        return {}
    return {"X-Shanidar-Fallback": "; ".join(f"{s['model']}: {s['reason']}" for s in skipped)
            .encode("ascii", "replace").decode()}


def community_chats_today(conn, user_id: int) -> int:
    """Free-tier usage: community chat jobs in the last 24 h (local runs and re-runs don't count)."""
    return conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE user_id = ? AND type = 'chat' AND created_at > ?"
        " AND verifies_job_id IS NULL AND json_extract(requirements, '$.owner_only') IS NULL AND json_extract(requirements, '$.helps') IS NULL",
        (user_id, now() - 86400)).fetchone()[0]


def check_free_words(conn, user: dict) -> None:
    """Making search words isn't counted as a chat (one question with the web is one chat). So that nobody chats that way, there is an end to it too."""
    n = conn.execute("SELECT COUNT(*) FROM jobs WHERE user_id = ? AND type = 'chat' AND created_at > ? AND json_extract(requirements, '$.helps') IS NOT NULL",
                     (user["id"], now() - 86400)).fetchone()[0]
    if not user["is_admin"] and n >= 4 * config.FREE_CHATS_PER_DAY:
        raise HTTPException(429, "too many search words were asked for today")


def check_free_quota(conn, user: dict) -> None:
    if not user["is_admin"] and community_chats_today(conn, user["id"]) >= config.FREE_CHATS_PER_DAY:
        raise HTTPException(429, f"free tier limit reached ({config.FREE_CHATS_PER_DAY} community chats per 24 h);"
                                 " local models and your own provider keys are not limited")


def community_embeds_today(conn, user_id: int) -> int:
    """Free-tier usage for embeddings: community embed requests in the last 24 h (local ones don't count)."""
    return conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE user_id = ? AND type = 'embed' AND created_at > ?"
        " AND json_extract(requirements, '$.owner_only') IS NULL", (user_id, now() - 86400)).fetchone()[0]


def check_free_embed_quota(conn, user: dict) -> None:
    if (config.FREE_EMBEDS_PER_DAY > 0 and not user["is_admin"]
            and community_embeds_today(conn, user["id"]) >= config.FREE_EMBEDS_PER_DAY):
        raise HTTPException(429, f"free tier limit reached ({config.FREE_EMBEDS_PER_DAY} community embedding requests "
                                 "per 24 h); local models and your own provider keys are not limited")


def log_usage(conn, user_id, route, provider, model, job_id=None, prompt=None, completion=None, status=200):
    with tx(conn):
        conn.execute(
            "INSERT INTO usage(user_id, route, provider, model, job_id, prompt_tokens, completion_tokens, status,"
            " created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (user_id, route, provider, model, job_id, prompt, completion, status, now()))


MAX_IMAGE_B64 = 15_000_000  # total base64 characters of images per request (~11 MB of image data)


def _split_content(content) -> tuple[str, list[str]]:
    """OpenAI content (a string or a list of parts) -> (text, [base64 images]) for Ollama.
    Images must be inline data: URLs — the coordinator never fetches image links on a user's behalf.
    Unknown part types raise instead of being dropped: a model must not answer about content it never saw."""
    if content is None:
        return "", []
    if not isinstance(content, list):
        return str(content), []
    text, images = [], []
    for p in content:
        t = p.get("type") if isinstance(p, dict) else None
        if t == "text":
            text.append(p.get("text", ""))
        elif t == "image_url":
            url = (p.get("image_url") or {}).get("url", "") if isinstance(p.get("image_url"), dict) else str(p.get("image_url"))
            if not url.startswith("data:image/") or ";base64," not in url:
                raise ValueError("local/community models accept images only as inline base64 data: URLs "
                                 "(data:image/png;base64,...), not links")
            images.append(url.split(";base64,", 1)[1])
        else:
            raise ValueError(f"{t} content isn't supported on local/community models")
    return "".join(text), images


def count_images(messages: list[dict]) -> int:
    """Validates content parts and returns how many images the request carries."""
    total, size = 0, 0
    for m in messages:
        _, imgs = _split_content(m.get("content"))
        total += len(imgs)
        size += sum(map(len, imgs))
    if size > MAX_IMAGE_B64:
        raise ValueError(f"images too large (max about {MAX_IMAGE_B64 * 3 // 4 // 1_000_000} MB per request)")
    return total


def to_ollama_messages(messages: list[dict]) -> list[dict]:
    """OpenAI chat messages -> Ollama /api/chat messages, including tool calls, tool results and images:
      assistant.tool_calls[].function.arguments  JSON string -> object
      {role: tool, tool_call_id}                 -> {role: tool, tool_name} (name looked up from the call)
      image_url parts (data: URLs)               -> message.images [base64, ...]"""
    names, out = {}, []
    for m in messages:
        role = m.get("role")
        text, images = _split_content(m.get("content"))
        msg = {"role": role, "content": text, **({"images": images} if images else {})}
        if role == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        args = {"_raw": args}
                names[c.get("id")] = fn.get("name")
                calls.append({"function": {"name": fn.get("name"), "arguments": args or {}}})
            msg["tool_calls"] = calls
        if role == "tool":
            name = m.get("name") or names.get(m.get("tool_call_id"))
            if name:
                msg["tool_name"] = name
        out.append(msg)
    return out


def finish_reason(result: dict, calls: list | None) -> str:
    """Why the answer ends. "length": it was cut off, because the limit for one answer or the model's context was reached. Workers before
    30 December 2026 don't say so."""
    return "tool_calls" if calls else "length" if result.get("done_reason") == "length" else "stop"


def to_openai_tool_calls(job_id: int, calls: list | None) -> list[dict]:
    """Ollama tool calls -> OpenAI format (ids, type, arguments as a JSON string)."""
    out = []
    for i, c in enumerate(calls or []):
        fn = c.get("function", {})
        args = fn.get("arguments", {})
        out.append({"id": f"call_{job_id}_{i}", "type": "function",
                    "function": {"name": fn.get("name"),
                                 "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)}})
    return out


def cancel_abandoned(conn, job_id: int) -> None:
    """The caller went away before the answer was done (closed the stream, agent cancelled): cancel the job so
    the worker stops generating and frees its GPU. No-op if the job already finished."""
    groups.cancel(conn, job_id, "cancelled: the client disconnected")


def _oai_error(status: int, message: str, type_: str = "invalid_request_error") -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": type_, "code": status}}, status_code=status)


def _chunk(cid: str, model: str, delta: dict, finish=None, extra: dict | None = None) -> str:
    c = {"id": cid, "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if extra:
        c.update(extra)
    return f"data: {json.dumps(c)}\n\n"


def register(app: FastAPI) -> None:
    def db(request: Request):
        return request.app.state.db.conn

    # ---------- provider connections (bring your own key) ----------
    @app.get("/providers")
    def list_providers():
        return [{"id": k, "name": v["name"], "base_url": v["base_url"]} for k, v in providers.PROVIDERS.items()]

    @app.get("/connections")
    def connections(user=Depends(auth.current_user), conn=Depends(db)):
        return providers.list_keys(conn, user["id"])

    @app.put("/connections/{provider}")
    async def connect(provider: str, body: Connect, request: Request, user=Depends(auth.current_user)):
        if provider not in providers.PROVIDERS:
            raise HTTPException(404, f"unknown provider; choose one of {sorted(providers.PROVIDERS)}")
        base = providers.PROVIDERS[provider]["base_url"]
        if provider == "custom":
            if not body.base_url:
                raise HTTPException(422, "custom provider needs base_url (an OpenAI-compatible /v1 URL)")
            try:
                base = providers.check_custom_url(body.base_url, allow_private=bool(user["is_admin"]))
            except ValueError as e:
                raise HTTPException(422, str(e))
        # verify the key by listing models; store either way so a flaky network doesn't block setup
        status = "unverified"
        try:
            r = await request.app.state.http.get(f"{base}/models", headers=providers.auth_headers(provider, body.api_key),
                                                 timeout=10)
            if r.status_code in (401, 403):
                raise HTTPException(400, f"{providers.PROVIDERS[provider]['name']} rejected this key ({r.status_code})")
            if r.status_code == 200:
                status = "verified"
        except HTTPException:
            raise
        except Exception:
            pass
        conn = request.app.state.db.conn
        with tx(conn):
            providers.save_key(conn, request.app.state.keybox, user["id"], provider, body.api_key,
                               base if provider == "custom" else None, status)
        request.app.state.__dict__.setdefault("models_cache", {}).pop((user["id"], provider), None)
        return {"provider": provider, "status": status, "key": f"…{body.api_key[-4:]}"}

    @app.delete("/connections/{provider}")
    def disconnect(provider: str, user=Depends(auth.current_user), conn=Depends(db)):
        with tx(conn):
            n = conn.execute("DELETE FROM provider_keys WHERE user_id = ? AND provider = ?",
                             (user["id"], provider)).rowcount
        if not n:
            raise HTTPException(404, "not connected")
        return {"ok": True}

    # ---------- saved fallback rules ----------
    @app.get("/routing/fallbacks")
    def list_fallbacks(user=Depends(auth.current_user), conn=Depends(db)):
        conn.executescript(RULES_SCHEMA)
        return [{"model": r["model"], "fallback": json.loads(r["chain"]),
                 "allow_less_private": bool(r["allow_less_private"]), "wait_s": r["wait_s"]}
                for r in conn.execute("SELECT * FROM fallback_rules WHERE user_id = ? ORDER BY model", (user["id"],))]

    @app.put("/routing/fallbacks")
    def set_fallback(body: FallbackRule, user=Depends(auth.current_user), conn=Depends(db)):
        conn.executescript(RULES_SCHEMA)
        chain = list(dict.fromkeys([body.model, *body.fallback]))
        try:
            check_chain(chain, body.allow_less_private)
        except ValueError as e:
            raise HTTPException(422, str(e))
        with tx(conn):
            conn.execute(
                "INSERT INTO fallback_rules(user_id, model, chain, allow_less_private, wait_s) VALUES (?,?,?,?,?)"
                " ON CONFLICT(user_id, model) DO UPDATE SET chain = excluded.chain,"
                " allow_less_private = excluded.allow_less_private, wait_s = excluded.wait_s",
                (user["id"], body.model, json.dumps(chain[1:]), int(body.allow_less_private), body.wait_s))
        return {"model": body.model, "fallback": chain[1:], "allow_less_private": body.allow_less_private,
                "wait_s": body.wait_s}

    @app.delete("/routing/fallbacks/{model:path}")
    def delete_fallback(model: str, user=Depends(auth.current_user), conn=Depends(db)):
        conn.executescript(RULES_SCHEMA)
        with tx(conn):
            n = conn.execute("DELETE FROM fallback_rules WHERE user_id = ? AND model = ?", (user["id"], model)).rowcount
        if not n:
            raise HTTPException(404, "no fallback rule for that model")
        return {"ok": True}

    @app.get("/usage")
    def usage(user=Depends(auth.current_user), conn=Depends(db), limit: int = 100):
        return [dict(r) for r in conn.execute(
            "SELECT route, provider, model, job_id, prompt_tokens, completion_tokens, status, created_at"
            " FROM usage WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user["id"], limit))]

    # ---------- OpenAI-compatible API ----------
    @app.get("/v1/models")
    async def models(request: Request, user=Depends(auth.current_user)):
        conn, out = request.app.state.db.conn, []
        cond, args = serving(user["id"])
        may = access.may_use_volunteers(conn, user["id"])
        for r in conn.execute(f"SELECT * FROM workers WHERE {cond}", args):
            caps, own = json.loads(r["caps"]), r["owner_user_id"] == user["id"]
            if not scheduler.open_to(dict(r), caps, user["id"], may)[0]:
                continue
            if "chat" not in caps.get("job_types", []):
                continue
            for m in caps.get("models", []):
                if scheduler.can_answer("chat", m, caps, bool(r["trusted"]), own):    # list only what would really answer
                    out.append({"id": f"community/{m}", "object": "model", "owned_by": "community"})
                if own:
                    out.append({"id": f"local/{m}", "object": "model", "owned_by": "your-pc"})
        for c in providers.list_keys(conn, user["id"]):
            for mid in await _provider_models(request, user["id"], c["provider"]):
                out.append({"id": f"{c['provider']}/{mid}", "object": "model", "owned_by": c["provider"]})
        uniq = {m["id"]: m for m in out}
        return {"object": "list", "data": sorted(uniq.values(), key=lambda m: m["id"])}

    async def _provider_models(request: Request, user_id: int, provider: str) -> list[str]:
        cache = request.app.state.__dict__.setdefault("models_cache", {})
        hit = cache.get((user_id, provider))
        if hit and time.time() - hit[0] < MODELS_CACHE_S:
            return hit[1]
        creds = providers.get_credentials(request.app.state.db.conn, request.app.state.keybox, user_id, provider)
        ids: list[str] = []
        if creds:
            try:
                r = await request.app.state.http.get(f"{creds[0]}/models",
                                                     headers=providers.auth_headers(provider, creds[1]), timeout=8)
                if r.status_code == 200:
                    ids = sorted(m["id"] for m in r.json().get("data", []) if "id" in m)
            except Exception:
                pass
        cache[(user_id, provider)] = (time.time(), ids)
        return ids

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request, user=Depends(auth.current_user)):
        try:
            body = await request.json()
        except Exception:
            return _oai_error(400, "body must be JSON")
        model_id = body.get("model") or config.DEFAULT_CHAT_MODEL
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            return _oai_error(400, "messages must be a non-empty list")
        conn, st, turn = request.app.state.db.conn, request.app.state, None
        cid, (web, documents), replace = training.named_chat(conn, request, user["id"]), websearch.take(body), body.pop("replace_last", None) is True
        documents = documents or websearch.has_files(messages)
        websearch.note(conn, cid, web, documents)                # before anything can be refused or go wrong
        try:
            chain, wait_s = fallback_chain(conn, user, model_id, body)
            if web is not None and (cid or not training.names_a_chat(request)):
                words = websearch.allowed(conn, cid, web, documents, chain)
                webchat.check(conn, user, body, chain)
        except ValueError as e:
            return _oai_error(400, str(e))
        except websearch.Refused as e:
            return _oai_error(e.status, str(e), e.kind)
        if cid:
            try:
                turn = chats.begin(conn, st.storage, st.streams, cid, request.headers.get(chats.LENGTH_HEADER), messages, st, replace)
            except chats.Refused as e:
                return _oai_error(e.status, str(e), e.kind)
        elif training.names_a_chat(request):     # one that is deleted, or not theirs. Answered as a request without a chat, its text would stay
            return _oai_error(404, "this chat is gone: open a new one", "chat_gone")
        request.state.turn = turn
        try:
            if web is not None:
                res = await webchat.answer(request, user, body, chain, words, lambda b: _first_that_answers(request, user, b, chain, wait_s))
            else:
                res = await _first_that_answers(request, user, body, chain, wait_s)
        except chats.Refused as e:               # the chat was deleted at this moment: nothing was asked
            return _oai_error(e.status, str(e), e.kind)
        except BaseException:
            if turn:
                chats.drop(conn, turn)
            raise
        if turn and res.status_code >= 400:
            chats.drop(conn, turn)               # only if no job was made; what a job couldn't do stays in the chat as failed
        return res

    async def _first_that_answers(request: Request, user: dict, body: dict, chain: list, wait_s: float):
        skipped: list[dict] = []
        for i, mid in enumerate(chain):
            r = providers.route(mid)
            can_skip = i < len(chain) - 1  # only skip when the user named something to fall back to
            if r.kind == "provider":
                res = await _proxy(request, user, r, body, can_skip, skipped)
            else:
                res = await _run_on_workers(request, user, r, mid, body, wait_s if can_skip else None, skipped)
            if isinstance(res, Skip):
                skipped.append({"model": mid, "reason": res.reason})
                continue
            return res

    webchat.register(app)  # /web/words
    anthropic_api.register(app, chat_completions)  # /v1/messages: Anthropic-format adapter over this gateway

    @app.post("/v1/embeddings")
    async def embeddings(request: Request, user=Depends(auth.current_user)):
        """OpenAI-compatible embeddings. No fallback on purpose: vectors from different models are not
        comparable, so silently switching model would corrupt a user's search index."""
        try:
            body = await request.json()
        except Exception:
            return _oai_error(400, "body must be JSON")
        model_id = body.get("model")
        if not model_id:
            return _oai_error(400, "model is required (e.g. local/nomic-embed-text)")
        inp = body.get("input")
        texts = [inp] if isinstance(inp, str) else inp
        if not isinstance(texts, list) or not texts or not all(isinstance(t, str) for t in texts):
            return _oai_error(400, "input must be a string or a non-empty list of strings (token arrays are not supported)")
        if len(texts) > MAX_EMBED_INPUTS or sum(map(len, texts)) > MAX_EMBED_CHARS:
            return _oai_error(413, f"at most {MAX_EMBED_INPUTS} inputs and {MAX_EMBED_CHARS:,} characters per request")
        fmt = body.get("encoding_format") or "float"
        if fmt not in ("float", "base64"):
            return _oai_error(400, "encoding_format must be float or base64")
        r = providers.route(model_id)
        conn = request.app.state.db.conn
        if r.kind == "provider":
            creds = providers.get_credentials(conn, request.app.state.keybox, user["id"], r.provider)
            if creds is None:
                return _oai_error(400, f"connect your {providers.PROVIDERS[r.provider]['name']} API key first "
                                       f"(PUT /connections/{r.provider})")
            try:
                resp = await request.app.state.http.post(
                    f"{creds[0]}/embeddings", json={**body, "model": r.model},
                    headers={**providers.auth_headers(r.provider, creds[1]), "Content-Type": "application/json"})
            except httpx.HTTPError as e:
                return _oai_error(502, f"{r.provider} unreachable: {e}", "upstream_error")
            try:
                data = resp.json()
            except Exception:
                data = {"error": {"message": resp.text[:500]}}
            u = data.get("usage") or {}
            log_usage(conn, user["id"], "provider", r.provider, r.model, None, u.get("prompt_tokens"), 0, resp.status_code)
            return JSONResponse(data, status_code=resp.status_code,
                                headers={"X-Shanidar-Route": f"provider:{r.provider}", "X-Shanidar-Model": model_id})
        if body.get("dimensions"):
            return _oai_error(400, "dimensions is not supported for local/community models (they return their native size)")
        req = {"model": r.model}
        # In-process callers (Knowledge) set the private flag: the texts come from the user's files, so the job
        # may only run on trusted PCs or the user's own (an HTTP client can't set a scope key).
        private = r.kind == providers.LOCAL or bool(request.scope.get(PRIVATE_SCOPE_KEY))
        if r.kind == providers.LOCAL:
            req["owner_only"] = user["id"]
            if not any(scheduler.has_model(json.loads(w["caps"]), r.model) and "embed" in json.loads(w["caps"]).get("job_types", [])
                       for w in conn.execute("SELECT caps FROM workers WHERE owner_user_id = ? AND state IN "
                                             "('online', 'low_memory', 'in_use')", (user["id"],))):
                return _oai_error(404, f"none of your online machines has '{r.model}' (pull it: shanidar pull {r.model})",
                                  "model_not_found")
        else:
            try:
                check_free_embed_quota(conn, user)
            except HTTPException as e:
                return _oai_error(429, e.detail, "rate_limit_exceeded")
            if not private and only_volunteers_have(conn, r.model, "embed", user["id"]):
                return _oai_error(403, access.REFUSAL, "not_marked")
            if not community_has_model(conn, r.model, "embed", user["id"], private=private):
                return _oai_error(404, f"no online {'trusted ' if private else 'community '}worker has '{r.model}' "
                                       "right now" + (" (this request may contain your files, so it stays on trusted "
                                                      "computers or yours)" if private else ""), "model_not_found")
        job = jobs.create_job(conn, user, "embed", {"model": r.model, "input": texts}, req,
                              "private" if private else "public")
        final = None
        async for kind, data in jobs.follow(request.app.state, job["id"], request.is_disconnected):
            if kind == "done":
                final = data
        if final is None:
            cancel_abandoned(conn, job["id"])
            return _oai_error(499, "client disconnected")
        res = final.get("result") or {}
        log_usage(conn, user["id"], r.kind, None, r.model, job["id"], res.get("prompt_eval_count"), 0,
                  200 if final["state"] == "succeeded" else 502)
        if final["state"] != "succeeded":
            err = final.get("error") or "job failed"
            if err.startswith("JobError"):
                return _oai_error(400, err.removeprefix("JobError: "), "invalid_request_error")
            return _oai_error(502, err, "server_error")
        vecs = res["embeddings"]
        enc = (lambda v: base64.b64encode(struct.pack(f"<{len(v)}f", *v)).decode()) if fmt == "base64" else (lambda v: v)
        tokens = res.get("prompt_eval_count", 0)
        return JSONResponse({
            "object": "list", "model": model_id,
            "data": [{"object": "embedding", "index": i, "embedding": enc(v)} for i, v in enumerate(vecs)],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
            "shanidar": {"route": r.kind, "model": model_id, "job_id": job["id"], "worker_id": final["worker_id"],
                         "dimensions": res.get("dimensions")},
        }, headers={"X-Shanidar-Route": f"{r.kind}:job-{job['id']}", "X-Shanidar-Model": model_id,
                    **(low_memory_warning(conn, user["id"], r.model, "embed") if r.kind == providers.LOCAL else {})})

    async def _proxy(request: Request, user: dict, r: providers.Route, body: dict, can_skip: bool = False,
                     skipped: list | None = None):
        """External provider with the user's own key. Runs on the coordinator only — keys never reach workers."""
        conn = request.app.state.db.conn
        creds = providers.get_credentials(conn, request.app.state.keybox, user["id"], r.provider)
        if creds is None:
            if can_skip:
                return Skip(f"no {r.provider} key connected")
            return _oai_error(400, f"connect your {providers.PROVIDERS[r.provider]['name']} API key first "
                                   f"(PUT /connections/{r.provider})")
        route_headers = {"X-Shanidar-Route": f"provider:{r.provider}", "X-Shanidar-Model": f"{r.provider}/{r.model}",
                         **_skipped_header(skipped)}
        base, key = creds
        http = request.app.state.http
        upstream = {**body, "model": r.model}
        headers = {**providers.auth_headers(r.provider, key), "Content-Type": "application/json"}
        if body.get("stream"):
            req = http.build_request("POST", f"{base}/chat/completions", json=upstream, headers=headers)
            try:
                resp = await http.send(req, stream=True)
            except httpx.HTTPError as e:
                if can_skip:
                    return Skip(f"{r.provider} unreachable")
                return _oai_error(502, f"{r.provider} unreachable: {e}", "upstream_error")
            log_usage(conn, user["id"], "provider", r.provider, r.model, status=resp.status_code)
            if resp.status_code >= 400:
                detail = (await resp.aread()).decode(errors="replace")
                await resp.aclose()
                if can_skip and resp.status_code in RETRYABLE_UPSTREAM:
                    return Skip(f"{r.provider} returned {resp.status_code}")
                return _oai_error(resp.status_code, f"{r.provider}: {detail[:500]}", "upstream_error")

            if turn := _asked(request, r):
                return StreamingResponse(chats.follow(request.app.state, turn, resp), media_type="text/event-stream", headers=route_headers)

            async def passthrough():
                try:
                    async for chunk in chats.whole_lines(resp):
                        yield chunk
                except httpx.HTTPError as e:                 # a clean end, and the program that asked can tell that something is missing
                    chats.note_break(e)
                    yield chats.BROKE_LINE
                finally:
                    await resp.aclose()
            return StreamingResponse(passthrough(), media_type="text/event-stream", headers=route_headers)
        try:
            resp = await http.post(f"{base}/chat/completions", json=upstream, headers=headers)
        except httpx.HTTPError as e:
            if can_skip:
                return Skip(f"{r.provider} unreachable")
            return _oai_error(502, f"{r.provider} unreachable: {e}", "upstream_error")
        if can_skip and resp.status_code in RETRYABLE_UPSTREAM:
            log_usage(conn, user["id"], "provider", r.provider, r.model, status=resp.status_code)
            return Skip(f"{r.provider} returned {resp.status_code}")
        try:
            data = resp.json()
        except Exception:
            data = {"error": {"message": resp.text[:500]}}
        u = data.get("usage") or {}
        log_usage(conn, user["id"], "provider", r.provider, r.model, None,
                  u.get("prompt_tokens"), u.get("completion_tokens"), resp.status_code)
        if resp.status_code < 400 and (turn := _asked(request, r)):
            try:
                said = data["choices"][0]["message"]
                chats.heard_all(conn, turn, said.get("content") if isinstance(said.get("content"), str) else None, bool(said.get("tool_calls")))
            except (KeyError, IndexError, TypeError, AttributeError):
                chats.heard_all(conn, turn, None, False)
        if skipped and isinstance(data, dict):
            data["shanidar"] = {"route": "provider", "provider": r.provider, "model": f"{r.provider}/{r.model}",
                                "skipped": skipped}
        return JSONResponse(data, status_code=resp.status_code, headers=route_headers)

    def _asked(request: Request, r: providers.Route):
        """A provider has begun to answer. In a saved chat: the turn, with the question stored."""
        if turn := getattr(request.state, "turn", None):
            conn, turn.model = request.app.state.db.conn, f"{r.provider}/{r.model}"
            if turn.brief:
                return turn
            try:
                with tx(conn):
                    chats.attach(conn, turn, None, f"{r.provider}/{r.model}", r.kind)
            except chats.Refused:                # the chat was deleted at this moment. The provider is answering already: pass it on, save nothing
                return None
        return turn

    async def _run_on_workers(request: Request, user: dict, r: providers.Route, model_id: str, body: dict,
                              wait_s: float | None = None, skipped: list | None = None):
        """Local (your own PC) or community: becomes a chat job on a worker; streamed back in OpenAI format.
        With wait_s (a fallback exists), a job no worker picks up within wait_s is cancelled -> Skip."""
        conn = request.app.state.db.conn
        can_skip = wait_s is not None
        req = {"model": r.model, **({"helps": True} if webchat.helps.get() else {})}
        # Private: your own PC, or an in-process caller (an agent that can read your files) that marked the request.
        # It's a scope key, not a header or body field, so no HTTP client can set it. Read here, so every attempt
        # in a fallback chain gets it.
        private = r.kind == providers.LOCAL or bool(request.scope.get(PRIVATE_SCOPE_KEY))
        if r.kind == providers.LOCAL:
            req["owner_only"] = user["id"]
            mine = [row(w) for w in conn.execute(
                "SELECT * FROM workers WHERE owner_user_id = ? AND state IN ('online', 'low_memory', 'in_use')", (user["id"],))]
            if not any(scheduler.has_model(w["caps"], r.model) for w in mine):
                if can_skip:
                    return Skip(f"none of your online machines has {r.model}")
                return _oai_error(404, f"none of your online machines has '{r.model}'. Start a worker on your PC "
                                       "and pull the model with Ollama (ollama pull <model>).", "model_not_found")
        else:
            try:
                check_free_words(conn, user) if webchat.helps.get() else check_free_quota(conn, user)
            except HTTPException as e:
                if can_skip:
                    return Skip("free community limit reached")
                return _oai_error(429, e.detail, "rate_limit_exceeded")
            if private and not community_has_model(conn, r.model, "chat", user["id"], private=True):
                # never queue private work that only volunteer PCs could take: it would wait forever
                if can_skip:
                    return Skip(f"no trusted computer has {r.model}")
                return _oai_error(404, f"no trusted computer has '{r.model}' right now. This request may contain "
                                       "your files, so it only runs on trusted computers or your own PC.",
                                  "model_not_found")
            if only_volunteers_have(conn, r.model, "chat", user["id"]):
                if can_skip:
                    return Skip(f"only volunteers' computers have {r.model}, and they work for students and researchers for now")
                return _oai_error(403, access.REFUSAL, "not_marked")
            if not community_has_model(conn, r.model, "chat", user["id"]):
                if can_skip:
                    return Skip(f"no online community worker has {r.model}")
                # don't queue a job nobody can run (the request would wait forever)
                return _oai_error(404, f"no online community worker has '{r.model}' right now. Try another model "
                                       "(GET /v1/models) or add a fallback.", "model_not_found")
        options = {o: body[k] for k, o in OLLAMA_OPTIONS.items() if body.get(k) is not None}
        try:
            n_images = count_images(body["messages"])
            ollama_messages = to_ollama_messages(body["messages"])
        except ValueError as e:
            if can_skip:
                return Skip(str(e))
            return _oai_error(400, str(e))
        if n_images:
            # only machines whose copy of this model reports Ollama's "vision" capability may take the job
            cond, args = serving(user["id"], private)
            may = access.may_use_volunteers(conn, user["id"])
            q = f"SELECT * FROM workers WHERE {cond}" + (" AND owner_user_id = ?" if r.kind == providers.LOCAL else "")
            args = args + ((user["id"],) if r.kind == providers.LOCAL else ())
            caps_list = [json.loads(w["caps"]) for w in conn.execute(q, args)
                         if scheduler.open_to(dict(w), json.loads(w["caps"]), user["id"], may)[0]]
            if not any("chat" in cp.get("job_types", []) and scheduler.model_can(cp, r.model, "vision")
                       for cp in caps_list):
                if can_skip:
                    return Skip(f"{r.model} can't see images")
                return _oai_error(400, f"{r.model} can't see images (it has no vision capability). Use a vision "
                                       "model such as gemma3, llava or qwen2.5vl, or a provider model.")
            req["needs_vision"] = True
        spec = {"model": r.model, "messages": ollama_messages, **({"options": options} if options else {})}
        if body.get("reasoning_effort") == "none" or body.get("think") is False:
            spec["think"] = False  # thinking off (OpenAI's reasoning_effort "none", or Ollama's own think=false)
        tools = body.get("tools")
        if tools and body.get("tool_choice") != "none":
            spec["tools"] = tools  # Ollama takes the OpenAI function-tool schema as-is
        turn, st = getattr(request.state, "turn", None), request.app.state
        chat = turn.chat if turn else None
        may_share = chat is not None and training.candidate(conn, request.app.state.storage, chat, r, spec)
        def belongs(job_id: int) -> None:
            if turn.brief:
                brief.attach(conn, chat, job_id)
                return
            chats.attach(conn, turn, job_id, model_id, r.kind)
            training.note(conn, chat, job_id, may_share)
        linked = jobs.on_created.set(belongs) if turn else None
        try:
            job = jobs.create_job(conn, user, "chat", spec, req, "private" if private else "public")
        finally:
            if linked:
                jobs.on_created.reset(linked)
        cid, route_tag = f"chatcmpl-{job['id']}", f"{r.kind}:job-{job['id']}"
        if can_skip:
            deadline = time.monotonic() + wait_s
            while time.monotonic() < deadline:
                state = conn.execute("SELECT state FROM jobs WHERE id = ?", (job["id"],)).fetchone()["state"]
                if state != "queued":
                    break
                await asyncio.sleep(0.25)
            else:
                groups.cancel(conn, job["id"], f"fallback: no worker picked it up within {wait_s:g}s")
                if conn.execute("SELECT state FROM jobs WHERE id = ?", (job["id"],)).fetchone()["state"] == "cancelled":
                    return Skip(f"no worker picked it up within {wait_s:g}s")
        info = {"route": r.kind, "model": model_id, "job_id": job["id"], **({"skipped": skipped} if skipped else {})}
        hdrs = {"X-Shanidar-Route": route_tag, "X-Shanidar-Model": model_id, **_skipped_header(skipped),
                **(low_memory_warning(conn, user["id"], r.model, "chat") if r.kind == providers.LOCAL else {})}

        def shared(final: dict) -> dict:
            if not chat:
                return {}
            if turn.brief:
                return {"shared_for_training": False, "chat": {"id": chat}}
            chats.settle(conn, st.storage, st.streams, chat)
            return {"shared_for_training": training.is_shared(conn, job["id"]), "chat": {"id": chat, "length": chats.length(conn, chat)}}

        def gone() -> None:
            """Nobody waits for this answer any more. In a saved chat it is finished anyway, unless the page is too old to say Stop in another way."""
            if turn and turn.brief:
                brief.left(st, chat)                          # it may come back: then it finds the answer
            elif not (turn and turn.goes_on):
                if turn:
                    chats.stop(conn, st.streams, job["id"], "cancelled: the client disconnected")
                cancel_abandoned(conn, job["id"])

        page = request.headers.get("x-shanidar-status") == "1"        # our web page: it is told why an answer waits, and can start it again

        if body.get("stream"):
            async def sse():
                try:
                    async for piece in _sse_body():
                        yield piece
                finally:  # client closed the stream (or follow saw it disconnect): free the worker
                    gone()

            async def _sse_body():
                sent_any = restarted = False

                def status(d: dict) -> str:
                    return f"data: {json.dumps({'choices': [], 'shanidar_status': {**d, 'restarted': restarted}})}\n\n"
                async for kind, data in jobs.follow(request.app.state, job["id"], request.is_disconnected, tell_waiting=page):
                    if kind == "waiting":
                        restarted = restarted or sent_any                       # what the page shows is the beginning of an answer that won't go on
                        yield status(data)
                    elif kind == "reset" and page:
                        if sent_any and not restarted:                          # it was handed on before anyone saw it wait
                            restarted = True
                            yield status({k: None for k in waiting.WAITING})
                        sent_any = restarted = False
                    elif kind == "delta":
                        if not sent_any:
                            yield _chunk(cid, model_id, {"role": "assistant", "content": ""})
                            sent_any = True
                        yield _chunk(cid, model_id, {"content": data})
                    elif kind == "reset" and sent_any:
                        yield f"data: {json.dumps({'error': {'message': 'worker changed mid-answer; please retry', 'type': 'server_error'}})}\n\n"
                        return
                    elif kind == "done":
                        _finish_usage(conn, user, r, job["id"], data)
                        if data["state"] != "succeeded":
                            more = {"code": data["error_code"], "memory_stops": data["memory_stops"], "on_your_pc": data["on_your_pc"]} if page else {}
                            yield f"data: {json.dumps({'error': {'message': data.get('error') or 'job failed', 'type': 'server_error', **more}})}\n\n"
                            return
                        res = data["result"]
                        calls = to_openai_tool_calls(job["id"], res.get("message", {}).get("tool_calls"))
                        if calls:
                            if not sent_any:
                                yield _chunk(cid, model_id, {"role": "assistant", "content": None})
                            yield _chunk(cid, model_id, {"tool_calls": [{"index": i, **c} for i, c in enumerate(calls)]})
                        yield _chunk(cid, model_id, {}, finish_reason(res, calls), {
                            "usage": {"prompt_tokens": res.get("prompt_eval_count", 0),
                                      "completion_tokens": res.get("eval_count", 0),
                                      "total_tokens": res.get("prompt_eval_count", 0) + res.get("eval_count", 0)},
                            "shanidar": {**info, "worker_id": data["worker_id"], "context": res.get("ctx"), **shared(data)}})
                        yield "data: [DONE]\n\n"
                        return
            return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", **hdrs})

        final = None
        async for kind, data in jobs.follow(request.app.state, job["id"], request.is_disconnected):
            if kind == "done":
                final = data
        if final is None:
            gone()
            return _oai_error(499, "client disconnected")
        _finish_usage(conn, user, r, job["id"], final)
        if final["state"] != "succeeded":
            err = final.get("error") or "job failed"
            if err.startswith("JobError"):  # the request can't work with this model (e.g. no tool support)
                return _oai_error(400, err.removeprefix("JobError: "), "invalid_request_error")
            return _oai_error(502, err, "server_error")
        res = final["result"]
        calls = to_openai_tool_calls(job["id"], res["message"].get("tool_calls"))
        message = {"role": "assistant", "content": res["message"].get("content") or (None if calls else "")}
        if calls:
            message["tool_calls"] = calls
        return JSONResponse({
            "id": cid, "object": "chat.completion", "created": int(final["created_at"]), "model": model_id,
            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason(res, calls)}],
            "usage": {"prompt_tokens": res.get("prompt_eval_count", 0), "completion_tokens": res.get("eval_count", 0),
                      "total_tokens": res.get("prompt_eval_count", 0) + res.get("eval_count", 0)},
            "shanidar": {**info, "worker_id": final["worker_id"], "context": res.get("ctx"), **shared(final)},
        }, headers=hdrs)

    def _finish_usage(conn, user, r, job_id, final):
        res = final.get("result") or {}
        log_usage(conn, user["id"], r.kind, None, r.model, job_id, res.get("prompt_eval_count"),
                  res.get("eval_count"), 200 if final["state"] == "succeeded" else 502)
