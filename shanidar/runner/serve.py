"""`shanidar serve`: an OpenAI-compatible API on this PC, backed by the runner (one model loaded at a time,
started on the first request for it, unloaded when idle). Binds to 127.0.0.1 only."""
import asyncio

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

from shanidar.runner import engine, store
from shanidar.runner.ossandbox.engine import engine_for

app = FastAPI(title="shanidar runner")


def _err(status: int, msg: str) -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "type": "invalid_request_error"}}, status_code=status)


@app.get("/v1/models")
def models():
    return {"object": "list", "data": [{"id": m["name"], "object": "model", "owned_by": "this-pc",
                                         "capabilities": m["caps"]} for m in store.list_models()]}


async def _forward(request: Request, path: str):
    body = await request.json()
    name = store.canonical(str(body.get("model") or ""))
    if not store.installed(name):
        return _err(404, f"model '{name}' is not downloaded on this PC (shanidar pull {name})")
    e = await asyncio.to_thread(engine_for, name)      # models from outside our catalogue: the sandboxed engine
    use = e.use(name)
    try:
        url = await asyncio.to_thread(use.__enter__)
    except engine.EngineError as ex:
        return _err(503, str(ex))
    client = httpx.AsyncClient(timeout=httpx.Timeout(600, connect=5))
    try:
        req = client.build_request("POST", f"{url}{path}", json={**body, "model": name}, headers=engine.auth(url))
        resp = await client.send(req, stream=True)
    except BaseException:
        use.__exit__(None, None, None)
        await client.aclose()
        raise
    if not body.get("stream"):
        data = await resp.aread()
        await resp.aclose()
        await client.aclose()
        use.__exit__(None, None, None)
        return JSONResponse(content=httpx.Response(resp.status_code, content=data).json(), status_code=resp.status_code)

    async def relay():
        try:
            async for chunk in resp.aiter_bytes():
                yield chunk
        finally:
            await resp.aclose()
            await client.aclose()
            use.__exit__(None, None, None)
    return StreamingResponse(relay(), status_code=resp.status_code, media_type="text/event-stream")


@app.post("/v1/chat/completions")
async def chat(request: Request):
    return await _forward(request, "/v1/chat/completions")


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    return await _forward(request, "/v1/embeddings")
