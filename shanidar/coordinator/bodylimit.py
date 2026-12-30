"""What a worker sends is limited, before it is read: any volunteer's PC can call these addresses, and a job decides how big its files are."""
from starlette.responses import JSONResponse

CHECKPOINT, OTHER = 200_000_000, 64_000_000           # the same for a checkpoint as in the worker (worker/outfiles.py); embeddings of many texts are big
MAX_DEPTH = 60
MAX_LOG, MAX_LOG_TEXT = 10_000_000, 100_000            # of one job; of one message


class TooBig(Exception):
    pass


class BodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or not scope["path"].startswith("/worker/"):
            return await self.app(scope, receive, send)
        limit = CHECKPOINT if scope["path"].endswith("/checkpoint") else OTHER
        refuse = JSONResponse({"detail": f"too big: at most {limit // 1_000_000} MB"}, status_code=413)
        said = dict(scope["headers"]).get(b"content-length", b"0")
        if not said.isdigit() or int(said) > limit:
            return await refuse(scope, receive, send)
        got, started = 0, False

        async def counted():                            # without a length, or with a wrong one
            nonlocal got
            m = await receive()
            got += len(m.get("body") or b"")
            if got > limit:
                raise TooBig
            return m

        async def noted(m):
            nonlocal started
            started = True
            await send(m)
        try:
            await self.app(scope, counted, noted)
        except TooBig:
            if not started:
                await refuse(scope, receive, send)


def too_deep(value, limit: int = MAX_DEPTH) -> bool:
    """Later readers go down one level for every list or object, and give up on thousands."""
    level = [value]
    for _ in range(limit):
        level = [x for v in level if isinstance(v, (dict, list)) for x in (v.values() if isinstance(v, dict) else v)]
        if not level:
            return False
    return any(isinstance(v, (dict, list)) for v in level)
