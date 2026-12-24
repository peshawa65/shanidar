"""Long agent histories are shortened to fit the model's context: by rules, only in what is sent, and the user can see it."""
import json

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import agents, contexts
from test_agents import FakeModel, headers, make_app, run_state, tool_call

GOAL = "Compare the files and tell me \u0628\u06d5 \u06a9\u0648\u0631\u062f\u06cc which one is newest. " + "Do it carefully. " * 20


def steps_of(n, chars=3000, calls=1, saved=False):
    """A history of n model steps, each with tool results of this size."""
    out, sid = [], 0
    for i in range(n):
        ids = [f"c{i}_{k}" for k in range(calls)]
        sid += 1
        out.append({"id": sid, "kind": "model", "state": "done", "content": "", "tool": None, "input": None, "data": {"message": {
            "role": "assistant", "content": f"thought {i}", "tool_calls": [{"id": c, "type": "function", "function": {
                "name": "look", "arguments": json.dumps({"n": i})}} for c in ids]}}})
        for c in ids:
            sid += 1
            out.append({"id": sid, "kind": "tool", "state": "done", "tool": "look", "tool_call_id": c, "input": json.dumps({"n": i}),
                        "content": f"RESULT-{c} " + "x" * chars, "data": {"saved": {"n": i + 1}} if saved else {}})
    return out


def check_shape(msgs):
    """What every model API wants: system, one user message, then calls each followed by exactly their own results."""
    assert [m["role"] for m in msgs[:2]] == ["system", "user"] and all(m["role"] in ("assistant", "tool") for m in msgs[2:])
    waiting = []
    for m in msgs[2:]:
        if m["role"] == "assistant":
            assert not waiting
            waiting = [c["id"] for c in m.get("tool_calls") or []]
        else:
            waiting.remove(m["tool_call_id"])
    assert not waiting


@pytest.mark.parametrize("ctx", [2048, 4096, 8192, 32768, 131072])
@pytest.mark.parametrize("n,calls", [(1, 1), (4, 1), (4, 8), (50, 1), (50, 3)])
def test_it_always_fits_and_keeps_what_matters(ctx, n, calls):
    run, steps = {"goal": GOAL}, steps_of(n, calls=calls)
    before = json.dumps(steps)
    msgs, cut = agents.shorten(run, steps, [agents.FINISH], ctx)
    check_shape(msgs)
    assert json.dumps(steps) == before                                          # what is saved never changes
    assert msgs[1]["content"].startswith(GOAL) and msgs[0]["content"] == agents.SYSTEM        # the user's words, whole
    room = (ctx - min(agents.MAX_TOKENS, ctx // 4)) * agents.FULL / agents.TOKENS_PER_CHAR
    smallest = 2500 + 450 * calls                                                # the fixed part and the start of each last result
    assert agents._size(msgs, [agents.FINISH]) <= max(room, smallest + len(GOAL))
    assert msgs[-1]["content"].startswith((f"RESULT-c{n - 1}_", "[shortened: the first"))
    if agents._size(agents._messages(run, steps), [agents.FINISH]) <= room:
        assert cut is None and msgs == agents._messages(run, steps)             # nothing is lost needlessly
    else:
        assert cut


def test_the_oldest_goes_first_and_the_last_steps_stay_whole():
    steps = steps_of(10, saved=True)
    msgs, cut = agents.shorten({"goal": "g"}, steps, [], 12_000)
    results = [m["content"] for m in msgs if m["role"] == "tool"]
    short = [r.startswith("[shortened: look(") for r in results]
    assert short == sorted(short, reverse=True) and 0 < sum(short) <= 7 and not any(short[-3:])
    assert "3,012 characters" in results[0] and "read_result with id 1" in results[0] and "RESULT-c0_0" in results[0]
    assert cut["steps"] == 0 and cut["results"] == sum(short) == len(cut["step_ids"])
    msgs, cut = agents.shorten({"goal": "g"}, steps_of(50), [], 8192)
    assert cut["steps"] > 0 and f"[Your first {cut['steps']} steps, shortened" in msgs[1]["content"] and "thought" in msgs[1]["content"]
    harder = agents.shorten({"goal": "g"}, steps_of(50), [], 8192, harder=True)[0]
    assert agents._size(harder, []) < agents._size(msgs, [])


def test_the_count_of_tokens_is_measured():
    steps = steps_of(2)
    assert agents._tokens_per_char(steps) == agents.TOKENS_PER_CHAR
    steps[2]["data"].update(usage={"prompt_tokens": 4000}, prompt_chars=5000)
    assert agents._tokens_per_char(steps) == 0.8
    steps[2]["data"].update(usage={"prompt_tokens": 9}, prompt_chars=5000)         # nonsense (some servers count only what is new)
    assert agents._tokens_per_char(steps) == 0.15


def test_a_shortened_result_may_be_read_again():
    """Reading what was shortened is a new lookup, so writing in the same breath is held back like the first time."""
    steps = steps_of(3)
    key = agents._lookup_key("look", {"n": 0})
    assert key in agents._seen_before(steps)
    note = {"id": 99, "kind": "note", "state": "done", "tool": None, "input": None, "content": "", "data": {"shortened": {"step_ids": [2]}}}
    assert key not in agents._seen_before([*steps[:4], note, *steps[4:]])


@pytest.mark.parametrize("error,answer", [
    ("llama-server 400: request (5210 tokens) exceeds the available context size (4096 tokens), try increasing it", (True, 4096)),
    ("openai: This model's maximum context length is 128000 tokens. However, your messages resulted in 130000 tokens.", (True, 128000)),
    ("anthropic: prompt is too long: 210000 tokens > 200000 maximum", (True, None)),
    ("the model took too long", (False, None)), ("no trusted computer has 'x' right now", (False, None)), (None, (False, None)),
    ("context size 5", (True, None))])
def test_errors_that_mean_too_long(error, answer):
    assert contexts.too_long(error) == answer


def test_sizes_come_from_the_pcs_that_could_answer(tmp_path):
    with TestClient(make_app(tmp_path)) as c:
        h, conn = headers(tmp_path), c.app.state.db.conn
        bob = c.post("/users", json={"name": "bob"}, headers=h).json()
        bh = {"Authorization": f"Bearer {bob['api_key']}"}
        caps = {"job_types": ["chat"], "models": ["m:1b"], "vram_gb": 8, "ram_gb": 16}
        mine = c.post("/workers/register", json={"name": "mine", "caps": caps}, headers=h).json()
        c.post("/workers/register", json={"name": "bobs", "caps": caps}, headers=bh)
        me, his = (conn.execute("SELECT id FROM workers WHERE name = ?", (n,)).fetchone()[0] for n in ("mine", "bobs"))
        conn.execute("UPDATE workers SET state = 'online'")
        known = lambda user, model, private=False: contexts.known(conn, user, model, private)  # noqa: E731
        assert known(1, "local/m:1b") is None and contexts.assumed("local/m:1b") == 4096 and contexts.assumed("openai/x") == 32_000
        contexts.note(conn, me, "m:1b", 16_384)
        contexts.note(conn, his, "m:1b", 8192)
        assert known(1, "local/m:1b") == 16_384 and known(bob["id"], "local/m:1b") == 8192
        assert known(1, "community/m:1b") == 8192                                 # either PC may answer: the smaller one counts
        assert known(1, "community/m:1b", True) == 16_384                          # private: never on bob's PC
        conn.execute("UPDATE workers SET state = 'offline' WHERE id = ?", (his,))
        assert known(1, "community/m:1b") == 16_384
        for odd in (None, 5, 10**12, "8192", True, 8192.0, [1]):
            contexts.note(conn, me, "m:1b", odd)
        assert known(1, "local/m:1b") == 16_384 and mine["token"]
        contexts.note(conn, 0, "openai/x", 128_000)
        assert known(1, "openai/x") == 128_000 and known(1, "openai/y") is None


def test_a_worker_reports_the_size_with_its_answer(tmp_path):
    from test_agents import CHAT_CAPS, fake_worker
    with TestClient(make_app(tmp_path)) as c:
        h = headers(tmp_path)
        _, t = fake_worker(c, h, CHAT_CAPS, {"message": {"content": "hi"}, "ctx": 9216})
        r = c.post("/v1/chat/completions", json={"model": "local/llama3.1:8b", "messages": [{"role": "user", "content": "hi"}]}, headers=h)
        t.join(5)
        assert r.status_code == 200 and contexts.known(c.app.state.db.conn, 1, "local/llama3.1:8b", True) == 9216


class Small(FakeModel):
    """Refuses what is too long, like llama-server, and counts tokens like a real one."""

    def __init__(self, ctx, *replies):
        super().__init__(*replies)
        self.ctx, self.refused = ctx, 0

    async def __call__(self, model, messages, tools, stop):
        size = int(len(json.dumps([messages, tools], ensure_ascii=False)) * 0.5)
        if size > self.ctx:
            self.refused += 1
            return None, f"llama-server 400: request ({size} tokens) exceeds the available context size ({self.ctx} tokens)"
        reply, err = await super().__call__(model, messages, tools, stop)
        if reply:
            reply = {**reply, "usage": {"prompt_tokens": size, "completion_tokens": 5}}
        return reply, err


def test_a_long_run_finishes_and_the_user_sees_what_happened(tmp_path, monkeypatch):
    async def look(app, run, user, tool_id, args, step_id, stop, existing_job=None, room=None):
        return f"RESULT-{args['n']} " + "y" * 3500, {}
    monkeypatch.setattr(agents, "run_tool", look)
    fake = Small(4096, *[tool_call("run_python", {"n": i}, i) for i in range(12)], tool_call("finish", {"answer": "done"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        run = c.post("/agents", json={"goal": GOAL, "model": "local/x", "max_steps": 20}, headers=h).json()
        done = run_state(c, h, run["id"], timeout=30)
    assert done["state"] == "succeeded" and done["steps_used"] == 13 and fake.refused <= 1
    tools = [s for s in done["steps"] if s["kind"] == "tool"]
    assert len(tools) == 12 and all(len(s["content"]) > 3500 for s in tools)                     # everything is still saved
    [note] = [s for s in done["steps"] if s["kind"] == "note"]                                   # one note, kept up to date
    assert "Older steps were shortened" in note["content"] and "still saved here" in note["content"]
    assert note["data"]["shortened"]["results"] + note["data"]["shortened"]["steps"] >= 8
    for call in fake.calls:
        check_shape(call["messages"])
        assert call["messages"][1]["content"].startswith(GOAL.strip())
    assert "RESULT-11" in fake.calls[-1]["messages"][-1]["content"]


def test_a_model_with_known_room_loses_nothing(tmp_path, monkeypatch):
    async def look(*a, **kw):
        return "y" * 3500, {}
    monkeypatch.setattr(agents, "run_tool", look)
    monkeypatch.setattr(contexts, "known", lambda *a: 65_536)
    fake = Small(65_536, *[tool_call("run_python", {"n": i}, i) for i in range(12)], tool_call("finish", {"answer": "done"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        done = run_state(c, h, c.post("/agents", json={"goal": GOAL, "model": "local/x"}, headers=h).json()["id"], timeout=30)
    assert done["state"] == "succeeded" and not [s for s in done["steps"] if s["kind"] == "note"] and fake.refused == 0
    assert sum("yyy" in str(m["content"]) for m in fake.calls[-1]["messages"]) == 12


def test_a_model_that_never_has_room_fails_with_its_own_words(tmp_path):
    fake = Small(10, tool_call("finish", {"answer": "x"}))
    with TestClient(make_app(tmp_path, fake)) as c:
        h = headers(tmp_path)
        done = run_state(c, h, c.post("/agents", json={"goal": GOAL, "model": "local/x"}, headers=h).json()["id"])
    assert done["state"] == "failed" and "exceeds the available context size" in done["error"] and fake.refused == 2           # one more try, not a loop


def test_ollama_says_how_much_fits(monkeypatch):
    from shanidar.worker import runners

    class R:
        def json(self):
            return {"models": [{"name": "other:1b", "context_length": 1}, {"name": "m:latest", "context_length": 8192}]}
    monkeypatch.setattr(runners.httpx, "get", lambda *a, **kw: R())
    assert runners.ollama_context("m") == 8192 and runners.ollama_context("n") is None
    monkeypatch.setattr(runners.httpx, "get", lambda *a, **kw: 1 / 0)
    assert runners.ollama_context("m") is None


def test_a_custom_providers_size_counts_only_for_its_owner(tmp_path):
    from shanidar.coordinator import contexts
    from shanidar.coordinator.db import Database
    conn = Database(tmp_path / "shanidar.db").conn
    contexts.init(conn)
    contexts.note(conn, contexts.provider_id("custom/m", 7), "custom/m", 2048)
    assert contexts.known(conn, 7, "custom/m", False) == 2048
    assert contexts.known(conn, 8, "custom/m", False) is None
    contexts.note(conn, contexts.provider_id("openai/m", 7), "openai/m", 9000)            # the same for everybody
    assert contexts.known(conn, 8, "openai/m", False) == 9000


# ---------- what real models did wrong (2026-12-24, llama3.1:8b, qwen2.5:7b and qwen3:4b with 4,096 tokens) ----------

def reads(*names, offset=None):
    return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
        {"id": f"c-{n}-{offset!r}", "type": "function", "function": {"name": "read_workspace_file", "arguments": json.dumps(
            {"name": n, **({"offset": offset} if offset else {})})}} for n in names]}}],
        "usage": {"prompt_tokens": 620, "completion_tokens": 40}}                     # as measured: about 0.24 tokens a character


def says(text, tokens=20):
    return {"choices": [{"message": {"role": "assistant", "content": text}}], "usage": {"prompt_tokens": 900, "completion_tokens": tokens}}


@pytest.fixture()
def notes_run(tmp_path):
    """Runs an agent with eight files of 2,700 characters, a code word in the middle of each."""
    def start(*replies):
        fake = FakeModel(*replies)
        with TestClient(make_app(tmp_path, fake)) as c:
            h = headers(tmp_path)
            ws = c.get("/files/workspaces", headers=h).json()[0]["id"]
            for i in range(1, 9):
                c.post(f"/files/workspaces/{ws}/upload", params={"name": f"note-{i}.txt"}, headers=h,
                       content=("Nothing new was decided. " * 54 + f"The code word of note {i} is word{i}. " + "Nothing new was decided. " * 54).encode())
            run = c.post("/agents", json={"goal": "Each note has one code word. List them.", "model": "local/x", "tools": [f"workspace:{ws}"]},
                         headers=h).json()
            return run_state(c, h, run["id"], timeout=30), fake
    return start


def test_too_many_files_at_once_are_not_cut_to_nothing(notes_run):
    """It asked for all eight in one step. Each used to be cut to its first lines, and it answered nonsense."""
    names = [f"note-{i}.txt" for i in range(1, 9)]
    done, fake = notes_run(reads(*names), says("note 1 is word1"), reads("note-2.txt", offset=0), tool_call("finish", {"answer": "ok"}))
    tools = [s for s in done["steps"] if s["kind"] == "tool"]
    whole = [s for s in tools[:8] if "the whole file" in s["content"]]
    assert 1 <= len(whole) < 8 and all(agents.NO_ROOM in s["content"] for s in tools[len(whole):8])
    assert "[shortened: the first" not in json.dumps(fake.calls[1]["messages"])                    # what it got, it got whole
    assert fake.calls[2]["messages"][-1]["content"] == agents.NUDGE_GO_ON                          # its notes weren't taken for the answer
    assert done["answer"] == "ok" and tools[8]["state"] == "done"


def test_what_is_kept_of_a_result_is_what_the_goal_asks_for(notes_run):
    done, fake = notes_run(*[reads(f"note-{i}.txt") for i in range(1, 9)], tool_call("finish", {"answer": "ok"}))
    last = json.dumps(fake.calls[-1]["messages"])
    assert all(f"The code word of note {i} is word{i}." in last for i in range(1, 9)) and "Never guess" in last


@pytest.mark.parametrize("goal,text,kept", [
    ("What did sensor 317 measure?", "\n".join(f"sensor {i}: {i * 7}" for i in range(600)), "sensor 317: 2219"),
    ("\u0648\u0634\u06d5\u06cc \u0646\u0647\u06ce\u0646\u06cc \u0686\u06cc\u06cc\u06d5\u061f", "\u0647\u06cc\u0686 \u0646\u06cc\u06cc\u06d5. " * 80 + "\u0648\u0634\u06d5\u06cc \u0646\u0647\u06ce\u0646\u06cc \u0628\u0631\u06cc\u062a\u06cc\u06cc\u06d5 \u0644\u06d5 \u0634\u0627\u062e.", "\u0634\u0627\u062e"),
    ("unrelated", "It starts like this. Then it goes on.", "It starts like this."), ("x", "", "")])
def test_gist(goal, text, kept):
    gist = agents._gist(text, goal)
    assert kept in gist and len(gist) <= agents.GIST_CHARS + 20


def test_an_offset_from_another_file_is_ignored(notes_run):
    """It carried "offset 2722" from the first file over to the next ones, and saw only their last characters."""
    done, _ = notes_run(reads("note-1.txt"), reads("note-2.txt", offset="2700"), reads("note-2.txt", offset=2700), tool_call("finish", {"answer": "ok"}))
    first, second, third = [s["content"] for s in done["steps"] if s["kind"] == "tool"]
    assert "the whole file" in first and "the whole file" in second and "characters 2700-" in third


def test_an_empty_reply_is_asked_again(notes_run):
    """Ollama drops a tool call whose JSON it can't read, and hands over nothing at all."""
    done, fake = notes_run(says("", 61), tool_call("finish", {"answer": "ok"}))
    assert done["answer"] == "ok" and fake.calls[1]["messages"][-1]["content"] == agents.NUDGE_EMPTY
    done, _ = notes_run(says("", 61), says("", 61), says("", 61))
    assert done["state"] == "failed" and done["error"] == agents.EMPTY_ANSWER


def test_a_reply_that_was_cut_off_is_no_answer(notes_run):
    """qwen3:4b thought out loud until the limit, and that was handed to the user as the answer."""
    done, fake = notes_run(says("Okay, let me think. " * 300, agents.MAX_TOKENS), tool_call("finish", {"answer": "ok"}))
    assert done["answer"] == "ok" and fake.calls[1]["messages"][-1]["content"] == agents.NUDGE_LONG
    done, _ = notes_run(*[says("Okay, let me think. " * 300, agents.MAX_TOKENS)] * 2)
    assert done["state"] == "failed" and done["error"] == agents.CUT_OFF and done["answer"] is None


def test_pieces_are_whole_lines_that_fit_and_follow_each_other():
    """A piece that began in the middle of a line showed a value without its name, and the model answered with it. And one that was cut to
    fit still told the offset after the uncut piece, so the text in between was never seen."""
    from shanidar.coordinator import files
    text = "\n".join(f"sensor {i}: {i * 7919}" for i in range(600))
    for room in (None, 6000, 3000, 900):
        off, got = 0, []
        while off < len(text):
            part = files.piece(text, off, room)
            assert part.startswith("sensor ") and (off + len(part) == len(text) or part.endswith("\n"))
            assert len(part) <= files.READ_CHUNK and (room is None or files.weight(part) <= max(room, files.weight(part[:601])))
            got.append(part)
            off += len(part)
        assert "".join(got) == text
    assert len(files.piece("x" * 9000, 0, None)) == files.READ_CHUNK                              # one endless line still goes on
    assert files.weight("abc") == 3 and files.weight("123") == 7 and files.weight("\u0634\u0627\u062e") == 7
