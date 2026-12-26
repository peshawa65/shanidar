"""`shanidar code` with long work: a conversation, files and command output that are bigger than the model can take in."""
import json

import httpx
import pytest

from shanidar import fitting
from shanidar.cli import code
from test_code_agent import done, scripted, sse, tool_chunk, ui


@pytest.fixture
def proj(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    (root / "big.py").write_text("\n".join(f"def f{i}():\n    return {i}" for i in range(1000)), encoding="utf-8")
    for i in range(12):
        (root / f"m{i}.py").write_text(f"# module {i}\n" + f"name_{i} = 'x'  # some words that take room here\n" * 60 + f"SECRET_NUMBER_{i} = {i}{i}\n")
    return root


# ---- output of commands -------------------------------------------------------------------------------------------------

LOG = [f"compiling module number {n} of the project" for n in range(1, 3001)]
LOG[1499] = "src/a.py:12: TypeError: unsupported operand"
LOG[2100] = "FAILED tests/test_a.py::test_sum - assert 3 == 4"
LOG[-1] = "2 failed, 40 passed"


def test_a_long_output_keeps_its_start_its_errors_and_its_end():
    d = code.digest("\n".join(LOG), 4000, 3)
    assert fitting.weight(d) < 5000 and "3,000 lines, kept as output 3" in d and "read_output with id 3" in d
    assert "    1  compiling module number 1 of" in d and " 1500  src/a.py:12: TypeError" in d and " 2101  FAILED tests" in d and d.endswith(" 3000  2 failed, 40 passed")
    numbers = [int(ln[:5]) for ln in d.splitlines() if ln[:5].strip().isdigit()]
    assert numbers == sorted(set(numbers))                                        # in order, no line twice
    many = code.digest("\n".join(["ok"] * 500 + [f"error number {n}" for n in range(500)] + ["ok"] * 500), 3000, 1)
    assert "(more such lines)" in many and fitting.weight(many) < 4500
    assert "(none)" in code.digest("\n".join(["fine"] * 3000), 2000, 1)


def test_the_rest_of_an_output_can_be_read(proj):
    (proj / "log.py").write_text("for n in range(1, 3001): print('row', n, 'value', n * 7)\n")
    u = ui("y\n")
    ws = code.Workspace(proj, u)
    ws.room = 3000
    import sys
    r = ws.call("run_command", {"command": f'"{sys.executable}" log.py'})
    assert "kept as output 1" in r and "row 1500 " not in r and len(r) < 4500
    part = ws.call("read_output", {"id": 1, "line": 1500})
    assert part.startswith(" 1500  row 1500 value 10500") and "Read on with line" in part and fitting.weight(part) < 3300
    after = int(part.rsplit("line ", 1)[1].rstrip("]"))
    assert ws.call("read_output", {"id": 1, "line": after}).lstrip().startswith(f"{after}  row {after} ")
    assert "has only 3000 lines" in ws.call("read_output", {"id": 1, "line": 9999}) and ws.call("read_output", {"id": 7}).startswith("refused:")
    assert ws.call("read_output", {"id": "x"}).startswith("error:")
    for n in range(12):
        ws.outputs[n + 2] = "x"
    assert u.out.getvalue().count("run it?") == 1                                  # reading on asks nothing: it was approved and runs nothing


def test_read_output_is_offered_only_when_there_is_one(proj):
    import sys
    (proj / "log.py").write_text("print('word ' * 40000)\n")
    sent = []
    s = code.Session(scripted([tool_chunk(1, "run_command", {"command": f'"{sys.executable}" log.py'}), done("ok")], sent), "local/x", proj, ui("y\n"))
    s.send("run it")
    names = [[t["function"]["name"] for t in b["tools"]] for b in sent]
    assert "read_output" not in names[0] and "read_output" in names[1]


# ---- files --------------------------------------------------------------------------------------------------------------

def test_a_long_file_is_read_in_pieces_that_follow_each_other(proj):
    ws = code.Workspace(proj, ui())
    ws.room = 4000
    line, seen = 1, []
    while True:
        r = ws.call("read_file", {"path": "big.py", "offset": line})
        body, _, more = r.partition("\n[This is not the end")
        seen += [ln[7:] for ln in body.splitlines()]
        assert fitting.weight(body) <= 4000
        if not more:
            break
        line = int(more.split("offset ")[1].split(",")[0])
    assert seen == (proj / "big.py").read_text().splitlines()
    assert "has only 2000 lines" in ws.call("read_file", {"path": "big.py", "offset": 5000})
    (proj / "min.js").write_text("x" * 50_000)
    assert "long line, cut" in ws.call("read_file", {"path": "min.js"})


def test_too_many_files_at_once_are_not_cut_to_nothing(proj):
    calls = {"choices": [{"index": 0, "delta": {"tool_calls": [{"index": i, "id": f"c{i}", "type": "function", "function": {
        "name": "read_file", "arguments": json.dumps({"path": f"m{i}.py"})}} for i in range(8)]}, "finish_reason": "tool_calls"}]}
    sent = []
    s = code.Session(scripted([[calls], done("ok")], sent), "local/x", proj, ui())
    s.send("read them")
    results = [m["content"] for m in sent[1]["messages"] if m["role"] == "tool"]
    assert len(results) == 8 and "module 0" in results[0] and results[-1] == f"skipped: {fitting.NO_ROOM}" and not any("[shortened" in r for r in results)


# ---- the conversation ----------------------------------------------------------------------------------------------------

class Real:
    """Counts tokens and refuses what is too long, like llama-server; tells its context like our gateway."""

    def __init__(self, ctx, *replies, tells=True):
        self.ctx, self.replies, self.tells, self.sent, self.refused = ctx, list(replies), tells, [], 0

    def __call__(self, request):
        b = json.loads(request.content)
        tokens = int(fitting.size(b["messages"], b["tools"]) * 0.27)
        if tokens > self.ctx:
            self.refused += 1
            return httpx.Response(400, json={"error": {"message": f"request ({tokens} tokens) exceeds the available context size ({self.ctx} tokens)"}})
        self.sent.append(b)
        end = {"choices": [], "usage": {"prompt_tokens": tokens}, "shanidar": {"context": self.ctx if self.tells else None}}
        return sse(*self.replies.pop(0), end)

    @property
    def http(self):
        return httpx.Client(transport=httpx.MockTransport(self), base_url="http://c")


def check_shape(msgs):
    """What every model API wants: each call followed by exactly its own results."""
    waiting = []
    for m in msgs[1:]:
        if m["role"] == "tool":
            waiting.remove(m["tool_call_id"])
        else:
            assert not waiting
            waiting = [c["id"] for c in m.get("tool_calls") or []]
    assert not waiting and msgs[0]["role"] == "system" and msgs[1]["role"] == "user"


def test_a_long_session_goes_on_and_nothing_the_user_said_is_lost(proj):
    replies = []
    for i in range(12):
        replies += [tool_chunk(i, "read_file", {"path": f"m{i}.py"}), done(f"Module {i} is fine.")]
    m = Real(4096, *replies)
    u = ui()
    s = code.Session(m.http, "local/x", proj, u)
    for i in range(12):
        s.send(f"Please look at module {i}. Remember the word {'apple pear plum fig kiwi lime mango peach grape melon berry date'.split()[i]}.")
    assert m.refused == 0 and u.out.getvalue().count("older steps are sent to it in short") == 1 and "error" not in u.out.getvalue()
    last = m.sent[-1]["messages"]
    for b in m.sent:
        check_shape(b["messages"])
    text = json.dumps(last)
    assert all(w in text for w in ("apple", "fig", "berry", "date"))                # every word of the user, also from dropped steps
    assert "Never guess" in text and "[shortened: the first" not in text           # what was read just now is a whole piece that says where to read on
    assert "read on with offset" in last[-1]["content"]
    full = json.dumps(s.messages)
    assert "SECRET_NUMBER_0 = 00" in full and "[shortened" not in full             # the session itself, and what is saved, is whole
    assert s.meter.ctx == 4096


def test_the_request_at_work_stays_in_view_when_its_own_steps_push_it_out(proj):
    m = Real(4096, done("Hello."), *[tool_chunk(i, "read_file", {"path": f"m{i}.py"}) for i in range(10)], done("Done."))
    s = code.Session(m.http, "local/x", proj, ui())
    s.send("Hi there")
    s.send("Find SECRET_NUMBER in every module and list them")
    last = m.sent[-1]["messages"]
    assert last[1]["content"].startswith("Hi there") and "asked this, which is what you are working on now:]\nFind SECRET_NUMBER" in last[1]["content"]
    assert "SECRET_NUMBER_0 = 00" in last[1]["content"]                             # and what it looked for is kept from the results
    assert m.refused == 0 and s.messages[-1]["content"] == "Done."


def test_a_bigger_context_is_used_as_soon_as_it_is_known(proj):
    m = Real(65_536, *[tool_chunk(i, "read_file", {"path": f"m{i}.py"}) for i in range(10)], done("Done."))
    s = code.Session(m.http, "local/x", proj, ui())
    s.send("read all")
    assert s.meter.ctx == 65_536 and sum("SECRET_NUMBER" in str(x["content"]) for x in m.sent[-1]["messages"] if x["role"] == "tool") == 10
    assert "in short" not in s.ui.out.getvalue()
    s.set_model("local/other")
    assert s.meter.ctx == fitting.UNKNOWN_HERE and code.Meter("openai/x").ctx == fitting.UNKNOWN_PROVIDER


def test_a_model_that_refuses_is_asked_once_more_with_less(proj):
    m = Real(2500, tool_chunk(1, "read_file", {"path": "m1.py"}), tool_chunk(2, "read_file", {"path": "m2.py"}), tool_chunk(3, "read_file", {"path": "m3.py"}), done("Done."), tells=False)
    s = code.Session(m.http, "local/x", proj, ui())
    s.meter.ctx = 32_000                                                            # wrong: it has less
    s.send("read")
    assert m.refused >= 1 and s.meter.ctx == 2500 and s.messages[-1]["content"] == "Done."
    m = Real(50, done("never"))
    s = code.Session(m.http, "local/x", proj, ui())
    s.send("read")
    assert m.refused == 2 and "exceeds the available context size" in s.ui.out.getvalue()      # not for ever


def test_calls_written_as_text_get_numbers_of_their_own(proj):
    text = '{"name": "read_file", "arguments": {"path": "m1.py"}}'
    s = code.Session(scripted([done(text), done(text), done("ok")], []), "local/x", proj, ui())
    s.send("read")
    ids = [m["tool_call_id"] for m in s.messages if m["role"] == "tool"]
    assert len(set(ids)) == 2                                                       # the same number twice mixed up results, and what counts as secret


def test_the_assistant_never_marks_a_conversation_as_a_chat_of_the_web_page(proj):
    """Only such chats can be shared for training (coordinator/training.py)."""
    from shanidar.coordinator import training
    seen = []

    def model(request):
        seen.append(request)
        return sse(*done())
    code.Session(httpx.Client(transport=httpx.MockTransport(model), base_url="http://c"), "community/x", proj, ui("y\n"), yes_reads=True).send("hi")
    assert training.CHAT_HEADER.lower() not in {k.lower() for k in seen[0].headers} and set(json.loads(seen[0].content)) == {"model", "messages", "tools", "stream", "temperature"}


def test_the_gateway_tells_the_context(tmp_path):
    from fastapi.testclient import TestClient

    from test_agents import CHAT_CAPS, fake_worker, headers, make_app
    with TestClient(make_app(tmp_path)) as c:
        h = headers(tmp_path)
        _, t = fake_worker(c, h, CHAT_CAPS, {"message": {"content": "hi"}, "ctx": 9216, "prompt_eval_count": 12})
        r = c.post("/v1/chat/completions", json={"model": "local/llama3.1:8b", "messages": [{"role": "user", "content": "hi"}], "stream": True}, headers=h)
        t.join(5)
    end = [json.loads(ln[6:]) for ln in r.text.splitlines() if ln.startswith("data: {")][-1]
    assert end["shanidar"]["context"] == 9216 and end["usage"]["prompt_tokens"] == 12
