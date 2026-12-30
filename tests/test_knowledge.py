"""Knowledge: answers from your own documents, with citations, honest "not found", private routing."""
import asyncio
import hashlib
import json
import math
import re
import threading

import pytest
from fastapi.testclient import TestClient

from shanidar.coordinator import agents, files, knowledge
from shanidar.coordinator.app import create_app

STOP = {"the", "a", "an", "is", "are", "of", "on", "in", "to", "and", "what", "when", "which", "how", "do", "does",
        "i", "we", "our", "it", "be", "for", "at", "by", "with", "search_query:", "search_document:"}


def bow(text: str, dims: int = 256) -> list[float]:
    """A deterministic stand-in for an embedding model: hashed bag of words (shared words -> similar vectors)."""
    v = [0.0] * dims
    for w in re.findall(r"[a-z0-9_:]+", text.lower()):
        if w not in STOP:
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % dims] += 1.0
    return v


def pdf(pages: list[str]) -> bytes:
    """A small, valid PDF with real text on each page (Helvetica), so pypdf can read it back."""
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", None, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    kids = []
    for text in pages:
        stream = "BT /F1 11 Tf 50 750 Td " + " ".join(
            f"({line}) Tj 0 -14 Td" for line in text.replace("(", "").replace(")", "").splitlines()) + " ET"
        objs.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")
        objs.append(f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
                    f"/Contents {len(objs)} 0 R >>")
        kids.append(len(objs))
    objs[1] = f"<< /Type /Pages /Kids [{' '.join(f'{k} 0 R' for k in kids)}] /Count {len(kids)} >>"
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return out


NOTES = """# Clinic meeting, 3 December

## Opening hours
The clinic is closed on Fridays. On Saturdays it opens at 9 and closes at 1.

## Vaccines
The flu vaccine arrives on 12 December. Nurse Shilan keeps the cold-chain log.
"""
CSV = "medicine,stock,reorder_at\nparacetamol,120,50\namoxicillin,8,20\nsalbutamol,30,10\n"
PDF_PAGES = ["Hand hygiene policy\nWash hands for twenty seconds.", "Sterilisation\nAutoclave cycles run at 134 degrees."]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(knowledge, "MIN_SCORE", 0.3)   # the threshold belongs to the embedder; this is the fake one's
    app = create_app(tmp_path, sweep=False)
    with TestClient(app) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        calls = {"embed": [], "model": []}

        async def fake_embed(texts, kind):
            calls["embed"].append((kind, list(texts)))
            return [bow(t) for t in texts]

        async def fake_model(model, messages, tools, stop):
            calls["model"].append(messages)
            prompt = messages[-1]["content"]
            q = prompt.rsplit("Question:", 1)[-1].lower()
            m = re.search(r"\[(\d+)\] \([^)]*\)\n([^\[]*)", prompt)
            if "autoclave" in q or "sterilis" in q:
                n = re.search(r"\[(\d+)\] \(policies\.pdf, page 2\)", prompt).group(1)
                ans = f"Autoclave cycles run at 134 degrees [{n}]."
            elif "parking" in q:
                ans = "This isn't in your documents."
            else:
                ans = f"{m.group(2).strip().splitlines()[-1]} [{m.group(1)}]"
            return {"choices": [{"message": {"role": "assistant", "content": ans}}], "shanidar": {"model": model}}, None

        app.state.knowledge_embed = fake_embed
        app.state.agent_model = fake_model
        yield c, app, admin, calls


def user_of(app, name="admin"):
    return dict(app.state.db.conn.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchone())


def add_files(app, user, ws, items):
    conn, root = app.state.db.conn, app.state.storage.root
    for name, data in items.items():
        if isinstance(data, str):
            files.save_text(conn, root, user, ws, name, data, conflict="replace")
        else:
            tmp = files._tmp(root, user["id"])
            tmp.write_bytes(data)
            files.store(conn, root, user, ws, name, tmp, len(data), hashlib.sha256(data).hexdigest(), "replace")


def make_collection(c, app, admin):
    u = user_of(app)
    files._ready(app.state)
    ws = files.workspaces(app.state.db.conn, u)[0]
    add_files(app, u, ws, {"meeting notes.md": NOTES, "stock.csv": CSV, "policies.pdf": pdf(PDF_PAGES),
                           "photo.jpg": b"\xff\xd8\xff"})
    col = c.post("/knowledge", json={"name": "Clinic", "workspace_id": ws["id"]}, headers=admin).json()
    done = c.post(f"/knowledge/{col['id']}/index", params={"wait": "true"}, headers=admin).json()
    return u, ws, done


# ---- reading and cutting ------------------------------------------------------------------------------------------

def test_pdf_csv_and_markdown_are_read():
    pages = knowledge.extract("policies.pdf", pdf(PDF_PAGES))
    assert [loc for loc, _ in pages] == ["page 1", "page 2"] and "134 degrees" in pages[1][1]
    rows = knowledge.extract("stock.csv", CSV.encode())
    assert rows[0][0] == "rows 2-4" and "medicine: amoxicillin; stock: 8; reorder_at: 20" in rows[0][1]
    with pytest.raises(knowledge.KnowledgeError, match="isn't read yet"):
        knowledge.extract("x.jpg", b"")
    with pytest.raises(knowledge.KnowledgeError, match="no text"):
        knowledge.extract("scan.pdf", pdf([""]))
    with pytest.raises(knowledge.KnowledgeError, match="couldn't be read"):
        knowledge.extract("broken.pdf", b"%PDF-1.4 garbage")


def drawn_pdf(drawn: str) -> bytes:
    """A PDF that stores the shapes of its letters, in the order they stand on the page from left to right, like many programs do."""
    codes = "".join(f"<{i:02x}> <{ord(ch):04x}>\n" for i, ch in enumerate(drawn, 0x21))
    cmap = ("/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapName /X def /CMapType 2 def\n1 begincodespacerange\n<00> <ff>\n"
            f"endcodespacerange\n{len(drawn)} beginbfchar\n{codes}endbfchar\nendcmap end end")
    text = "".join(f"{i:02x}" for i in range(0x21, 0x21 + len(drawn)))
    stream = f"BT /F1 11 Tf 50 750 Td <{text}> Tj ET"
    objs = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [5 0 R] /Count 1 >>",
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /ToUnicode 6 0 R >>",
            f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream",
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents 4 0 R >>",
            f"<< /Length {len(cmap)} >>\nstream\n{cmap}\nendstream"]
    out, offsets = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    xref = len(out)
    out += "xref\n0 7\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offsets)
    return (out + f"trailer\n<< /Size 7 /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n").encode()


KURDISH = "\u06a9\u0648\u0631\u062f\u0633\u062a\u0627\u0646"                             # "Kurdistan", as people type it
KURDISH_SHAPES = "\ufb90\ufeee\ufead\ufea9\ufeb3\ufe98\ufe8e\ufee5"                      # the same word as shapes
SALAM, SALAM_SHAPES = "\u0633\u0644\u0627\u0645", "\ufeb3\ufefc\ufee1"                    # with the lam-alef ligature


@pytest.mark.parametrize("shapes,word", [(KURDISH_SHAPES, KURDISH), (SALAM_SHAPES, SALAM)])
def test_kurdish_and_arabic_pdfs_are_read_as_the_letters_people_type(shapes, word):
    from pypdf import PdfReader
    data = drawn_pdf(shapes[::-1])
    raw = PdfReader(__import__("io").BytesIO(data)).pages[0].extract_text()
    assert knowledge.FORMS.search(raw) and word not in raw                       # the PDF really stores shapes
    assert knowledge.extract("a.pdf", data)[0][1].strip() == word


def test_only_the_shapes_of_letters_are_changed():
    for same in ("\ufb01ne x\u00b2 \u00bd \u2122 \u2460 \uff21", KURDISH, "\u064a\u0654", "a \u064b", "\ufd3e1\ufd3f"):    # NFKC on everything would change these
        assert knowledge.letters(same) == same
    assert knowledge.letters(f"H\u2082O {KURDISH_SHAPES} 5 m\u00b2") == f"H\u2082O {KURDISH} 5 m\u00b2"
    assert knowledge.letters("\ufeb3\ufe77\ufefc\ufee1") == "\u0633\u064e\u0644\u0627\u0645"            # a vowel sign doesn't split the word


def test_files_read_by_an_earlier_version_are_marked_and_read_again_only_when_asked(env):
    c, app, admin, calls = env
    u, ws, done = make_collection(c, app, admin)
    add_files(app, u, ws, {"kurdish.pdf": drawn_pdf(KURDISH_SHAPES[::-1])})
    index = lambda: c.post(f"/knowledge/{done['id']}/index", params={"wait": "true"}, headers=admin).json()  # noqa: E731
    index()
    conn = app.state.db.conn                                      # now make the database what the earlier version left
    fid = conn.execute("SELECT id FROM files WHERE name = 'kurdish.pdf'").fetchone()[0]
    conn.execute("UPDATE knowledge_chunks SET text = ? WHERE file_id = ?", (KURDISH_SHAPES, fid))
    conn.execute("UPDATE knowledge_chunks SET text = text || ? WHERE file_id != ?", ("\ufd3e", fid))       # a sign that stays as it is
    conn.execute("ALTER TABLE knowledge_files DROP COLUMN reread")
    conn.commit()
    app.state.knowledge_ready = False
    calls["embed"].clear()
    seen = c.get(f"/knowledge/{done['id']}", headers=admin).json()
    assert seen["files_to_reread"] == 1 and calls["embed"] == []                                         # told, not done
    assert {f["name"]: f["note"] for f in seen["file_list"] if f["reread"]} == {"kurdish.pdf": knowledge.REREAD}
    after = index()
    assert after["files_to_reread"] == 0 and len(calls["embed"]) == 1                                     # only that file
    assert conn.execute("SELECT text FROM knowledge_chunks WHERE file_id = ?", (fid,)).fetchone()[0].strip() == KURDISH
    calls["embed"].clear()
    index()
    assert calls["embed"] == []


def test_chunks_keep_their_heading_and_overlap():
    chunks = knowledge.chunk([("", NOTES)])
    assert any(loc == "Opening hours" and "closed on Fridays" in t for loc, t in chunks)
    assert any(loc == "Vaccines" and "flu vaccine" in t for loc, t in chunks)
    long = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(12))
    parts = knowledge.chunk([("page 3", long)], size=500, overlap=80)
    assert len(parts) > 3 and all(len(t) <= 500 + 100 for _, t in parts) and all(l == "page 3" for l, _ in parts)
    assert parts[1][1][:40] in parts[0][1]                           # consecutive chunks overlap
    giant = knowledge.chunk([("", "x" * 2500)], size=1000)
    assert len(giant) >= 3                                            # one enormous "sentence" is still cut


# ---- the API ------------------------------------------------------------------------------------------------------

def test_index_reads_supported_files_and_reports_the_rest(env):
    c, app, admin, calls = env
    _, _, done = make_collection(c, app, admin)
    assert done["state"] == "ready" and done["files"] == 4 and done["files_indexed"] == 3 and done["chunks"] >= 4
    status = {f["name"]: (f["status"], f["note"]) for f in done["file_list"]}
    assert status["photo.jpg"][0] == "skipped" and "isn't read yet" in status["photo.jpg"][1]
    assert all(kind == "document" for kind, _ in calls["embed"])


def test_retrieval_finds_the_right_chunk_and_answers_cite_it(env):
    c, app, admin, calls = env
    _, _, done = make_collection(c, app, admin)
    resp = c.post(f"/knowledge/{done['id']}/ask", json={"question": "When is the clinic closed?"}, headers=admin)
    assert resp.status_code == 200, resp.text
    r = resp.json()
    assert r["found"] is True and "Fridays" in r["answer"] and re.search(r"\[\d\]", r["answer"])
    top = r["citations"][0]
    assert top["file"] == "meeting notes.md" and "Opening hours" in top["loc"] and "closed on Fridays" in top["excerpt"]
    assert set(top) == {"n", "file_id", "file", "loc", "score", "excerpt", "cited"} and top["cited"] is True
    r = c.post(f"/knowledge/{done['id']}/ask", json={"question": "Autoclave sterilisation temperature?"},
               headers=admin).json()
    cited = [x for x in r["citations"] if x["cited"]]
    assert "134" in r["answer"] and cited[0]["file"] == "policies.pdf" and cited[0]["loc"] == "page 2"
    assert calls["embed"][-1][0] == "query"


def test_not_found_is_honest(env):
    c, app, admin, calls = env
    _, _, done = make_collection(c, app, admin)
    before = len(calls["model"])
    r = c.post(f"/knowledge/{done['id']}/ask", json={"question": "What is the capital of Peru?"}, headers=admin).json()
    assert r == {"answer": knowledge.NOT_FOUND, "found": False, "citations": [], "model": None}
    assert len(calls["model"]) == before                             # nothing relevant: no model call, no guessing
    r = c.post(f"/knowledge/{done['id']}/ask", json={"question": "Clinic parking rules on Saturdays?"},
               headers=admin).json()                                   # retrieval finds "clinic", the model says no
    assert r["found"] is False and r["citations"] == [] and "isn't in your documents" in r["answer"]


def test_incremental_reindex(env):
    c, app, admin, calls = env
    u, ws, done = make_collection(c, app, admin)
    calls["embed"].clear()
    again = c.post(f"/knowledge/{done['id']}/index", params={"wait": "true"}, headers=admin).json()
    assert calls["embed"] == [] and again["chunks"] == done["chunks"]            # nothing changed: nothing embedded
    add_files(app, u, ws, {"stock.csv": CSV + "ibuprofen,5,40\n"})
    c.post(f"/knowledge/{done['id']}/index", params={"wait": "true"}, headers=admin)
    assert len(calls["embed"]) == 1 and "ibuprofen" in " ".join(calls["embed"][0][1])   # only the changed file
    f = app.state.db.conn.execute("SELECT * FROM files WHERE name = 'policies.pdf'").fetchone()
    files.delete_file(app.state.db.conn, app.state.storage.root, dict(f))
    after = c.post(f"/knowledge/{done['id']}/index", params={"wait": "true"}, headers=admin).json()
    assert "policies.pdf" not in {x["name"] for x in after["file_list"]}
    assert not app.state.db.conn.execute("SELECT 1 FROM knowledge_chunks WHERE file_id = ?", (f["id"],)).fetchone()


def test_another_users_collection_is_a_404(env):
    c, app, admin, _ = env
    _, ws, done = make_collection(c, app, admin)
    bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=admin).json()['api_key']}"}
    cid = done["id"]
    assert c.get(f"/knowledge/{cid}", headers=bob).status_code == 404
    assert c.post(f"/knowledge/{cid}/ask", json={"question": "closed?"}, headers=bob).status_code == 404
    assert c.post(f"/knowledge/{cid}/index", headers=bob).status_code == 404
    assert c.delete(f"/knowledge/{cid}", headers=bob).status_code == 404
    assert c.post("/knowledge", json={"name": "mine", "workspace_id": ws["id"]}, headers=bob).status_code == 404
    assert c.get("/knowledge", headers=bob).json() == []


def test_limits_and_validation(env, monkeypatch):
    c, app, admin, _ = env
    monkeypatch.setattr(knowledge, "MAX_CHUNKS", 2)
    _, ws, done = make_collection(c, app, admin)
    errs = [f for f in done["file_list"] if f["status"] == "error"]
    assert errs and "over the limit" in errs[0]["note"] and done["chunks"] <= 2
    assert c.post("/knowledge", json={"name": "Clinic", "workspace_id": ws["id"]}, headers=admin).status_code == 409
    empty = c.post("/knowledge", json={"name": "Empty", "workspace_id": ws["id"]}, headers=admin).json()
    assert c.post(f"/knowledge/{empty['id']}/ask", json={"question": "x"}, headers=admin).status_code == 409
    assert c.delete(f"/knowledge/{empty['id']}", headers=admin).json()["deleted"] is True


# ---- privacy ----------------------------------------------------------------------------------------------------------

def test_answers_and_embeddings_stay_on_trusted_or_own_pcs(env, monkeypatch):
    c, app, admin, _ = env
    _, _, done = make_collection(c, app, admin)
    seen = {}
    real = agents.call_model

    async def spy(*a, **kw):
        seen.update(kw)
        return await real(*a, **kw)
    monkeypatch.setattr(agents, "call_model", spy)
    c.post(f"/knowledge/{done['id']}/ask", json={"question": "When is the clinic closed?"}, headers=admin)
    assert seen["private"] is True

    # the real embeddings route: a volunteer's PC never gets the job, a trusted PC does
    del app.state.knowledge_embed
    caps = {"job_types": ["embed"], "models": ["nomic-embed-text"], "isolation": "vm",
            "sandbox_engine": {"backend": "cpu", "models": ["nomic-embed-text"]}}
    bob = {"Authorization": f"Bearer {c.post('/users', json={'name': 'bob'}, headers=admin).json()['api_key']}"}
    vol = {"Authorization": f"Bearer {c.post('/workers/register', json={'name': 'v', 'caps': caps}, headers=bob).json()['token']}"}
    trusted = {"Authorization": f"Bearer {c.post('/workers/register', json={'name': 't', 'caps': caps}, headers=admin).json()['token']}"}
    got = {}

    def workers():
        for _ in range(400):
            assert c.post("/worker/lease", params={"wait": 0}, headers=vol).status_code == 204
            r = c.post("/worker/lease", params={"wait": 0}, headers=trusted)
            if r.status_code == 200:
                got["job"] = r.json()
                c.post(f"/worker/jobs/{r.json()['id']}/complete", headers=trusted,
                       json={"result": {"embeddings": [[1.0, 0.0]], "prompt_eval_count": 3, "dimensions": 2}})
                return
    t = threading.Thread(target=workers, daemon=True)
    t.start()
    vecs = c.portal.call(knowledge.embed, app, user_of(app), ["clinic notes"], "document")
    t.join(10)
    assert vecs == [[1.0, 0.0]] and c.get(f"/jobs/{got['job']['id']}", headers=admin).json()["classification"] == "private"
    assert got["job"]["spec"]["input"] == ["search_document: clinic notes"]       # nomic's task prefix


# ---- the agent tool -------------------------------------------------------------------------------------------------

def test_search_knowledge_agent_tool(env):
    c, app, admin, _ = env
    u, _, done = make_collection(c, app, admin)
    conn = app.state.db.conn
    tool = f"knowledge:{done['id']}"
    assert any(t["id"] == tool for t in agents.available_tools(conn, u))
    schemas, names = agents.tool_schemas(conn, u, [tool])
    assert names["search_knowledge"] == "knowledge"
    out = json.loads(c.portal.call(knowledge.agent_call, app, u, [done["id"]], {"query": "when is the clinic closed"}))
    assert out["results"][0]["source"].startswith("meeting notes.md") and "Fridays" in out["results"][0]["text"]
    cls, _ = agents.sandbox_placement({"tools": ["run_python", tool]}, {"image": "i", "cpus": 1, "memory_mb": 512})
    assert cls == "private"                                          # a run that reads documents keeps its code private
    bob = user_of(app, "admin") | {"id": 999}
    with pytest.raises(Exception):
        agents.tool_schemas(conn, bob, [tool])                      # someone else's collection: refused


def test_cli_create_index_ask(env, capsys):
    from shanidar.cli import main as cli
    c, app, admin, _ = env
    u = user_of(app)
    files._ready(app.state)
    ws = files.workspaces(app.state.db.conn, u)[0]
    add_files(app, u, ws, {"meeting notes.md": NOTES})

    class Admin:
        def request(self, method, path, **kw):
            kw.pop("timeout", None)
            return c.request(method, path, headers=admin, **kw)
    cli.main(["knowledge", "create", "Clinic", "--workspace", ws["name"]], client=Admin())
    cli.main(["knowledge", "index", "Clinic"], client=Admin())
    out = capsys.readouterr().out
    assert "ready: 1 of 1 files" in out
    cli.main(["knowledge", "ask", "Clinic", "When is the clinic closed?"], client=Admin())
    out = capsys.readouterr().out
    assert "Fridays" in out and "Sources:" in out and "meeting notes.md, Opening hours" in out


# ---- fast, and never in other people's way ------------------------------------------------------------------------------

def test_scores_are_the_same_as_the_plain_sum():
    """vectors.scores can be replaced by a faster library: this is what it has to match."""
    import array
    import math
    import random

    from shanidar.coordinator import vectors
    rng = random.Random(3)
    vecs = [[rng.gauss(0, 1) for _ in range(96)] for _ in range(300)]
    stored = [vectors.unit(v) for v in vecs]
    assert all(abs(math.hypot(*array.array("f", b)) - 1) < 1e-6 for b in stored) and vectors.unit([0.0] * 4) == bytes(16)
    q = array.array("f", stored[5])
    plain = [sum(a * b for a, b in zip(q, array.array("f", b))) for b in stored]
    got = list(vectors.scores(stored[5], iter(stored)))
    assert max(abs(a - b) for a, b in zip(plain, got)) < 1e-9 and max(range(300), key=got.__getitem__) == 5
    assert list(vectors.scores(stored[0], [stored[0], vectors.unit([1.0] * 95), b""]))[1:] == [None, None]       # another model's


def test_search_returns_the_same_as_scoring_everything(env):
    c, app, admin, _ = env
    make_collection(c, app, admin)
    import array
    import asyncio

    from shanidar.coordinator import vectors
    conn, user = app.state.db.conn, user_of(app)
    question = "how long to wash hands, and how hot is the autoclave?"
    q = array.array("f", vectors.unit(bow(question)))
    every = [(round(sum(a * b for a, b in zip(q, array.array("f", r["vec"]))), 3), -r["id"])
             for r in conn.execute("SELECT id, vec FROM knowledge_chunks")]
    want = [(s, -i) for s, i in sorted((h for h in every if h[0] >= 0.05), reverse=True)][:3]
    hits = asyncio.run(knowledge.search(app, user, [1], question, top_k=3, min_score=0.05))
    assert len(want) >= 2 and [(h["score"], h["chunk_id"]) for h in hits] == want
    assert all(h["text"] and h["file"] for h in hits)
    assert asyncio.run(knowledge.search(app, user, [1], question, top_k=3, min_score=0.999)) == []


def test_other_requests_are_answered_while_a_search_runs(env, monkeypatch):
    """The scoring is held open here until another request has been answered. In the event loop, that would never happen."""
    import threading

    from shanidar.coordinator import vectors
    c, app, admin, _ = env
    cid = make_collection(c, app, admin)[2]["id"]
    started, go_on, real, answer = threading.Event(), threading.Event(), vectors.scores, {}

    def slow(q, vecs):
        started.set()
        assert go_on.wait(20), "no other request was answered while the search ran"
        return real(q, vecs)
    monkeypatch.setattr(vectors, "scores", slow)
    t = threading.Thread(target=lambda: answer.update(r=c.post(f"/knowledge/{cid}/ask", headers=admin,
                                                               json={"question": "How long should I wash my hands?"})), daemon=True)
    t.start()
    assert started.wait(10)
    assert c.get("/health").status_code == 200 and c.get("/me", headers=admin).status_code == 200
    go_on.set()
    t.join(20)
    assert answer["r"].status_code == 200 and answer["r"].json()["found"]


def test_reading_a_document_does_not_hold_up_others_either(env, monkeypatch):
    import threading
    c, app, admin, _ = env
    here = []
    real = knowledge.extract
    monkeypatch.setattr(knowledge, "extract", lambda n, d: here.append(threading.current_thread().name) or real(n, d))
    make_collection(c, app, admin)
    assert here and all("asyncio" in n or "ThreadPool" in n for n in here), here            # a helper thread, not the event loop
