"""A backup that is made at the very moment a chat uses the web: of a chat that isn't kept, neither the words nor the text of a page may be in it."""
import threading
import zipfile

import pytest
from test_saved_chats import ask, open_chat, u, waits_for
from test_training import e                                  # noqa: F401
from test_unkept_chats import new, where
from test_web_chat import PAGE, WORD, web                   # noqa: F401

from shanidar import backup
from shanidar.coordinator import brief


@pytest.mark.parametrize("kind", [*brief.KINDS, "saved"])
@pytest.mark.parametrize("when", ["makes the words", "searches", "answers"])
def test_a_backup_made_meanwhile(e, web, tmp_path_factory, when, kind):  # noqa: F811
    elsewhere = tmp_path_factory.mktemp("elsewhere")
    cid = open_chat(e) if kind == "saved" else new(e, kind)
    if when == "searches":
        web.hold.clear()
    else:
        e.hold.set()                                         # the PCs keep the job they took
    words = {"words": WORD} if when == "answers" else True
    t = threading.Thread(target=ask, args=(e, cid, [u(f"{WORD} caves")]), kwargs={"web": words}, daemon=True)
    t.start()
    try:
        if when == "searches":
            assert web.searching.wait(10)
        else:
            waits_for(lambda: where(e.st.root, PAGE if when == "answers" else WORD))         # so there is something that could get into it
        path = backup.create(e.st.root, elsewhere / "backups")["path"]
        assert t.is_alive()                                  # it really was in the middle
    finally:
        web.hold.set()
        e.hold.clear()
        t.join(15)
    with zipfile.ZipFile(path) as z:
        z.extractall(elsewhere / "x")
    found = where(elsewhere / "x", WORD, PAGE)
    assert found if kind == "saved" else found == []         # a saved chat is in it: the same look does find these words
