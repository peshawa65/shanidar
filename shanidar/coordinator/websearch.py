"""What a request may ask of the web, and what it may not. The search itself is in webchat.py. SHANIDAR_WEB=off switches it off for the whole group.

In a request to /v1/chat/completions (none of it is passed on to a provider):
  web            true: search with words made from what the person typed. {"words": "..."}: with exactly these, which they saw and approved
  documents      true: there is text from documents in this chat. Only ever makes it stricter: what the server knows itself isn't undone by false
  replace_last   true: the same question again. The new answer takes the place of the last one (chats.py)

Two rules hold from the moment the web is asked for, before anything is looked at or refused:
  * nothing that follows in this chat is shared for training (training.no_more). Also if nothing was found, it was stopped, or there is no search here at all
  * a chat with parts of documents searches only with approved words, and a Knowledge collection never does: search words could carry something out of them
"""
import os

from shanidar.coordinator import training
from shanidar.web import library

MAX_WORDS = 300                              # characters
KINDS = ("text", "image_url", "input_audio")      # parts of a message that are no documents. Search words are only made from typed text


class Refused(Exception):
    def __init__(self, status: int, kind: str, message: str):
        super().__init__(message)
        self.status, self.kind = status, kind


def not_with_knowledge() -> Refused:
    return Refused(400, "web_not_with_knowledge", "answers from your documents can't search the web: choose another model for that")


def service() -> dict | None:
    """Which search service this server uses, for the page. `left`: how many searches are left, None without a limit. `general`: is it the whole web?
    None: there is none."""
    return None if os.environ.get("SHANIDAR_WEB", "").lower() in ("off", "0", "no") else {"name": library.NAME, "left": None, "general": library.GENERAL}


def take(body: dict) -> tuple[object, bool]:
    """(web, documents), taken out of the request. Some providers have a list called "documents" of their own: that one stays."""
    web = body.pop("web", None)
    documents = body.pop("documents") is True if isinstance(body.get("documents"), bool) else False
    return (None if web is False else web), documents


def has_files(messages: list) -> bool:
    """A file came along in one of the messages themselves."""
    return any(isinstance(p, dict) and p.get("type") not in KINDS
               for m in messages if isinstance(m, dict) and isinstance(m.get("content"), list) for p in m["content"])


def note(conn, cid: str | None, web, documents: bool) -> None:
    """What stays true for this chat from now on, whatever becomes of the request. Do this first."""
    if cid and web is not None:
        training.no_more(conn, cid)
    if cid and documents:
        conn.execute("UPDATE chats SET documents = 1 WHERE id = ?", (cid,))


def knows_documents(conn, cid: str | None) -> bool:
    return cid is not None and conn.execute("SELECT 1 FROM chats WHERE id = ? AND (documents = 1 OR id IN (SELECT chat_id FROM chat_messages WHERE route = 'documents'))",
                                            (cid,)).fetchone() is not None


def allowed(conn, cid: str | None, web, documents: bool, models: list[str]) -> str | None:
    """Raises Refused, or returns the approved words (None: they are still to be made)."""
    words = web.get("words") if isinstance(web, dict) else None
    if web is not True and not (isinstance(words, str) and words.strip()):
        raise Refused(400, "invalid_request_error", 'web must be true or {"words": "..."}')
    if words and len(words) > MAX_WORDS:
        raise Refused(400, "invalid_request_error", f"search words can have at most {MAX_WORDS} characters")
    if any(m.startswith("knowledge:") for m in models):
        raise not_with_knowledge()
    if words is None and (documents or knows_documents(conn, cid)):
        raise Refused(409, "web_needs_words", "this chat contains parts of documents, so it only searches with words you have seen and approved")
    if service() is None:
        raise Refused(503, "web_off", "this server can't search the web")
    return words
