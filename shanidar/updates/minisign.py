"""Checks a signature made by minisign (https://jedisct1.github.io/minisign/). Only checking: Shanidar never holds a secret key.

A signature file has four lines:
    untrusted comment: anything                                   not signed, never shown or used
    base64(  "ED"  key id (8 bytes)  signature (64 bytes)  )      over the BLAKE2b-512 hash of the file
    trusted comment: anything                                     signed by the last line
    base64(  signature (64 bytes)  )                              over the signature above and the trusted comment
"Ed" instead of "ED" is the old form, over the file itself. We refuse it: one form is enough, and ours never use it.
minisign 2 can also make another kind of key and signature (SLH-DSA, files ending in .minisig2). It does so unless it is told -E. We can't check those.

Two programs check each signature: our own (ed25519.py) and, wherever it is installed, `cryptography`. Both must say yes. At the first installation there is only ours."""
import base64
import binascii
import hashlib
import re

from shanidar.updates import ed25519

MAX_SIGNATURE = 4096                          # bytes of a signature file; a real one has about 300
OTHER_KIND = "of a kind Shanidar can't check. minisign 2 makes it unless the keys were made with: minisign -G -E"
UNTRUSTED, TRUSTED = b"untrusted comment: ", b"trusted comment: "


class BadSignature(Exception):
    """A sentence for the person."""


def _base64(text: bytes, size: int, what: str) -> bytes:
    try:
        raw = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        raise BadSignature(f"the {what} is damaged") from None
    if len(raw) != size or base64.b64encode(raw) != text:             # the last letter has spare bits: only the one usual way to write it counts
        raise BadSignature(f"the {what} is damaged")
    return raw


def raw_key(text: str) -> bytes:
    """"Ed", its id (8 bytes) and the key (32 bytes), from the line of base64 in a .pub file. That line begins with RW."""
    if re.fullmatch(r"[A-Za-z0-9+/]{20,}={0,2}", text) and not (text.startswith("RW") and len(text) == 56):
        raise BadSignature(f"that public key is {OTHER_KIND}")
    return _base64(text.encode("ascii", "replace"), 42, "public key")


def public_key(text: str) -> tuple[bytes, bytes]:
    """(its id, the key)"""
    raw = raw_key(text)
    if not ed25519.good_key(raw[10:]):
        raise BadSignature("that public key isn't a real one")
    return raw[2:10], raw[10:]


def _signed(key: bytes, signature: bytes, text: bytes) -> bool:
    if not ed25519.verify(key, signature, text):
        return False
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    except ImportError:
        return True
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(signature, text)
        return True
    except (InvalidSignature, ValueError):
        return False


def key_file(text: str) -> str:
    """The key from a .pub file: a comment and one line of base64."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines or len(lines) > 2 or (len(lines) == 2 and not lines[0].startswith("untrusted comment:")) or "secret" in lines[0].lower():
        raise BadSignature("that isn't a file with a public key (its name ends in .pub)")
    raw_key(lines[-1])
    return lines[-1]


def verify(data: bytes, signature: bytes, keys) -> str:
    """Is this really signed by one of these keys? Returns the trusted comment. Raises BadSignature for everything else."""
    if len(signature) > MAX_SIGNATURE:
        raise BadSignature("the signature file is too long to be one")
    lines = signature.split(b"\n")
    if lines and lines[-1] == b"":
        lines.pop()
    lines = [x.removesuffix(b"\r") for x in lines]          # a USB stick went through Windows
    if len(lines) != 4 or not lines[0].startswith(UNTRUSTED) or not lines[2].startswith(TRUSTED):
        raise BadSignature("the signature file is damaged")
    if len(lines[1]) > 120 and re.fullmatch(rb"[A-Za-z0-9+/]+={0,2}", lines[1]):
        raise BadSignature(f"the signature is {OTHER_KIND}")
    raw, over_comment, comment = _base64(lines[1], 74, "signature"), _base64(lines[3], 64, "signature"), lines[2][len(TRUSTED):]
    if raw[:2] == b"Ed":
        raise BadSignature("the signature has an old form that isn't accepted (sign it with a current minisign)")
    if raw[:2] != b"ED":
        raise BadSignature("the signature file is damaged")
    known = dict(public_key(k) for k in keys)
    key = known.get(raw[2:10])
    if key is None:
        raise BadSignature("it isn't signed with a key of Shanidar")
    if not _signed(key, raw[10:], hashlib.blake2b(data).digest()) or not _signed(key, over_comment, raw[10:] + comment):
        raise BadSignature("the signature doesn't belong to this file: one of them was changed")
    try:
        return comment.decode("utf-8")
    except UnicodeDecodeError:
        raise BadSignature("the signature file is damaged") from None
