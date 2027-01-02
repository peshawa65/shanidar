"""Our own check of Ed25519 signatures: against the published cases, and against `cryptography`. It may refuse more than others do, never less."""
import json
import random
from pathlib import Path

import pytest
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from shanidar.updates import ed25519
from shanidar.updates.ed25519 import L, P, verify

DATA = Path(__file__).parent / "data" / "ed25519"
RFC = json.loads((DATA / "rfc8032.json").read_text())
WYCHEPROOF = json.loads((DATA / "wycheproof.json").read_text(encoding="utf-8"))


def others(key: bytes, sig: bytes, text: bytes) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(sig, text)
        return True
    except (InvalidSignature, ValueError):
        return False


def pair(r: random.Random):
    k = Ed25519PrivateKey.from_private_bytes(r.randbytes(32))
    return k, k.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


@pytest.mark.parametrize("v", RFC, ids=[v["name"] for v in RFC])
def test_the_examples_of_the_rfc(v):
    key, text, sig = (bytes.fromhex(v[k]) for k in ("public", "message", "signature"))
    assert verify(key, sig, text) and not verify(key, sig, text + b"x") and not verify(key, sig[::-1], text)
    assert Ed25519PrivateKey.from_private_bytes(bytes.fromhex(v["secret"])).sign(text) == sig                    # the file itself was copied right


def test_the_cases_of_wycheproof():
    """"acceptable" are keys of small or mixed order, where programs differ: we refuse all of them."""
    seen = {"valid": 0, "invalid": 0, "acceptable": 0}
    for g in WYCHEPROOF["testGroups"]:
        key = bytes.fromhex(g["publicKey"]["pk"])
        for t in g["tests"]:
            said = verify(key, bytes.fromhex(t["sig"]), bytes.fromhex(t["msg"]))
            assert said is (t["result"] == "valid"), (t["tcId"], t["comment"], t["flags"])
            seen[t["result"]] += 1
    assert sum(seen.values()) == WYCHEPROOF["numberOfTests"] == 210 and seen == {"valid": 117, "invalid": 64, "acceptable": 29}


def test_the_numbers_of_the_curve():
    x, y, _, _ = ed25519.B
    assert (-x * x + y * y - 1 - ed25519.D * x * x * y * y) % P == 0 and y * 5 % P == 4 and x % 2 == 0
    assert ed25519._is_nothing(ed25519._times(L, ed25519.B)) and not ed25519._is_nothing(ed25519.B) and ed25519.ROOT**2 % P == P - 1
    assert ed25519._bytes(ed25519.B).hex() == "58" + "66" * 31


# ---- forms that aren't the usual one -------------------------------------------------------------------------------------------------
def points_of_small_order() -> set[bytes]:
    """All eight, found and not copied: L times any point of the curve has an order that divides 8."""
    r, found = random.Random(8), set()
    while len(found) < 8:
        if p := ed25519._point(r.randbytes(31) + bytes([r.randrange(128)])):
            found.add(ed25519._bytes(ed25519._times(L, p)))
    return found


def test_points_of_small_order_are_no_keys():
    """With such a key, one signature fits many texts."""
    r, small = random.Random(1), points_of_small_order()
    assert len(small) == 8
    fits = 0
    for key in small:
        assert not ed25519.good_key(key)
        for i in range(8):                                             # signatures made for it: s*B for s = 0 is nothing, so R only has to cancel k*A
            for rr in small:
                sig = rr + bytes(32)
                fits += others(key, sig, bytes([i]))
                assert not verify(key, sig, bytes([i]))
    assert fits > 0, "then this test shows nothing"                     # `cryptography` alone accepts some of them
    k, pk = pair(r)
    for s in small - {ed25519._bytes(ed25519.NOTHING)}:                  # a real key plus such a point: mixed order
        mixed = ed25519._bytes(ed25519._add(ed25519._point(pk), ed25519._point(s)))
        assert ed25519._point(mixed) and not ed25519.good_key(mixed)


def test_other_ways_to_write_the_same():
    r = random.Random(2)
    k, pk = pair(r)
    sig = k.sign(b"text")
    s = int.from_bytes(sig[32:], "little")
    for n in range(1, 16):
        if s + n * L < 2**256:
            assert not verify(pk, sig[:32] + (s + n * L).to_bytes(32, "little"), b"text")
    for y in range(P, 2**255):                                          # all 19 values that stand for a smaller one
        for sign in (0, 1):
            raw = (y | sign << 255).to_bytes(32, "little")
            assert ed25519._point(raw) is None and not ed25519.good_key(raw)
    for y in (1, P - 1):                                                # x = 0 with a minus sign
        assert ed25519._point((y | 1 << 255).to_bytes(32, "little")) is None


@pytest.mark.parametrize("key,sig,text", [(b"", b"", b""), (b"x" * 31, b"x" * 64, b""), (b"x" * 33, b"x" * 64, b""), (b"\xff" * 32, b"\xff" * 64, b""), (bytes(32), bytes(64), b""), (None, None, None), ("x" * 32, "x" * 64, "x"),
                                          (bytearray(32), bytearray(64), bytearray())])
def test_nonsense(key, sig, text):
    assert verify(key, sig, text) is False


@pytest.mark.parametrize("length", [0, 1, 32, 63, 65, 128])
def test_wrong_lengths(length):
    k, pk = pair(random.Random(3))
    sig = k.sign(b"t")
    assert verify(pk, sig, b"t") and not verify(pk, (sig * 2)[:length], b"t") and not verify((pk * 4)[:length] if length != 32 else pk[1:], sig, b"t")


# ---- thousands of cases, and what `cryptography` says --------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", range(4))
def test_the_same_answer_as_cryptography(seed):
    """Good ones, and every kind of damage. Never yes where the other says no; and for real keys always the same."""
    r, yes, no = random.Random(f"ed25519 {seed}"), 0, 0
    for i in range(300):
        k, pk = pair(r)
        text = r.randbytes(r.choice([0, 1, 31, 64, 200]))
        sig = k.sign(text)
        assert verify(pk, sig, text) and others(pk, sig, text)
        yes += 1
        what, b = r.choice(["key", "R", "S", "text", "other key", "other text", "swapped", "random key"]), None
        flip = lambda x: bytes(c ^ (1 << bit if j == at else 0) for j, c in enumerate(x))  # noqa: E731,B023
        bit, at = r.randrange(8), r.randrange(32)
        key2, sig2, text2 = {"key": (flip(pk), sig, text), "R": (pk, flip(sig[:32]) + sig[32:], text), "S": (pk, sig[:32] + flip(sig[32:]), text), "text": (pk, sig, text + b"\0"),
                             "other key": (pair(r)[1], sig, text), "other text": (pk, k.sign(text + b"1"), text), "swapped": (pk, sig[32:] + sig[:32], text), "random key": (r.randbytes(32), sig, text)}[what]
        ours, theirs = verify(key2, sig2, text2), others(key2, sig2, text2)
        assert not ours and ours == theirs, (what, b)
        no += 1
    assert yes == no == 300
