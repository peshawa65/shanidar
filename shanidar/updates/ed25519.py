"""Is this an Ed25519 signature (RFC 8032) of this text by this key? In plain Python, for the one moment when nothing else is there yet: the first installation.

It only ever checks. There is no secret in it, so it doesn't matter that it takes longer for some numbers than for others. It is stricter than the RFC asks: a key
or a signature counts only in its one usual form, and only keys as they come from a real key maker (RFC 8032, 5.1.5) are accepted, no points of small or mixed order.
Points are (X, Y, Z, T) with x = X/Z, y = Y/Z, x*y = T/Z (RFC 8032, 5.1.4)."""
import hashlib

P = 2**255 - 19
L = 2**252 + 27742317777372353535851937790883648493                   # the order of B
D = -121665 * pow(121666, -1, P) % P
ROOT = pow(2, (P - 1) // 4, P)                                         # of -1
NOTHING = (0, 1, 1, 0)


def _add(a, b):
    e, f = (a[1] - a[0]) * (b[1] - b[0]) % P, (a[1] + a[0]) * (b[1] + b[0]) % P
    c, d = 2 * a[3] * b[3] * D % P, 2 * a[2] * b[2] % P
    e, f, g, h = f - e, d - c, d + c, f + e
    return e * f % P, g * h % P, f * g % P, e * h % P


def _times(n: int, a):
    out = NOTHING
    while n:
        if n & 1:
            out = _add(out, a)
        a, n = _add(a, a), n >> 1
    return out


def _is_nothing(a) -> bool:
    return a[0] % P == 0 and (a[1] - a[2]) % P == 0


def _point(raw: bytes):
    """The point these 32 bytes stand for, or None. Only the one usual form (y < P, and no minus sign for x = 0)."""
    y = int.from_bytes(raw, "little")
    minus, y = y >> 255, y & (1 << 255) - 1
    if y >= P:
        return None
    u, v = (y * y - 1) % P, (D * y * y + 1) % P
    x = u * pow(v, 3, P) * pow(u * pow(v, 7, P), (P - 5) // 8, P) % P
    if (v * x * x - u) % P:
        x = x * ROOT % P
        if (v * x * x - u) % P:
            return None                                                # no point of the curve
    if x == 0 and minus:
        return None
    if x & 1 != minus:
        x = P - x
    return x, y, 1, x * y % P


def _bytes(a) -> bytes:
    z = pow(a[2], -1, P)
    x, y = a[0] * z % P, a[1] * z % P
    return (y | (x & 1) << 255).to_bytes(32, "little")


_Y = 4 * pow(5, -1, P) % P
B = _point(_Y.to_bytes(32, "little"))


def good_key(key: bytes) -> bool:
    a = _point(key) if isinstance(key, bytes) and len(key) == 32 else None
    return a is not None and not _is_nothing(a) and _is_nothing(_times(L, a))


def verify(key: bytes, signature: bytes, text: bytes) -> bool:
    if not (isinstance(signature, bytes) and isinstance(text, bytes) and len(signature) == 64 and good_key(key)):
        return False
    r, s = signature[:32], int.from_bytes(signature[32:], "little")
    if s >= L:
        return False
    k = int.from_bytes(hashlib.sha512(r + key + text).digest(), "little") % L
    x, y, z, t = _point(key)
    return _bytes(_add(_times(s, B), _times(k, (P - x, y, z, P - t)))) == r          # s*B - k*A
