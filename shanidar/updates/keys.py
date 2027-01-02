"""The public keys that count. RELEASE_KEYS sign releases, SPARE_KEYS only lists of new keys (keylist.py). The secret ones are on a computer without a network, and
only the person who releases has them.

None yet: until the first real keys are here, no release is accepted. A throwaway key from a test must never get in here (tests/test_signed_release.py).
NUMBER is that of the last list of keys that is already in these lines; 0: none. LAST_RELEASE is the `last_release` of that list. Without it, a PC that gets new keys
together with a new program would think that its own, good releases were a thief's."""

NUMBER = 0
LAST_RELEASE = 0
RELEASE_KEYS: tuple[str, ...] = ()
SPARE_KEYS: tuple[str, ...] = ()
