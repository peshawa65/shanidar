"""The first installation: nothing of Shanidar is on this PC yet, only the installer. It writes this file and the four it needs next to each other, starts it with plain Python and
goes on only if it says yes. Nothing but Python's own library is used (tests/test_first_check.py).

    python -I check.py <folder with release.json, its signature and the files>

Ends with 0 and prints "good", the version, its number and the name of the wheel, in lines of their own. Anything else means: don't install."""
import sys
from pathlib import Path

if __name__ == "__main__":                                             # -I: Python looks for modules nowhere by itself
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from shanidar.updates import release  # noqa: E402


def check(folder: Path, keys=None) -> release.Release:
    def small(name: str) -> bytes:
        try:
            with open(folder / name, "rb") as f:
                return f.read(release.MAX_LIST + 1)
        except OSError as e:
            raise release.ReleaseError(f"{name} can't be read: {e.strerror or e}") from None
    r = release.open_release(small(release.LIST), small(release.SIGNATURE), 0, keys)
    for name in (r.wheel, release.PACKAGES):
        r.check(folder / name)
    return r


def main() -> int:
    if len(sys.argv) != 2:
        print("usage: check.py FOLDER", file=sys.stderr)
        return 2
    try:
        r = check(Path(sys.argv[1]))
    except release.ReleaseError as e:
        print(f"This download isn't used: {e}", file=sys.stderr)
        return 1
    print("good", r.version, r.number, r.wheel, sep="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
