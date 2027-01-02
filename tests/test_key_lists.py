"""The main key is lost, or stolen: the spare key names a new one, and every PC follows, also one that was switched off for a year. All keys here are thrown away."""
import json
import os

import pytest
from test_signed_release import Throwaway, listing, maker, raw  # noqa: F401

from shanidar.updates import keylist, release
from shanidar.updates.keylist import Accepted, Keys, next_keys, read, write
from shanidar.updates.release import ReleaseError


class World:
    """Main and spare key, and what was published."""

    def __init__(self, tmp):
        self.main, self.spare = Throwaway(b"MAIN---0"), Throwaway(b"SPARE--0")
        self.start, self.tmp = Keys(0, (self.main.public,), (self.spare.public,), 0), tmp

    def pc(self, name="pc") -> Accepted:
        return Accepted(self.tmp / name, self.start)

    def list(self, n, by=None, last=14):
        """List n, with new keys."""
        by = by or self.spare
        self.main, self.spare = Throwaway(f"MAIN---{n}".encode()), Throwaway(f"SPARE--{n}".encode())
        d = write(n, "2027-05-01", [self.main.public], [self.spare.public], last)
        return d, by.sign(d)


def signed(key, number):
    d = raw(listing(number=number))
    return d, key.sign(d)


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


def install(pc, key, number):
    pc.installed(pc.open(*signed(key, number)))


# ---- the rehearsals ---------------------------------------------------------------------------------------------------------------
def test_the_main_key_is_lost(w):
    pc, old = w.pc(), w.main
    install(pc, old, 14)
    assert pc.add_keys(*w.list(1)) is True and not pc.doubtful
    for p in (pc, w.pc()):                                                                   # also after a restart
        assert p.highest == 14 and p.open(*signed(w.main, 15)).number == 15
        with pytest.raises(ReleaseError, match="isn't signed with a key"):
            p.open(*signed(old, 15))
        with pytest.raises(ReleaseError, match="older"):
            p.open(*signed(w.main, 13))


def test_the_main_key_is_stolen_and_used(w):
    """The thief signs a release with the highest number there is. Afterwards the PC must take our next one, and know that something was wrong."""
    pc, thief = w.pc(), w.main
    install(pc, thief, 14)
    install(pc, thief, release.MAX_NUMBER)
    with pytest.raises(ReleaseError, match="older"):
        pc.open(*signed(w.main, 15))
    pc.add_keys(*w.list(1))
    assert pc.doubtful and w.pc().doubtful                                                    # until a good release is installed
    with pytest.raises(ReleaseError):
        pc.open(*signed(thief, release.MAX_NUMBER))
    install(pc, w.main, 15)
    assert not pc.doubtful and not w.pc().doubtful and w.pc().highest == 15


def test_a_thief_of_the_main_key_cannot_name_keys(w):
    pc = w.pc()
    for by in (w.main, Throwaway(b"SPARE--0"), Throwaway()):
        d = write(1, "2027-05-01", [Throwaway(b"A" * 8).public], [Throwaway(b"B" * 8).public], 0)
        with pytest.raises(ReleaseError, match="isn't accepted"):
            pc.add_keys(d, by.sign(d))
    assert pc.keys == w.start and not (w.tmp / "pc").exists()
    d = raw(listing())
    with pytest.raises(ReleaseError):
        pc.open(d, w.spare.sign(d))                                                           # and the spare key signs no releases


def test_a_pc_that_was_off_for_a_year(w):
    lists = [w.list(1), w.list(2, last=20), w.list(3, last=30)]
    pc = w.pc()
    with pytest.raises(ReleaseError, match="isn't signed"):
        pc.add_keys(*lists[2])                                                                # it can't know that spare key yet
    for x in lists:
        assert pc.add_keys(*x)
    assert pc.keys.number == 3 and w.pc().keys == pc.keys and w.pc().highest == 30 and w.pc().open(*signed(w.main, 31))
    for x in lists:
        assert pc.add_keys(*x) is False                                                       # again: nothing happens
    with pytest.raises(ReleaseError, match="not newer"):
        next_keys(pc.keys, *(lambda d: (d, w.spare.sign(d)))(write(2, "2027-05-01", [Throwaway(b"C" * 8).public], [Throwaway(b"D" * 8).public], 0)))


def test_a_newer_program_knows_the_keys_already(w):
    first = w.list(1)
    pc = w.pc()
    pc.add_keys(*first)
    install(pc, w.main, 15)
    newer = Accepted(w.tmp / "pc", pc.keys)                                                    # keys.py of a later version has list 1 in it
    assert newer.keys == pc.keys and newer.highest == 15
    second = w.list(2, last=15)
    assert newer.add_keys(*second) and w.pc().keys.number == 2 and Accepted(w.tmp / "pc", pc.keys).keys.number == 2


@pytest.mark.parametrize("had,doubtful", [(14, False), (9, False), (15, True), (release.MAX_NUMBER, True)])
def test_new_keys_that_come_with_a_new_program(w, monkeypatch, had, doubtful):
    """Somebody installs the new version by hand. Its keys.py has list 1 in it already, and this PC has never seen the list itself."""
    install(w.pc(), w.main, had)
    new = read(w.list(1)[0])
    for name, value in (("NUMBER", 1), ("LAST_RELEASE", 14), ("RELEASE_KEYS", new.release), ("SPARE_KEYS", new.spare)):
        monkeypatch.setattr(keylist.built_in, name, value)
    pc = Accepted(w.tmp / "pc")
    assert pc.keys == new and pc.highest == 14 and pc.doubtful is doubtful
    install(pc, w.main, 15)
    assert Accepted(w.tmp / "pc").highest == 15 and not Accepted(w.tmp / "pc").doubtful


def test_the_lines_in_the_program_belong_together():
    k = keylist.in_program()
    assert k.number or not k.last_release
    if k.number:                                                       # after a loss or a theft: taken over from keys-N.json, all of it
        assert k.last_release > 0, "keys.py has a new list of keys, but not its last_release"
    assert bool(k.release) == bool(k.spare), "a main key without a spare key, or the other way round"
    assert len({*k.release, *k.spare}) == len(k.release) + len(k.spare)


# ---- crashes and damaged files -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("fails_at", [1, 2, 3])
def test_the_power_goes_while_it_is_stored(w, monkeypatch, fails_at):
    pc = w.pc()
    install(pc, w.main, 14)
    install(pc, w.main, 900)
    new, real, n = w.list(1), os.replace, []

    def replace(a, b):
        n.append(b)
        if len(n) == fails_at:
            raise OSError("no power")
        real(a, b)
    with monkeypatch.context() as m:
        m.setattr(keylist.os, "replace", replace)
        with pytest.raises(OSError):
            pc.add_keys(*new)
    after = w.pc()
    assert (after.keys.number, after.highest, after.doubtful) == ((0, 900, False) if fails_at < 3 else (1, 14, True))        # before it or after it, never between
    after.add_keys(*new)
    assert (w.pc().keys.number, w.pc().highest, w.pc().doubtful) == (1, 14, True)


@pytest.mark.parametrize("text", ["", "{", "[]", '{"keys": 1}', '{"keys": "1", "highest": 5, "doubtful": false}', '{"keys": 1, "highest": true, "doubtful": false}', '{"keys": 1, "highest": -5, "doubtful": false}', "x" * 20000])
def test_a_damaged_state_counts_from_our_last_release(w, text):
    w.pc().add_keys(*w.list(1))
    (w.tmp / "pc" / keylist.STATE).write_text(text)
    assert w.pc().highest == 14 and w.pc().keys.number == 1


def test_what_is_stored_is_checked_again(w):
    w.pc().add_keys(*w.list(1))
    f = w.tmp / "pc" / "keys-1.json"
    good = f.read_bytes()
    f.write_bytes(good.replace(b"2027-05-01", b"2027-05-02"))
    assert w.pc().keys == w.start
    f.write_bytes(good)
    evil = Throwaway(b"EVIL----")
    d = write(2, "2027-05-01", [evil.public], [Throwaway(b"EVIL---2").public], 0)
    (w.tmp / "pc" / "keys-2.json").write_bytes(d)
    (w.tmp / "pc" / "keys-2.json.minisig").write_bytes(evil.sign(d))
    (w.tmp / "pc" / "keys-9.json").write_bytes(good)                                          # the right list under another number
    (w.tmp / "pc" / "keys-9.json.minisig").write_bytes((w.tmp / "pc" / "keys-1.json.minisig").read_bytes())
    assert w.pc().keys.number == 1


# ---- the list --------------------------------------------------------------------------------------------------------------------------
A, B = Throwaway(b"A" * 8), Throwaway(b"B" * 8)
GOOD = {"kind": "shanidar keys", "format": 1, "number": 1, "date": "2027-05-01", "release": [A.public], "spare": [B.public], "last_release": 14}


@pytest.mark.parametrize("change", [{"kind": "shanidar release"}, {"number": 0}, {"number": True}, {"number": 1001}, {"number": "1"}, {"date": "2027-13-01"}, {"date": 5}, {"release": []}, {"spare": []}, {"release": A.public},
                                    {"release": [5]}, {"release": ["x"]}, {"release": ["A" * 400]}, {"spare": [A.public]}, {"release": [A.public, A.public]}, {"release": [Throwaway(b"B" * 8).public]}, {"last_release": -1},
                                    {"last_release": None}, {"extra": 1}, {"release": [Throwaway(bytes([65 + i]) * 8).public for i in range(4)]}])
def test_lists_that_are_refused(change):
    assert read(raw(GOOD)).number == 1
    with pytest.raises(ReleaseError):
        read(raw({**GOOD, **change}))


@pytest.mark.parametrize("field", GOOD)
def test_every_field_must_be_there(field):
    with pytest.raises(ReleaseError):
        read(raw({k: v for k, v in GOOD.items() if k != field}))


def test_a_newer_form_says_what_to_do():
    with pytest.raises(ReleaseError, match="newer form"):
        read(raw({**GOOD, "format": 2}))


def test_a_release_is_no_list_of_keys_and_the_other_way_round(w):
    d = raw(listing())
    with pytest.raises(ReleaseError, match="isn't a list of Shanidar's keys"):
        next_keys(w.start, d, w.spare.sign(d))
    with pytest.raises(ReleaseError, match="isn't a release"):
        release.open_release(raw(GOOD), w.main.sign(raw(GOOD)), 0, [w.main.public])


def test_this_program_accepts_none_yet():
    with pytest.raises(ReleaseError, match="knows no spare key"):
        next_keys(keylist.in_program(), raw(GOOD), B.sign(raw(GOOD)))


# ---- making one ------------------------------------------------------------------------------------------------------------------------
def test_the_commands(maker, w, tmp_path, capsys):  # noqa: F811
    new_main, new_spare = Throwaway(b"NEWMAIN-"), Throwaway(b"NEWSPARE")
    for n, k in (("main.pub", new_main), ("spare.pub", new_spare), ("now.pub", w.spare)):
        (tmp_path / n).write_text(f"untrusted comment: minisign public key X\n{k.public}\n")
    args = ["keys", "--number", "1", "--main", str(tmp_path / "main.pub"), "--spare", str(tmp_path / "spare.pub"), "--last-release", "14", "--out", str(tmp_path / "k")]
    maker.main(args)
    f = tmp_path / "k" / "keys-1.json"
    with pytest.raises(SystemExit, match="is there already"):
        maker.main(args)
    check = ["check-keys", str(f), "--spare-now", str(tmp_path / "now.pub")]
    with pytest.raises(SystemExit, match="isn't signed yet"):
        maker.main(check)
    (tmp_path / "k" / "keys-1.json.minisig").write_bytes(w.main.sign(f.read_bytes()))
    with pytest.raises(SystemExit, match="NOT good"):
        maker.main(check)                                                                     # with the main key: no
    (tmp_path / "k" / "keys-1.json.minisig").write_bytes(w.spare.sign(f.read_bytes()))
    maker.main(check)
    assert "Good: list of keys 1" in capsys.readouterr().out
    pc = w.pc()
    assert pc.add_keys(f.read_bytes(), (tmp_path / "k" / "keys-1.json.minisig").read_bytes()) and pc.open(*signed(new_main, 15))
    (tmp_path / "secret.key").write_text("untrusted comment: minisign encrypted secret key\nRWRTY0Iy" + "A" * 200 + "\n")
    with pytest.raises(SystemExit, match="isn't a file with a public key"):
        maker.main([*args[:4], str(tmp_path / "secret.key"), *args[5:-1], str(tmp_path / "k2")])
    assert json.loads(f.read_text())["last_release"] == 14 and not (tmp_path / "k2").exists()
