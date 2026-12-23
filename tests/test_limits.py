"""A mistake in limits.json must never make a PC share more than its owner meant."""
import json
import os

import pytest

from shanidar.worker import limits
from shanidar.worker.limits import FILE_NAME, LAST_GOOD, Limits, LiveLimits, load


def write(home, text):
    (home / FILE_NAME).write_bytes(text if isinstance(text, bytes) else (text if isinstance(text, str) else json.dumps(text)).encode())


BROKEN = ['{"only_my_jobs": true', "", "[]", "only_my_jobs = true", b"\xff\xfe{\x00}\x00", '{"a": 1,}']


@pytest.mark.parametrize("text", BROKEN)
def test_an_unreadable_file_means_only_the_owner(tmp_path, text):
    write(tmp_path, text)
    lim, problems = load(tmp_path)
    assert lim == Limits(only_my_jobs=True) and "this PC works only for you" in problems[0]


@pytest.mark.parametrize("bad", [{"use_gpu": "no"}, {"hours": "10pm to 7am"}, {"max_cpus": -1}, {"only_my_jobs": "true"},
                                 {"only_my_job": True}, {"OnlyMyJobs": True}, {"only-my-jobs": True}, {"min_free_ram_mb": None, "use_gpu": 0}])
def test_a_wrong_value_or_a_mistyped_name_means_only_the_owner_too(tmp_path, bad):
    write(tmp_path, {**bad, "max_ram_gb": 3})
    lim, problems = load(tmp_path)
    assert lim.only_my_jobs and lim.max_ram_gb == 3 and any("works only for you" in p for p in problems), problems


def test_no_file_and_a_good_file_keep_their_meaning(tmp_path):
    assert load(tmp_path) == (Limits(), [])
    write(tmp_path, {"max_cpus": 2, "note to myself": "x"})
    lim, problems = load(tmp_path)
    assert lim == Limits(max_cpus=2) and problems == ["unknown setting 'note to myself' (ignored)"]
    write(tmp_path, b"\xef\xbb\xbf" + b'{"max_cpus": 3}')                          # saved by an editor that adds a mark
    assert load(tmp_path) == (Limits(max_cpus=3), [])


def test_the_last_good_settings_stay_in_use_also_after_a_restart(tmp_path):
    live = LiveLimits(tmp_path, every=0)
    write(tmp_path, {"hours": "22:00-07:00", "use_gpu": False, "max_cpus": 2})
    good = live.get()
    for text in BROKEN:
        write(tmp_path, text)
        assert live.get() == good and "last good settings stay" in live.problems[0]
        assert LiveLimits(tmp_path, every=0).get() == good                       # a worker started now, and `worker status`
        assert load(tmp_path)[0] == good


def test_two_edits_saved_at_the_same_moment_are_both_noticed(tmp_path):
    """The second one used to be missed for good, because only the time of saving was compared."""
    live = LiveLimits(tmp_path, every=0)
    for only_mine in (False, True, False):
        write(tmp_path, {"only_my_jobs": only_mine})
        os.utime(tmp_path / FILE_NAME, (1_800_000_000, 1_800_000_000))
        assert live.get().only_my_jobs is only_mine


def test_one_mistake_does_not_undo_the_rest_of_the_edit(tmp_path):
    live = LiveLimits(tmp_path, every=0)
    write(tmp_path, {"hours": "22:00-07:00", "use_gpu": False})
    live.get()
    write(tmp_path, {"hours": "22-7", "only_my_jobs": True, "max_cpus": 1})        # the owner tightens two things and mistypes one
    lim = live.get()
    assert (lim.hours, lim.only_my_jobs, lim.max_cpus, lim.use_gpu) == ("22:00-07:00", True, 1, True)
    assert live.problems == ['hours must look like "22:00-07:00" (or null for any time) (the last good value stays in use)']
    assert json.loads((tmp_path / LAST_GOOD).read_text())["hours"] == "22:00-07:00"       # a file with a mistake is never "good"
    assert json.loads((tmp_path / LAST_GOOD).read_text())["only_my_jobs"] is False


def test_a_damaged_memory_of_the_last_good_settings_is_not_trusted(tmp_path):
    (tmp_path / LAST_GOOD).write_text("{broken")
    write(tmp_path, "{also broken")
    assert load(tmp_path)[0] == Limits(only_my_jobs=True)


def test_status_and_what_the_group_is_told(tmp_path):
    from shanidar.cli import worker_cmd
    (tmp_path / "worker.json").write_text(json.dumps({"url": "http://c", "worker_id": 1, "token": "t"}))
    write(tmp_path, "{oops")
    out = worker_cmd.status(tmp_path, docker=None)
    assert "yours alone" in out and "until it is fixed, this PC works only for you" in out
    assert limits.apply_to_caps({}, load(tmp_path)[0])["only_my_jobs"] is True
