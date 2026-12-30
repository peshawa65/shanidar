"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _isolated_runner_store(tmp_path_factory, monkeypatch):
    """Never let a test see (or download into) the real ~/.shanidar/models of the PC running the tests: a real
    downloaded model would otherwise change which engine a job uses."""
    from shanidar.runner import engine, ossandbox, store
    from shanidar.runner.ossandbox import engine as os_engine
    monkeypatch.setattr(store, "HOME", tmp_path_factory.mktemp("runner-home"))
    # nor the login, settings and sessions of the person who runs them
    monkeypatch.setenv("SHANIDAR_CODE_HOME", str(tmp_path_factory.mktemp("own-home") / "code"))
    # tests install small fake files under real and made-up names; tests/test_sources.py uses the real rule
    monkeypatch.setattr(store, "is_pinned", lambda meta: True)
    # and they use unmarked accounts freely; tests/test_access.py uses the real rule
    from shanidar import config
    monkeypatch.setattr(config, "VOLUNTEERS_FOR", None)
    # and add volunteers' PCs without a join code; tests/test_approval.py uses the real rule
    from shanidar.coordinator import scheduler
    monkeypatch.setattr(scheduler, "host_agreed", lambda worker: True)
    monkeypatch.setattr(engine, "_ENGINE", None)
    monkeypatch.setattr(os_engine, "_ENGINE", None)
    # the real OS-sandbox self-test changes folder permissions: tests opt in explicitly (tests/test_ossandbox.py)
    monkeypatch.setattr(ossandbox, "status", lambda run_if_stale=True: {"ok": False, "reason": "not run in tests"})
