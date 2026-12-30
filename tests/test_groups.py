"""Workload distribution: split jobs, cross-platform capability matching, stragglers, cancel."""
import pytest
from fastapi.testclient import TestClient

from shanidar import config
from shanidar.coordinator import groups, scheduler
from shanidar.coordinator.app import create_app
from shanidar.coordinator.db import now
from shanidar.worker import idle

IMG = "shanidar/py-numpy:1"
BASE = {"image": IMG, "command": ["python", "/app/train.py", "--epochs", "3"], "cpus": 2, "memory_mb": 512}


def caps(**kw):
    c = {"os": "linux", "safe_job_files": 1, "arch": "x86_64", "job_types": ["batch"], "images": [IMG], "cpu_cores": 8, "ram_gb": 16,
         "gpu_name": None, "vram_gb": 0, "accelerator": "none", "docker_gpu": False, "bench": {"cpu_score": 1.0}}
    c.update(kw)
    return c


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREFER_WINDOW_S", 0)
    with TestClient(create_app(tmp_path, sweep=False)) as c:
        admin = {"Authorization": f"Bearer {(tmp_path / 'admin.key').read_text()}"}
        user = {"Authorization": f"Bearer {c.post('/users', json={'name': 'researcher'}, headers=admin).json()['api_key']}"}
        yield c, admin, user


def register(c, auth, name, **kw):
    r = c.post("/workers/register", json={"name": name, "caps": caps(**kw)}, headers=auth).json()
    return r["worker_id"], {"Authorization": f"Bearer {r['token']}"}


def lease(c, w):
    r = c.post("/worker/lease", params={"wait": 0}, headers=w)
    return r.json() if r.status_code == 200 else None


def finish(c, w, job, acc):
    c.post(f"/worker/jobs/{job['id']}/complete", headers=w,
           json={"result": {"final_test_acc": acc, "normalized_seconds": 1}})


def settle(c, t=None):
    groups.settle(c.app.state.db.conn, c.app.state.storage, t)


# ---------- splitting ----------
def test_grid_expands_into_pieces_and_bad_input_is_rejected():
    assert len(groups.expand({"--lr": [0.1, 0.2, 0.3], "--hidden": [32, 64]}, None)) == 6
    with pytest.raises(ValueError):
        groups.expand({"lr": [1]}, None)           # flags must start with --
    with pytest.raises(ValueError):
        groups.expand({"--x": list(range(300))}, None)


def test_pieces_spread_over_many_pcs_then_combine_best(env):
    c, admin, user = env
    g = c.post("/groups", headers=user, json={"name": "lr sweep", "base": BASE, "reduce": "best_max:final_test_acc",
                                               "grid": {"--lr": [0.01, 0.02, 0.05, 0.1]}}).json()
    assert g["type"] == "group" and g["state"] == "running"
    pcs = [register(c, admin, n) for n in ("win-pc", "linux-box", "mac-mini")]
    got = [lease(c, w) for _, w in pcs]
    assert len({j["id"] for j in got}) == 3                                  # three different pieces at once
    assert got[0]["spec"]["command"][-2:] == ["--lr", "0.01"]                # params appended as flags
    assert lease(c, pcs[0][1]) is None                                       # one piece per PC at a time
    for (wid, w), j, acc in zip(pcs, got, (0.50, 0.61, 0.55)):
        finish(c, w, j, acc)
    last = lease(c, pcs[0][1])                                               # fastest PC pulls the 4th piece
    finish(c, pcs[0][1], last, 0.58)
    settle(c)
    g = c.get(f"/groups/{g['id']}", headers=user).json()
    assert g["state"] == "succeeded" and g["progress"]["succeeded"] == 4
    assert g["result"]["best"]["value"] == 0.61 and g["result"]["best"]["params"] == {"--lr": 0.02}
    assert len(g["result"]["workers"]) == 3


def test_failed_pieces_reported_and_group_still_finishes(env, monkeypatch):
    c, admin, user = env
    monkeypatch.setattr(config, "MAX_ATTEMPTS", 1)
    g = c.post("/groups", headers=user, json={"name": "x", "base": BASE, "params": [{"--lr": 1}, {"--lr": 2}],
                                               "reduce": "best_max:final_test_acc"}).json()
    _, w = register(c, admin, "pc")
    a = lease(c, w); c.post(f"/worker/jobs/{a['id']}/fail", json={"error": "boom"}, headers=w)
    b = lease(c, w); finish(c, w, b, 0.4)
    settle(c)
    r = c.get(f"/groups/{g['id']}", headers=user).json()["result"]
    assert (r["succeeded"], r["failed"]) == (1, 1)


# ---------- stragglers ----------
def test_slow_piece_gets_backup_on_another_pc_from_its_checkpoint(env):
    c, admin, user = env
    g = c.post("/groups", headers=user, json={"name": "s", "base": BASE, "params": [{"--lr": 1}, {"--lr": 2}]}).json()
    fast_id, fast = register(c, admin, "fast")
    slow_id, slow = register(c, admin, "slow")
    p1, p2 = lease(c, fast), lease(c, slow)
    c.put(f"/worker/jobs/{p2['id']}/checkpoint", content=b"epoch-2", headers=slow)
    finish(c, fast, p1, 0.6)
    settle(c, now())                                   # slow piece not yet late: no backup
    assert c.get(f"/groups/{g['id']}", headers=user).json()["progress"]["backups"] == 0
    settle(c, now() + 120)                             # much later than 2x median and 20 s
    kids = c.get(f"/groups/{g['id']}", headers=user).json()["children"]
    backup = next(k for k in kids if k["speculative_of"] == p2["id"])
    assert lease(c, slow) is None                      # never on the slow PC itself
    b = lease(c, fast)
    assert b["id"] == backup["id"]
    assert c.get(f"/worker/jobs/{b['id']}/checkpoint", headers=fast).content == b"epoch-2"
    finish(c, fast, b, 0.7)
    settle(c)
    # first finisher wins: the slow original is cancelled and its late result is refused (no double pay)
    assert c.get(f"/jobs/{p2['id']}", headers=user).json()["state"] == "cancelled"
    assert c.post(f"/worker/jobs/{p2['id']}/complete", json={"result": {"final_test_acc": 0.7}},
                  headers=slow).status_code == 409
    g = c.get(f"/groups/{g['id']}", headers=user).json()
    assert g["state"] == "succeeded" and any(r["by_backup"] for r in g["result"]["results"])
    assert g["progress"]["succeeded"] == 2 and g["progress"]["cancelled"] == 0   # won by backup = done
    assert c.post("/worker/heartbeat", json={}, headers=slow).json()["jobs"] == []   # slow PC told to stop


# ---------- cancel ----------
def test_cancel_group_stops_running_and_queued_pieces(env):
    c, admin, user = env
    g = c.post("/groups", headers=user, json={"name": "c", "base": BASE, "grid": {"--lr": [1, 2, 3]}}).json()
    _, w = register(c, admin, "pc")
    running = lease(c, w)
    assert len(c.post(f"/jobs/{g['id']}/cancel", headers=user).json()["cancelled"]) == 4
    assert c.post("/worker/heartbeat", json={}, headers=w).json()["jobs"] == []
    assert c.post(f"/worker/jobs/{running['id']}/complete", json={"result": {}}, headers=w).status_code == 409
    assert lease(c, w) is None
    assert c.post(f"/jobs/{g['id']}/cancel", headers=user).status_code == 409
    other = {"Authorization": f"Bearer {c.post('/users', json={'name': 'eve'}, headers=admin).json()['api_key']}"}
    assert c.post(f"/jobs/{running['id']}/cancel", headers=other).status_code == 404


def test_job_name_is_stored(env):
    c, _, user = env
    j = c.post("/jobs", headers=user, json={"type": "batch", "spec": BASE, "name": "baseline run"}).json()
    assert j["name"] == "baseline run"


# ---------- Windows / Linux / Mac capability matching ----------
def j(**req):
    return {"id": 1, "type": "batch", "user_id": 1, "classification": "public",
            "requirements": {"image": IMG, **req}}


def w(**kw):
    return {"id": 2, "owner_user_id": 9, "trusted": True, "state": "online", "reliability": 1.0, "caps": caps(**kw)}


def test_gpu_containers_only_where_docker_reaches_the_gpu():
    linux_nvidia = w(gpu_name="RTX", accelerator="cuda", docker_gpu=True)
    mac = w(os="darwin", arch="arm64", gpu_name="Apple M2", accelerator="metal", docker_gpu=False)
    assert scheduler.feasible(j(needs_gpu=True), linux_nvidia)[0]
    assert not scheduler.feasible(j(needs_gpu=True), mac)[0]        # Docker on macOS can't use the Apple GPU
    assert scheduler.feasible(j(), mac)[0]                          # ...but Macs take CPU pieces


def test_arch_accelerator_and_os_requirements():
    mac = w(os="darwin", arch="arm64", accelerator="metal")
    pc = w(os="windows", arch="x86_64", accelerator="cuda")
    assert not scheduler.feasible(j(arch="x86_64"), mac)[0]
    assert scheduler.feasible(j(arch=["x86_64", "arm64"]), mac)[0]
    assert scheduler.feasible({**j(accelerator="metal"), "type": "chat", "requirements": {"accelerator": "metal"}},
                              {**mac, "caps": {**mac["caps"], "job_types": ["chat"]}})[0]
    assert not scheduler.feasible(j(os="linux"), pc)[0]


def test_faster_cpu_preferred_for_cpu_pieces():
    slow, fast = w(bench={"cpu_score": 0.4}), {**w(bench={"cpu_score": 2.0}), "id": 3}
    assert scheduler.pick(j(), [slow, fast])["id"] == 3


def test_mac_idle_parser():
    assert idle.parse_ioreg_idle('    "HIDIdleTime" = 5000000000\n') == 5.0
    assert idle.parse_ioreg_idle("nothing here") is None
