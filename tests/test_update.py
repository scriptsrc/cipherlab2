"""Updating from GitHub, against a throwaway repository standing in for it."""
import subprocess
import sys
import threading
import time

import pytest
from textual.widgets import Button, TabbedContent

from cipherlab import cluster as CL, update as U
from cipherlab.app import CipherLab

TOKEN = "t" * 64


def git(folder, *args):
    who = ("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false")
    return subprocess.run(["git", *who, *args], cwd=folder, check=True, capture_output=True, text=True).stdout.strip()


class Repo:
    """origin: what GitHub has. copy: this computer's clone, one or more commits behind."""

    def __init__(self, tmp):
        self.origin, self.copy = tmp / "origin", tmp / "copy"
        self.origin.mkdir()
        git(self.origin, "init", "-q", "-b", "main")
        self.first = self.commit("one")
        git(tmp, "clone", "-q", str(self.origin), str(self.copy))

    def commit(self, text, name="code.txt", folder=None):
        folder = folder or self.origin
        (folder / name).write_text(text, encoding="utf-8")
        git(folder, "add", "-A")
        git(folder, "commit", "-q", "-m", f"Make it {text}")
        return git(folder, "rev-parse", "HEAD")

    @property
    def code(self):
        return (self.copy / "code.txt").read_text(encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    return Repo(tmp_path)


def test_update_moves_to_the_latest_main(repo):
    assert not U.check(root=repo.copy).available
    repo.commit("two")
    last = repo.commit("three")
    status = U.check(root=repo.copy)
    assert repo.code == "one"  # checking changes nothing
    assert status.target == last and status.changes == ("Make it three", "Make it two")
    assert "2 changes available" in U.describe(status)
    U.apply(status, repo.copy)
    assert repo.code == "three" and U.head(repo.copy) == last
    assert git(repo.copy, "branch", "--show-current") == "main"
    assert not U.check(root=repo.copy).available


def test_update_can_stop_at_the_coordinators_commit_even_without_a_branch(repo):
    wanted = repo.commit("two")
    repo.commit("three")
    git(repo.copy, "checkout", "-q", "--detach")
    U.apply(U.check(wanted, repo.copy), repo.copy)
    assert repo.code == "two"


def test_unsafe_updates_are_refused_and_change_nothing(repo, tmp_path):
    def refused(said, commit=None):
        before = git(repo.copy, "rev-parse", "HEAD"), repo.code
        with pytest.raises(U.UpdateError, match=said):
            U.check(commit, repo.copy)
        assert (git(repo.copy, "rev-parse", "HEAD"), repo.code) == before

    git(repo.origin, "checkout", "-q", "-b", "feature")
    unmerged = repo.commit("unreviewed")
    git(repo.origin, "checkout", "-q", "main")
    second = repo.commit("two")
    refused("no commit", "0" * 40)
    refused("isn't a commit", "--upload-pack=evil")
    git(repo.copy, "fetch", "-q", "origin", "feature")  # even when this copy has the commit
    refused("isn't on GitHub's main", unmerged)

    (repo.copy / "code.txt").write_text("edited", encoding="utf-8")
    refused("edited files \\(code.txt\\)")
    git(repo.copy, "checkout", "-q", "code.txt")
    git(repo.copy, "checkout", "-q", "-b", "mine")
    refused("on the branch mine")
    git(repo.copy, "checkout", "-q", "main")

    U.apply(U.check(root=repo.copy), repo.copy)
    assert git(repo.copy, "rev-parse", "HEAD") == second
    refused("never go backwards", repo.first)
    repo.commit("local", folder=repo.copy)
    refused("commits that aren't on GitHub")
    with pytest.raises(U.UpdateError, match="isn't a git copy"):
        U.check(root=tmp_path)


def test_dependencies_are_reinstalled_only_when_they_change(repo, monkeypatch):
    ran = []
    monkeypatch.setattr(U, "install_command", lambda: ran.append(1) or [sys.executable, "-c", "raise SystemExit('no network')"])
    repo.commit("two")
    U.apply(U.check(root=repo.copy), repo.copy)
    assert not ran
    repo.commit("[project]", name="pyproject.toml")
    with pytest.raises(U.UpdateError, match="(?s)installing its new dependencies failed.*no network"):
        U.apply(U.check(root=repo.copy), repo.copy)
    assert ran and U.head(repo.copy)  # the marker of an update in progress is gone


CHILD = """
import os, pathlib, sys
log = pathlib.Path(sys.argv[1]); code = pathlib.Path(sys.argv[2], "code.txt").read_text()
with log.open("a") as f: f.write(code + "\\n")
if code != "two":
    pathlib.Path(os.environ["CIPHERLAB_RESTART_FILE"]).write_text(sys.argv[3]); sys.exit(75)
sys.exit(3)
"""


def test_supervisor_updates_and_restarts_then_passes_on_the_exit_code(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(U, "RETRY", 0.1)
    wanted, log, said = repo.commit("two"), tmp_path / "log", []
    (repo.copy / "code.txt").write_text("edited", encoding="utf-8")  # the first tries must fail, and keep the worker going

    def tidy(message):
        said.append(message)
        if "edited files" in message:
            threading.Timer(1, lambda: git(repo.copy, "checkout", "-q", "code.txt")).start()

    code = U.supervise([], tidy, repo.copy, [sys.executable, "-c", CHILD, str(log), str(repo.copy), wanted])
    runs = log.read_text().split()
    assert code == 3 and runs[0] == "edited" and runs[-1] == "two" and repo.code == "two"
    assert sum("edited files" in m for m in said) == 1  # said once, not at every try


def coordinator(tmp_path, commit):
    co = CL.Coordinator(tmp_path / "cluster", TOKEN, port=0, announce=False, log=lambda m: None).start()
    co.commit = commit
    return co


def slow_search(monkeypatch, started, go):
    class Slow(CL.Search):
        name = "slow"

        def parts(self, hunt):
            return ["a", "b"]

        def run(self, hunt, part, ticks):
            started.set()
            assert go.wait(30)
            return {}

        def fold(self, hunt, part, result, seconds, save=True):
            pass

    monkeypatch.setitem(CL.SEARCHES, "slow", Slow)


def test_worker_finishes_its_part_then_asks_for_the_coordinators_commit(tmp_path, monkeypatch):
    started, go, real = threading.Event(), threading.Event(), CL.version()
    slow_search(monkeypatch, started, go)
    co = coordinator(tmp_path, "c" * 40)
    try:
        job = co.submit("slow")
        w = CL.Worker(TOKEN, f"127.0.0.1:{co.port}", threads=1, log=lambda m: None, updates=True)
        w.info["version"] = real
        t = threading.Thread(target=w.run, daemon=True)
        t.start()
        assert started.wait(30)
        route = co.route

        def updated(method, path, data):  # the coordinator has restarted on newer code
            if path == "/lease":
                return 409, {"error": "this worker runs another version"}
            code, obj = route(method, path, data)
            return code, obj | {"version": "newer"} if path == "/hello" else obj

        monkeypatch.setattr(co, "route", updated)
        go.set()
        t.join(30)
        assert not t.is_alive() and w.outdated.is_set() and not w.stop.is_set()
        assert w.needs == "c" * 40
        assert co.open[job.id]["done"] == {"a"}  # finished and sent, and no other part was started
    finally:
        co.close()


def test_worker_leaves_a_part_that_takes_too_long(tmp_path, monkeypatch):
    monkeypatch.setattr(CL, "DRAIN", 0.5)
    started, go = threading.Event(), threading.Event()
    slow_search(monkeypatch, started, go)
    co = coordinator(tmp_path, "c" * 40)
    try:
        co.submit("slow")
        w = CL.Worker(TOKEN, f"127.0.0.1:{co.port}", threads=1, log=lambda m: None, updates=True).start()
        assert started.wait(30)
        began = time.time()
        w.finish()
        assert time.time() - began < 10 and w.active
    finally:
        go.set()
        w.stop.set()
        co.close()


def test_a_coordinator_that_cannot_name_its_commit_is_waited_for(tmp_path, monkeypatch):
    monkeypatch.setattr(U, "RETRY", 0.1)
    co = coordinator(tmp_path, "")
    said = []
    try:
        monkeypatch.setattr(co, "route", lambda *a: (200, {"version": "newer", "commit": co.commit}))
        w = CL.Worker(TOKEN, f"127.0.0.1:{co.port}", threads=1, log=said.append, updates=True)
        t = threading.Thread(target=w.run, daemon=True)
        t.start()
        end = time.time() + 20
        while not said and time.time() < end:
            time.sleep(0.05)
        assert "can't say which commit" in said[0] and t.is_alive()
        co.commit = "d" * 40
        t.join(20)
        assert w.needs == "d" * 40
    finally:
        co.close()


async def test_the_button_checks_first_and_installs_on_the_second_press(repo, monkeypatch):
    check, apply = U.check, U.apply
    monkeypatch.setattr(U, "check", lambda: check(root=repo.copy))
    monkeypatch.setattr(U, "apply", lambda status: apply(status, repo.copy))
    repo.commit("two")
    app = CipherLab()
    async with app.run_test(size=(130, 45)) as pilot:
        app.query_one("#tabs", TabbedContent).active = "hunt"
        button = app.query_one("#update", Button)

        async def press(label):
            button.press()
            for _ in range(200):
                await pilot.pause(0.05)
                if str(button.label) == label:
                    return
            raise AssertionError(f"the button says {button.label}")

        await press("Update now")
        assert repo.code == "one"
        await press("Restart to finish")
        assert repo.code == "two" and button.disabled
