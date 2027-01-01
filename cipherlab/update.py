"""Updating this copy of cipherlab from GitHub, and restarting it on the new code.

An update is a git fast-forward to a commit on origin's main branch, then a reinstall if the dependencies
changed. Nothing else is ever run or installed: a commit that isn't on main is refused, and so is a copy
with edited files, another branch, or commits of its own. Git uses the sign-in it already has.

With --auto-update, this process only supervises: it runs the same command again as a child and waits. A
worker whose coordinator runs newer code names that commit in a file and exits with RESTART; the supervisor
updates to it and starts the worker again. A coordinator does the same when its own copy has been updated
(--update). The supervisor loads none of cipherlab's compiled code, so Windows lets those files be replaced."""
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "main"
RESTART = 75  # a supervised child's exit code when it wants to be updated and started again
FILE_VARIABLE = "CIPHERLAB_RESTART_FILE"  # tells a child it is supervised, and where to name the commit it needs
RETRY = 60  # seconds before a child is started again when the update it asked for failed


class UpdateError(Exception):
    pass


@dataclass(frozen=True)
class Status:
    commit: str  # the commit this copy is on
    target: str  # the commit it can move to; the same when up to date
    changes: tuple  # the subject line of each commit between them, newest first

    @property
    def available(self):
        return self.commit != self.target


def _run(args, root, timeout):
    # never wait for a password or a sign-in window: nobody may be there to answer
    env = os.environ | {"GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "Never"}
    try:
        return subprocess.run(args, cwd=root, env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise UpdateError(f"{args[0]} isn't installed, or isn't on the PATH.") from None
    except subprocess.TimeoutExpired:
        raise UpdateError(f"{' '.join(args[:2])} took more than {timeout} seconds.") from None


def _git(root, *args, timeout=60):
    r = _run(["git", *args], root, timeout)
    if r.returncode:
        raise UpdateError(f"git {args[0]} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout.rstrip()


def _contains(root, newer, older):
    """Whether `older` is `newer` or one of its ancestors."""
    r = _run(["git", "merge-base", "--is-ancestor", older, newer], root, 60)
    if r.returncode not in (0, 1):
        raise UpdateError(f"There is no commit {older[:10]} on GitHub's {BRANCH} branch.")
    return r.returncode == 0


def _checkout(root):
    """Refuse a folder that isn't a git copy of cipherlab: an installed package has nothing to fast-forward."""
    if not (Path(root) / ".git").exists():
        raise UpdateError(f"{root} isn't a git copy of cipherlab, so it can't update itself.")


def _edited(root):
    return [line[3:] for line in _git(root, "status", "--porcelain", "--untracked-files=no").splitlines()]


@functools.cache
def running_commit():
    """The commit this process's code came from, or "" if that can't be known. Asked once, before any update."""
    try:
        _checkout(ROOT)
        return "" if _edited(ROOT) else _git(ROOT, "rev-parse", "HEAD")
    except UpdateError:
        return ""


def head(root=ROOT):
    """The commit this copy is on now, or "" if it isn't a git copy or an update is still going on."""
    try:
        return "" if _marker(root).exists() else _git(root, "rev-parse", "HEAD")
    except UpdateError:
        return ""


def _marker(root):
    """A file that exists while an update is being installed."""
    return Path(root) / _git(root, "rev-parse", "--git-path", "cipherlab-updating")


def check(commit=None, root=ROOT):
    """Ask GitHub what this copy can move to: main's latest commit, or the given one if it is on main.
    Raises UpdateError when this copy can't be updated safely."""
    _checkout(root)
    if commit is not None and not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise UpdateError(f"{commit!r} isn't a commit.")
    branch = _git(root, "branch", "--show-current")
    if branch not in (BRANCH, ""):  # "" is a copy parked on a commit, with no branch to move
        raise UpdateError(f"This copy is on the branch {branch}, not {BRANCH}. Run: git checkout {BRANCH}")
    edited = _edited(root)
    if edited:
        raise UpdateError(f"This copy has edited files ({', '.join(edited[:5])}{', ...' if len(edited) > 5 else ''}). "
                          "Commit or undo those changes first.")
    _git(root, "fetch", "--quiet", "origin", f"+refs/heads/{BRANCH}:refs/remotes/origin/{BRANCH}", timeout=180)
    head, latest = _git(root, "rev-parse", "HEAD"), _git(root, "rev-parse", f"refs/remotes/origin/{BRANCH}")
    target = commit or latest
    if not _contains(root, latest, target):
        raise UpdateError(f"The commit {target[:10]} isn't on GitHub's {BRANCH} branch.")
    if not _contains(root, latest, head):
        raise UpdateError(f"This copy has commits that aren't on GitHub's {BRANCH} branch.")
    if not _contains(root, target, head):
        raise UpdateError(f"This copy ({head[:10]}) is newer than {target[:10]}, and updates never go backwards.")
    return Status(head, target, tuple(_git(root, "log", "--format=%s", f"{head}..{target}").splitlines()))


def install_command():
    if shutil.which("uv"):
        return ["uv", "pip", "install", "--python", sys.executable, "-e", "."]
    return [sys.executable, "-m", "pip", "install", "-e", "."]


def apply(status, root=ROOT):
    """Move this copy to status.target and reinstall if its dependencies changed."""
    if not status.available:
        return
    marker = _marker(root)
    marker.touch()
    try:
        _apply(status, root)
    finally:
        marker.unlink(missing_ok=True)


def _apply(status, root):
    needs_install = bool(_git(root, "diff", "--name-only", status.commit, status.target, "--", "pyproject.toml"))
    if _git(root, "branch", "--show-current"):
        _git(root, "merge", "--ff-only", "--quiet", status.target)
    else:
        _git(root, "checkout", "--quiet", "--detach", status.target)
    if needs_install:
        command = install_command()
        r = _run(command, root, 1800)
        if r.returncode:
            raise UpdateError(f"The code is updated, but installing its new dependencies failed. Stop cipherlab, then run "
                              f"this in {root}: {' '.join(command)}\n{(r.stderr or r.stdout).strip()[-1000:]}")


def describe(status):
    if not status.available:
        return f"Up to date: {status.commit[:10]}."
    n = len(status.changes)
    return "\n".join([f"{n} {'change' if n == 1 else 'changes'} available, {status.commit[:10]} to {status.target[:10]}:",
                      *(f"  {c}" for c in status.changes)])


# ---- restarting on the new code ----------------------------------------------------


def supervised():
    return bool(os.environ.get(FILE_VARIABLE))


def ask_restart(commit=""):
    """From a supervised child: end this process, to be updated to `commit` (or left as it is) and started again."""
    Path(os.environ[FILE_VARIABLE]).write_text(commit, encoding="utf-8")
    sys.stdout.flush()
    os._exit(RESTART)  # search threads can't be interrupted, and sys.exit could wait for them


def _wait(child):
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            pass  # Ctrl-C reaches the child too: let it stop in its own way


def supervise(argv, log=print, root=ROOT, command=None):
    """Run `python -m cipherlab argv`, updating and restarting it whenever it asks. Returns its exit code."""
    command = command or [sys.executable, "-m", "cipherlab", *argv]
    with tempfile.TemporaryDirectory() as folder:
        wanted, said = Path(folder) / "commit", None
        while True:
            wanted.write_text("", encoding="utf-8")
            code = _wait(subprocess.Popen(command, env=os.environ | {FILE_VARIABLE: str(wanted)}))
            if code != RESTART:
                return code
            commit = wanted.read_text(encoding="utf-8").strip()
            try:
                if commit:
                    status = check(commit, root)
                    if not status.available:
                        raise UpdateError(f"This copy is already on {commit[:10]}, but its code still differs from the "
                                          "coordinator's. Look for extra files in the cipherlab folder on both computers.")
                    log(describe(status))
                    apply(status, root)
                log("Starting again on the new code.")
                said = None
            except UpdateError as e:
                if str(e) != said:
                    log(f"Can't update: {e}\nTrying again every {RETRY} seconds.")
                    said = str(e)
                try:
                    time.sleep(RETRY)
                except KeyboardInterrupt:
                    return 130
