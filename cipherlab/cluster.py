"""Sharing searches among computers on the local network.

One computer runs the coordinator (`--coordinate`). It keeps a queue of jobs, each a
search from SEARCHES split into parts, and writes each job's output folder exactly as a
hunt does, so the Hunt tab reads it. Workers (`--worker`) find the coordinator by its
UDP broadcast, take parts, run them and send back the results, so nothing is copied by
hand. Anything holding the shared token can submit jobs over HTTP: `--submit`, or a
script such as the AI harness.

Finished jobs are appended to runs.jsonl in the coordinator's folder. They are not
committed anywhere: `--tracker` lists those that have no [[tried]] entry yet.

Safety: every request and every reply is signed with a token shared by hand
(~/.cipherlab/cluster-token), and requests outside a time window or seen before are
refused. A worker only runs parts of searches registered in SEARCHES, named by the
coordinator: never code or commands. The coordinator and its workers must run the same
cipherlab source and clues (version()), or the worker refuses to start."""
import collections
import functools
import hashlib
import hmac
import json
import math
import os
import platform
import secrets
import socket
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from . import cribs as X, grille as G, hunt as H, kryptos, lang as L, samealphabet as SA, update

PORT = 8019  # the coordinator's HTTP port
DISCOVERY_PORT = 8018  # UDP port its announcements go to
ANNOUNCE_EVERY = 1.0  # seconds between announcements
LEASE = 120  # seconds a part stays leased without a heartbeat
HEARTBEAT = 10  # seconds between a worker's progress reports
DRAIN = 900  # seconds a worker about to update gives its parts in progress to finish
TRIES = 3  # times a part may crash before the coordinator gives up on it
WINDOW = 600  # seconds a signed request stays valid; the computers' clocks must agree this closely
TOKEN_FILE = Path.home() / ".cipherlab" / "cluster-token"


class ClusterError(Exception):
    pass


# ---- the shared token and signatures --------------------------------------------


def token_path(path=None):
    return Path(path or os.environ.get("CIPHERLAB_CLUSTER_TOKEN") or TOKEN_FILE)


def load_token(path=None, create=False):
    """The shared token. The coordinator makes one on first use; workers need a copy of it."""
    path = token_path(path)
    if path.exists():
        tok = path.read_text(encoding="utf-8").strip()
        if len(tok) >= 32:
            return tok
        raise ClusterError(f"The cluster token in {path} is too short. Delete it and start the coordinator again.")
    if not create:
        raise ClusterError(f"No cluster token at {path}. Copy that file from the coordinator's computer "
                           "(the coordinator makes it the first time it starts).")
    path.parent.mkdir(parents=True, exist_ok=True)
    tok = secrets.token_hex(32)
    path.write_text(tok + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return tok


def sign(token, *fields):
    msg = "\n".join(str(f) for f in fields).encode()
    return hmac.new(token.encode(), msg, hashlib.sha256).hexdigest()


def digest(body: bytes):
    return hashlib.sha256(body).hexdigest()


@functools.cache
def version():
    """A fingerprint of the cipherlab source, its word lists and K4's clues. Line endings don't count, so a
    Windows checkout matches a Mac one; the tracker doesn't count, since no search reads it."""
    h = hashlib.sha256()
    root = Path(__file__).parent
    for f in sorted(root.rglob("*")):
        if not f.is_file() or "__pycache__" in f.parts or f.name in ("k4-tracker.toml", ".DS_Store"):
            continue
        h.update(f.relative_to(root).as_posix().encode() + b"\0")
        h.update(f.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    h.update(kryptos.K4.encode() + repr(sorted(X.letters_at(kryptos.CRIBS).items())).encode())
    return h.hexdigest()[:16]


def to_json(obj):
    def default(o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, (np.ndarray, tuple, set)):
            return list(o.tolist() if isinstance(o, np.ndarray) else o)
        raise TypeError(f"can't send {type(o).__name__}")
    return json.dumps(obj, default=default).encode()


def finding_to_dict(f):
    return asdict(f)


def finding_from_dict(d):
    return H.Finding(**{k: d[k] for k in H.Finding.__dataclass_fields__ if k in d})


# ---- searches the cluster can run --------------------------------------------------


class Search:
    """A search split into parts. The coordinator calls parts(), fold() and label(); workers call run().

    Every search runs against K4's clues unless its parameters include `text` and `cribs` (written like
    "22:EASTNORTHEAST 64:BERLINCLOCK"): a ciphertext with a planted answer, to check that the search
    finds it before trusting its K4 result."""
    name = ""
    phase = ""

    def __init__(self, params):
        params = dict(params or {})
        target = {k: params.pop(k) for k in ("text", "cribs") if k in params}
        self.text, self.cribs = check_target(target)
        self.params = self.check(params) | target

    @property
    def planted(self):
        return "text" in self.params

    @staticmethod
    def check(params):
        if params:
            raise ClusterError(f"unexpected parameters: {', '.join(params)}")
        return params

    def hunt(self, folder, log=lambda m: None, workers=1):
        h = H.Hunt(self.text, self.cribs, folder, hours=None, workers=workers, texts=kryptos.running_key_texts(),
                   log=log, **self.hunt_args())
        h.phase = self.phase
        return h

    def hunt_args(self):
        return {}

    def parts(self, hunt):
        raise NotImplementedError

    def label(self, part):
        """(name shown in the Hunt tab, columns, steps in the part) for a part in progress."""
        return part, 0, 1

    def run(self, hunt, part, ticks):
        raise NotImplementedError

    def fold(self, hunt, part, result, seconds, save=True):
        raise NotImplementedError

    def describe(self):
        """(model, scope, command) for a tracker entry."""
        raise NotImplementedError

    def gaps(self, hunt):
        """What a finished job left unsearched, as a sentence, or "". Its tracker draft then rules nothing out."""
        return ""


class EveryColumnOrder(Search):
    """Every column order from `narrowest` to `widest` columns, then a repeating key (hunt.py's every-order search).
    One part per width, first column, alphabet and direction."""
    name = "columnar-every-order"
    phase = "every column order"

    @staticmethod
    def check(params):
        extra = set(params) - {"narrowest", "widest"}
        if extra:
            raise ClusterError(f"unexpected parameters: {', '.join(sorted(extra))}")
        lo, hi = params.get("narrowest", 2), params.get("widest", 12)
        if not (isinstance(lo, int) and isinstance(hi, int) and 2 <= lo <= hi <= 20):
            raise ClusterError("narrowest and widest must be whole numbers with 2 <= narrowest <= widest <= 20")
        return {"narrowest": lo, "widest": hi}

    def hunt_args(self):
        return {"narrowest_exhaustive": self.params["narrowest"], "widest_exhaustive": self.params["widest"]}

    def parts(self, hunt):
        hunt.start_widths(set())
        return [H.part_name(*p) for p in hunt.columnar_parts()]

    def label(self, part):
        w, _, aname, _ = part.split("|")
        return f"columnar {w} ({aname})", int(w), math.factorial(int(w) - 1)

    def run(self, hunt, part, ticks):
        w, first, aname, direction = part.split("|")
        st = {s.aname: s for s in _setups(hunt)}[aname]
        best, findings = H.columnar_part(st, int(w), int(first), direction == "inverse", ticks)
        return {"best": best, "findings": [finding_to_dict(f) for f in findings]}

    def fold(self, hunt, part, result, seconds, save=True):
        hunt.fold_part(part, result["best"], [finding_from_dict(d) for d in result["findings"]], seconds, save)

    def describe(self):
        lo, hi = self.params["narrowest"], self.params["widest"]
        cols = f"{lo} columns" if lo == hi else f"{lo}-{hi} columns"
        orders = sum(math.factorial(w) for w in range(lo, hi + 1))
        return (f"Columnar transposition with a repeating key, every order of {cols}",
                f"All {orders:,} column orders, both directions, key before or after, testable lengths up to "
                f"{H.LONGEST}, 3 families, 2 alphabets.",
                f"--submit {self.name} --narrowest {lo} --widest {hi}")


class QuickSearches(Search):
    """The hunt's quick searches (autokey, running keys, Quagmire, Hill and the rest), one part each."""
    name = "quick"
    phase = "quick searches"

    def parts(self, hunt):
        return [name for name, _ in hunt.quick_searches()]

    def label(self, part):
        return part, 0, 1

    def run(self, hunt, part, ticks):
        return {"findings": [finding_to_dict(f) for f in dict(hunt.quick_searches())[part]()]}

    def fold(self, hunt, part, result, seconds, save=True):
        hunt.fold_quick(part, [finding_from_dict(d) for d in result["findings"]], seconds, save)

    def describe(self):
        return ("The hunt's quick searches", "Autokey, running keys, Berlin clock, turned grids and rail fences, theme "
                "words, dictionary keys, Quagmire, Hill, progressive keys, keyword columnar, and the crib checks.",
                f"--submit {self.name}")


class TurningGrille(Search):
    """Every 10x10 turning grille with a repeating key of `shortest` to `longest` letters (see grille.py)."""
    name = "turning-grille"
    phase = "turning grilles"

    def __init__(self, params):
        super().__init__(params)
        try:
            G.check(self.text, self.cribs)
        except ValueError as e:
            raise ClusterError(str(e)) from None

    @staticmethod
    def check(params):
        return key_lengths(params, G.SHORTEST, G.LONGEST)

    def parts(self, hunt):
        names = G.parts(self.params["shortest"], self.params["longest"])
        hunt.grilles = {}  # key length -> parts done, parts, patterns that fit, ways not fully searched
        for name in names:
            hunt.grilles.setdefault(int(name.split("|")[0]), [0, 0, 0, 0])[1] += 1
        return names

    def label(self, part):
        m, i, k, of = part.split("|")
        return f"{m}-letter key, setting {int(i) + 1}, part {int(k) + 1} of {of}", 0, 1000

    def run(self, hunt, part, ticks):
        fits, missed, findings = G.run_part(hunt.text, hunt.cribs, part, ticks)
        return {"fits": fits, "missed": missed, "findings": [finding_to_dict(f) for f in findings]}

    def fold(self, hunt, part, result, seconds, save=True):
        m = int(part.split("|")[0])
        for f in result["findings"]:
            hunt.record(finding_from_dict(f), f"turning grille, {m}-letter key", save=save)
        with hunt.lock:
            row = hunt.grilles[m]
            row[0], row[2], row[3] = row[0] + 1, row[2] + result["fits"], row[3] + result["missed"]
            hunt.progress[f"{m:>2}-letter keys"] = (
                f"{row[0]}/{row[1]} parts, {row[2]:,} grilles fit" + (f", {row[3]:,} ways not fully searched" if row[3] else ""))

    def gaps(self, hunt):
        missed = {m: row[3] for m, row in hunt.grilles.items() if row[3]}
        return (f"Too many grilles fit to look at them all with keys of {', '.join(map(str, missed))} letters: "
                f"{sum(missed.values()):,} ways through the known letters were not fully searched.") if missed else ""

    def describe(self):
        lo, hi = self.params["shortest"], self.params["longest"]
        return (f"Turning grille (10x10) with a repeating key of {lo if lo == hi else f'{lo}-{hi}'} letters",
                f"All {G.patterns():.1e} hole patterns, turned either way, with the message or the ciphertext through the "
                "holes, the grid by rows or columns, the spare cells first or last, key before or after, Vigenere and "
                "Beaufort, 2 alphabets.", f"--submit {self.name} --shortest {lo} --longest {hi}")


class SameAlphabetColumns(Search):
    """One scrambled alphabet, any at all, on both sides with a repeating key of `shortest` to `longest` letters, under
    every keyword column arrangement (see samealphabet.py)."""
    name = "same-alphabet-columns"
    phase = "same alphabet, keyword columns"
    ENGLISH = 0.6  # a match reading at least this well is worth a person's look: English is about 1, and luck reached 0.4

    def __init__(self, params):
        super().__init__(params)
        try:
            SA.check(self.text, self.cribs)
        except ValueError as e:
            raise ClusterError(str(e)) from None

    @staticmethod
    def check(params):
        return key_lengths(params, SA.SHORTEST, SA.LONGEST)

    def parts(self, hunt):
        names = SA.parts(self.params["shortest"], self.params["longest"])
        hunt.same = {}  # key length -> [parts done, parts, the four counts of samealphabet._scan, best Finding]
        for name in names:
            hunt.same.setdefault(int(name.split("|")[0]), [0, 0, np.zeros(4, np.int64), None])[1] += 1
        return names

    def label(self, part):
        m, k, of = part.split("|")
        return f"{m}-letter key, part {int(k) + 1} of {of}", 0, 1000

    def run(self, hunt, part, ticks):
        counts, f = SA.run_part(hunt.text, hunt.cribs, part, ticks)
        return {"counts": counts, "finding": f and finding_to_dict(f)}

    def fold(self, hunt, part, result, seconds, save=True):
        m = int(part.split("|")[0])
        f = result["finding"] and finding_from_dict(result["finding"])
        with hunt.lock:
            row = hunt.same[m]
            row[0] += 1
            row[2] += result["counts"]
            better = f is not None and (row[3] is None or f.fit > row[3].fit)
            if better:
                row[3] = f
            left, _, alphabets, big = row[2].tolist()
            best = row[3]
            hunt.progress[f"{m:>2}-letter keys"] = (
                f"{row[0]}/{row[1]} parts, {left:,} settings fit the clues, {alphabets:,} alphabets"
                + (f", {big:,} settings too big to list" if big else "")
                + (f"; best reading {best.fit:.2f} (1 is English{', LOOK AT THIS ONE' if best.fit >= self.ENGLISH else ''}): "
                   f"{best.text}" if best else ""))
        if better or f is not None and f.fit >= self.ENGLISH:  # every part has a lucky match: keep those worth reading
            hunt.record(f, f"{SA.SPACE}, {m}-letter key", save=save)

    def gaps(self, hunt):
        big = {m: int(row[2][3]) for m, row in hunt.same.items() if row[2][3]}
        return ("Too many alphabets fit to list them all in some settings: "
                + ", ".join(f"{n:,} with {m} key letters" for m, n in big.items()) + ".") if big else ""

    def describe(self):
        lo, hi = self.params["shortest"], self.params["longest"]
        return (f"K1 and K2's method with any one scrambled alphabet on both sides, plus keyword columns, key of "
                f"{lo if lo == hi else f'{lo}-{hi}'} letters",
                "Every keyword column arrangement (standard and Myszkowski, rows or columns), moved before or after the key, "
                "Vigenere and Beaufort, every alphabet that fits the clues. Judged by how the texts read.",
                f"--submit {self.name} --shortest {lo} --longest {hi}")


SEARCHES = {s.name: s for s in (EveryColumnOrder, QuickSearches, TurningGrille, SameAlphabetColumns)}


def key_lengths(params, lowest, highest):
    """Checked `shortest` and `longest` key lengths, 1 to 10 unless given."""
    extra = set(params) - {"shortest", "longest"}
    if extra:
        raise ClusterError(f"unexpected parameters: {', '.join(sorted(extra))}")
    lo, hi = params.get("shortest", 1), params.get("longest", 10)
    if not (isinstance(lo, int) and isinstance(hi, int) and lowest <= lo <= hi <= highest):
        raise ClusterError(f"shortest and longest must be whole numbers with {lowest} <= shortest <= longest <= {highest}")
    return {"shortest": lo, "longest": hi}


def check_target(target):
    """(ciphertext, cribs) for a job: K4's, or a planted test given as `text` and `cribs`."""
    if not target:
        return kryptos.K4, kryptos.CRIBS
    if set(target) != {"text", "cribs"} or not all(isinstance(v, str) for v in target.values()):
        raise ClusterError("a planted test needs both text and cribs, as strings")
    text = L.to_text(L.letters(target["text"]))
    if not 20 <= len(text) <= 2000:
        raise ClusterError("text must have 20 to 2000 letters")
    try:
        cribs = X.parse(target["cribs"])
        known = X.letters_at(cribs)
    except ValueError as e:
        raise ClusterError(f"cribs: {e}") from None
    if not known or max(known) >= len(text):
        raise ClusterError("cribs must give letters inside the text")
    return text, cribs


def make_search(name, params=None):
    if name not in SEARCHES:
        raise ClusterError(f"no search called {name!r}; the cluster can run: {', '.join(SEARCHES)}")
    return SEARCHES[name](params)


_setup_cache = {}


def _setups(hunt):
    key = id(hunt)
    if key not in _setup_cache:
        _setup_cache[key] = H.setups(hunt.text, hunt.cribs)
    return _setup_cache[key]


# ---- the coordinator ----------------------------------------------------------------


class Server(ThreadingHTTPServer):
    """The coordinator's HTTP server. Python's default backlog of 5 waiting connections is too few: every worker
    thread can call at once, and a computer with 16 threads would see its connections refused."""
    request_queue_size = 256
    daemon_threads = True


@dataclass
class Job:
    id: int
    search: str
    params: dict
    submitted: float
    status: str = "queued"  # queued, running, done, failed (finished, but some parts kept crashing), cancelled
    started: float | None = None
    finished: float | None = None
    by: str = ""  # who submitted it, as they said

    @property
    def folder(self):
        return f"job-{self.id}-{self.search}"


class Coordinator:
    """Holds the job queue, leases parts to workers and writes each job's output.

    Folder layout: queue.json (every job), runs.jsonl (every finished job, for the tracker) and
    one folder per job holding a hunt's usual files plus results.jsonl (every part's result,
    replayed when the coordinator restarts)."""

    def __init__(self, folder, token, port=PORT, host="0.0.0.0", log=print, announce=True,
                 announce_to=(("<broadcast>", DISCOVERY_PORT), ("127.0.0.1", DISCOVERY_PORT))):
        self.folder, self.token, self.log = Path(folder), token, log
        self.folder.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.jobs: dict[int, Job] = {}
        self.open: dict[int, dict] = {}  # unfinished jobs: search, hunt, todo, done, crashes, failed
        self.leases: dict[tuple, dict] = {}  # (job, part) -> machine, expires, running id
        self.machines: dict[str, dict] = {}
        self.seen = collections.OrderedDict()  # request signatures already used, against replays
        self.stop = threading.Event()
        self.commit = update.running_commit()  # what a worker on other code updates to
        version()  # worked out now: an update could change the files while this process runs the old ones
        self._load()
        self.server = Server((host, port), self._handler())
        self.port = self.server.server_address[1]
        self.announce_to = list(announce_to) if announce else []

    # -- state on disk --

    def _load(self):
        q = self.folder / "queue.json"
        if q.exists():
            for d in json.loads(q.read_text(encoding="utf-8"))["jobs"]:
                job = Job(**d)
                self.jobs[job.id] = job
                if job.status in ("queued", "running"):
                    self._open(job, replay=True)

    def _save(self):
        tmp = self.folder / "queue.json.tmp"
        tmp.write_text(json.dumps({"jobs": [asdict(j) for j in self.jobs.values()]}, indent=1), encoding="utf-8")
        tmp.replace(self.folder / "queue.json")

    def _open(self, job, replay=False):
        search = make_search(job.search, job.params)
        hunt = search.hunt(self.folder / job.folder)
        hunt.began = job.started or job.submitted
        hunt.machines = []
        todo = search.parts(hunt)
        done = set()
        results = self.folder / job.folder / "results.jsonl"
        if replay and results.exists():
            for line in results.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue  # a line cut short by a crash; that part is simply done again
                if r["part"] in todo and r["part"] not in done:
                    search.fold(hunt, r["part"], r["result"], r["seconds"], save=False)
                    done.add(r["part"])
        self.open[job.id] = {"search": search, "hunt": hunt, "todo": todo, "done": done, "folding": 0,
                             "crashes": collections.Counter(), "failed": {}}  # part -> its last error, once given up on
        hunt.write_summary()
        if replay and done:
            self.log(f"Job {job.id}: {len(done)} of {len(todo)} parts already done.")

    # -- the queue --

    def submit(self, search, params=None, by=""):
        checked = make_search(search, params).params  # refuse a bad name or parameters before queueing
        with self.lock:
            job = Job(max(self.jobs, default=0) + 1, search, checked, time.time(), by=by)
            self.jobs[job.id] = job
            self._open(job)
            self._save()
        self.log(f"Job {job.id} queued: {search} {job.params or ''}".rstrip())
        return job

    def cancel(self, job_id):
        with self.lock:
            job = self.jobs.get(job_id)
            if job is None:
                raise ClusterError(f"no job {job_id}")
            if job.status in ("done", "failed", "cancelled"):
                return job
            job.status, job.finished = "cancelled", time.time()
            o = self.open.pop(job_id)
            for key in [k for k in self.leases if k[0] == job_id]:
                del self.leases[key]
            with o["hunt"].lock:
                o["hunt"].running.clear()
            o["hunt"].phase, o["hunt"].finished = "cancelled", True
            o["hunt"].write_summary()
            self._save()
        self.log(f"Job {job_id} cancelled.")
        return job

    def lease(self, machine):
        """The next part nobody has, as (job, part), or None."""
        with self.lock:
            self._expire()
            for job_id in sorted(self.open):
                o = self.open[job_id]
                for part in sorted(o["todo"], key=lambda p: o["crashes"][p]):  # parts that crashed go last
                    if part in o["done"] or part in o["failed"] or (job_id, part) in self.leases:
                        continue
                    job = self.jobs[job_id]
                    if job.status == "queued":
                        job.status, job.started = "running", time.time()
                        o["hunt"].began = job.started
                        self._save()
                        self.log(f"Job {job_id} started.")
                    name, width, total = o["search"].label(part)
                    rid = f"{job_id}|{part}|{machine}"
                    with o["hunt"].lock:
                        o["hunt"].running[rid] = {"name": name, "width": width, "began": time.time(),
                                                  "ticks": np.zeros(2, np.int64), "total": total,
                                                  "machine": self.machines.get(machine, {}).get("host", machine)}
                    self.leases[(job_id, part)] = {"machine": machine, "expires": time.time() + LEASE, "rid": rid}
                    return job, part
            return None

    def progress(self, machine, leases):
        with self.lock:
            for item in leases:
                key = (item["job"], item["part"])
                lease = self.leases.get(key)
                if lease and lease["machine"] == machine:
                    lease["expires"] = time.time() + LEASE
                    run = self.open[item["job"]]["hunt"].running.get(lease["rid"])
                    if run is not None:
                        run["ticks"][:] = [int(x) for x in item["ticks"][:2]]

    def result(self, machine, job_id, part, result, seconds):
        """Fold one part's result into its job. A part already done (a lease that expired and was redone) is ignored."""
        with self.lock:
            o = self.open.get(job_id)
            if o is None or part not in o["todo"] or part in o["done"] or part in o["failed"]:
                return False
            lease = self.leases.pop((job_id, part), None)
            if lease:
                with o["hunt"].lock:
                    o["hunt"].running.pop(lease["rid"], None)
            o["done"].add(part)
            o["folding"] += 1
            if machine in self.machines:
                self.machines[machine]["parts_done"] += 1
        try:
            o["search"].fold(o["hunt"], part, result, seconds)
            with open(self.folder / self.jobs[job_id].folder / "results.jsonl", "a", encoding="utf-8") as fh:
                fh.write(to_json({"part": part, "result": result, "seconds": seconds, "machine": machine}).decode() + "\n")
        except Exception as e:
            with self.lock:
                o["done"].discard(part)  # a result that can't be recorded is redone, not lost
                self._crashed(job_id, o, part, machine, f"recording its result: {e!r}")
            raise
        finally:
            with self.lock:
                o["folding"] -= 1
                self._finish_if_over(job_id)
        return True

    def failure(self, machine, job_id, part, error):
        """A worker's search crashed on a part. It goes back on the queue, until it has crashed TRIES times."""
        with self.lock:
            o, lease = self.open.get(job_id), self.leases.get((job_id, part))
            if o is None or lease is None or lease["machine"] != machine:
                return False  # the lease ran out, so another worker has the part or has finished it
            del self.leases[(job_id, part)]
            with o["hunt"].lock:
                o["hunt"].running.pop(lease["rid"], None)
            self._crashed(job_id, o, part, machine, error)
            self._finish_if_over(job_id)
        return True

    def _crashed(self, job_id, o, part, machine, error):
        o["crashes"][part] += 1
        n = o["crashes"][part]
        if n >= TRIES:
            o["failed"][part] = error
            with o["hunt"].lock:
                o["hunt"].progress[f"FAILED {part}"] = f"not searched: crashed {n} times, last on {machine}: {error}"
        self.log(f"Job {job_id}: part {part} crashed on {machine} ({n} of {TRIES}): {error}. "
                 + ("Giving up on it." if n >= TRIES else "It goes back on the queue."))

    def _finish_if_over(self, job_id):
        """The job ends when the last fold ends, not the last part to arrive: another may still be folding."""
        o = self.open.get(job_id)
        if o and len(o["done"]) + len(o["failed"]) == len(o["todo"]) and not o["folding"]:
            self._finish(job_id)

    def _finish(self, job_id):
        job, o = self.jobs[job_id], self.open.pop(job_id)
        job.status, job.finished = "failed" if o["failed"] else "done", time.time()
        h = o["hunt"]
        h.phase, h.finished = "finished", True
        h.write_summary()
        machines = collections.Counter()
        results = self.folder / job.folder / "results.jsonl"
        for line in results.read_text(encoding="utf-8").splitlines() if results.exists() else ():
            try:
                machines[json.loads(line).get("machine", "?").split(":")[0]] += 1
            except ValueError:
                pass
        full = h.full
        best = {k: [f.hits, f.known] for k, f in sorted(h.best.items())}
        run = {"run": job.folder, "search": job.search, "params": job.params, "by": job.by,
               "planted": o["search"].planted,
               "submitted": job.submitted, "started": job.started, "finished": job.finished,
               "hours": round((job.finished - (job.started or job.finished)) / 3600, 2),
               "parts": len(o["todo"]), "failed": o["failed"], "gaps": o["search"].gaps(h), "machines": dict(machines), "code": version(),
               "known": len(X.letters_at(o["search"].cribs)), "best": best,
               "best_hits": max((f.hits for f in h.best.values()), default=0),
               "full_matches": len(full), "unlikely_to_be_luck": sum(f.chance < 1 for f in full),
               "strongest": [f.line() for f in sorted(full, key=lambda f: (f.chance, -(f.fit or 0)))[:5]],
               "folder": str(self.folder / job.folder)}
        with open(self.folder / "runs.jsonl", "a", encoding="utf-8") as fh:
            fh.write(json.dumps(run) + "\n")
        self._save()
        lost = f", {len(o['failed'])} of {len(o['todo'])} parts not searched because they kept crashing" if o["failed"] else ""
        self.log(f"Job {job_id} {job.status}{lost}: {run['full_matches']} full matches, {run['unlikely_to_be_luck']} unlikely to be luck. "
                 f"See {self.folder / job.folder / 'summary.txt'}.")

    def _expire(self):
        now = time.time()
        for key, lease in list(self.leases.items()):
            if lease["expires"] < now:
                del self.leases[key]
                if key[0] in self.open:
                    h = self.open[key[0]]["hunt"]
                    with h.lock:
                        h.running.pop(lease["rid"], None)
                self.log(f"Job {key[0]}: part {key[1]} timed out on {lease['machine']}; it goes back on the queue.")

    def _tick(self):
        """Expire leases and refresh each open job's status.json, so the Hunt tab sees the coordinator alive."""
        while not self.stop.wait(H.Hunt.HEARTBEAT):
            with self.lock:
                self._expire()
                live = [m for m in self.machines.values() if time.time() - m["last_seen"] < LEASE]
                hunts = [o["hunt"] for o in self.open.values()]
                for h in hunts:
                    h.machines = [{k: m[k] for k in ("host", "os", "threads", "parts_done", "last_seen")} for m in live]
                    h.workers = sum(m["threads"] for m in live) or 1
            for h in hunts:
                h.write_summary()

    def _announce(self):
        if not self.announce_to:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
        while not self.stop.wait(ANNOUNCE_EVERY):
            msg = {"cipherlab": "coordinator", "port": self.port, "version": version()}
            msg["sig"] = sign(self.token, "announce", msg["port"], msg["version"])
            for dest in self.announce_to:
                try:
                    sock.sendto(json.dumps(msg).encode(), dest)
                except OSError:
                    pass  # no network yet, or broadcast not allowed: workers can still be given the address
        sock.close()

    def jobs_list(self):
        with self.lock:
            out = []
            for j in sorted(self.jobs.values(), key=lambda j: j.id):
                d = asdict(j) | {"folder": j.folder}
                if j.id in self.open:
                    o = self.open[j.id]
                    d |= {"parts": len(o["todo"]), "done": len(o["done"]), "failed": len(o["failed"]),
                          "running": sum(1 for k in self.leases if k[0] == j.id)}
                out.append(d)
            return out

    # -- HTTP --

    def _handler(self):
        coord = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _reply(self, code, obj, req_sig=""):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Cipherlab-Signature", sign(coord.token, "reply", req_sig, code, digest(body)))
                self.end_headers()
                self.wfile.write(body)

            def _handle(self, method):
                n = int(self.headers.get("Content-Length") or 0)
                if n > 50_000_000:
                    return self._reply(413, {"error": "too large"})
                body = self.rfile.read(n) if n else b""
                ts, sig = self.headers.get("X-Cipherlab-Time", ""), self.headers.get("X-Cipherlab-Signature", "")
                nonce = self.headers.get("X-Cipherlab-Nonce", "")
                want = sign(coord.token, method, self.path, ts, nonce, digest(body))
                try:
                    fresh = abs(time.time() - float(ts)) < WINDOW
                except ValueError:
                    fresh = False
                if not (fresh and hmac.compare_digest(sig, want)):
                    return self._reply(401, {"error": "not signed with this coordinator's token, or the clocks differ by "
                                                      f"more than {WINDOW // 60} minutes"})
                with coord.lock:
                    if sig in coord.seen:
                        return self._reply(401, {"error": "request replayed"})
                    coord.seen[sig] = time.time()
                    while coord.seen and next(iter(coord.seen.values())) < time.time() - 2 * WINDOW:
                        coord.seen.popitem(last=False)
                try:
                    data = json.loads(body) if body else {}
                    code, obj = coord.route(method, self.path, data)
                except ClusterError as e:
                    code, obj = 400, {"error": str(e)}
                except Exception as e:  # noqa: BLE001 - a bad request must not stop the coordinator
                    coord.log(f"Error handling {method} {self.path}: {e!r}")
                    code, obj = 500, {"error": repr(e)}
                self._reply(code, obj, sig)

            def do_GET(self):
                self._handle("GET")

            def do_POST(self):
                self._handle("POST")

        return Handler

    def _seen_machine(self, data):
        m = data.get("machine", "?")
        with self.lock:
            info = self.machines.setdefault(m, {"host": data.get("host", m), "os": data.get("os", ""),
                                                "threads": int(data.get("threads") or 1), "parts_done": 0})
            info["last_seen"] = time.time()
        return m

    def route(self, method, path, data):
        if (method, path) == ("GET", "/hello"):
            return 200, {"version": version(), "commit": self.commit, "cipherlab": "coordinator"}
        if (method, path) == ("GET", "/jobs"):
            return 200, {"jobs": self.jobs_list()}
        if (method, path) == ("POST", "/jobs"):
            job = self.submit(data.get("search", ""), data.get("params"), str(data.get("by", ""))[:100])
            return 200, {"job": job.id, "folder": job.folder, "params": job.params}
        if method == "POST" and path.startswith("/jobs/") and path.endswith("/cancel"):
            try:
                job_id = int(path.split("/")[2])
            except ValueError:
                raise ClusterError("no such job") from None
            return 200, {"job": job_id, "status": self.cancel(job_id).status}
        if (method, path) == ("POST", "/lease"):
            if data.get("version") != version():
                return 409, {"error": f"this worker runs cipherlab version {data.get('version')} and the coordinator "
                                      f"{version()}: update both to the same commit"}
            m = self._seen_machine(data)
            got = self.lease(m)
            if got is None:
                return 200, {"wait": 5}
            job, part = got
            return 200, {"job": job.id, "search": job.search, "params": job.params, "part": part}
        if (method, path) == ("POST", "/progress"):
            m = self._seen_machine(data)
            self.progress(m, data.get("leases", []))
            return 200, {"ok": True}
        if (method, path) == ("POST", "/result"):
            m = self._seen_machine(data)
            used = self.result(m, int(data["job"]), data["part"], data["result"], float(data.get("seconds", 0)))
            return 200, {"used": used}
        if (method, path) == ("POST", "/failure"):
            m = self._seen_machine(data)
            return 200, {"used": self.failure(m, int(data["job"]), data["part"], str(data.get("error", "?"))[:500])}
        return 404, {"error": f"no such request: {method} {path}"}

    # -- running --

    def start(self):
        """Serve in background threads; returns at once."""
        for target in (self.server.serve_forever, self._tick, self._announce):
            threading.Thread(target=target, daemon=True).start()
        self.log(f"Coordinator on port {self.port}, writing to {self.folder}. Code version {version()}.")
        return self

    def close(self):
        self.stop.set()
        self.server.shutdown()
        self.server.server_close()


# ---- clients: workers, --submit, --jobs ---------------------------------------------


def request(address, token, method, path, data=None, timeout=30):
    """A signed request to the coordinator at address (host:port); returns its JSON reply, checking its signature."""
    body = to_json(data) if data is not None else b""
    ts, nonce = f"{time.time():.3f}", secrets.token_hex(8)
    sig = sign(token, method, path, ts, nonce, digest(body))
    req = urllib.request.Request(f"http://{address}{path}", data=body if method == "POST" else None, method=method,
                                 headers={"X-Cipherlab-Time": ts, "X-Cipherlab-Nonce": nonce, "X-Cipherlab-Signature": sig,
                                          "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            code, reply, rsig = r.status, r.read(), r.headers.get("X-Cipherlab-Signature", "")
    except urllib.error.HTTPError as e:
        code, reply, rsig = e.code, e.read(), e.headers.get("X-Cipherlab-Signature", "")
    if not hmac.compare_digest(rsig, sign(token, "reply", sig, code, digest(reply))):
        if code == 401:
            raise ClusterError(json.loads(reply or b"{}").get("error", "refused"))
        raise ClusterError(f"the reply from {address} isn't signed with this token: is it a cipherlab coordinator "
                           "with the same cluster-token?")
    obj = json.loads(reply)
    if code != 200:
        raise ClusterError(obj.get("error", f"HTTP {code}"))
    return obj


def listen(token, timeout=None, port=DISCOVERY_PORT):
    """Wait for a coordinator's announcement; returns its address as host:port, or None after timeout seconds."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)  # several workers on one computer
    sock.bind(("", port))
    end = None if timeout is None else time.time() + timeout
    try:
        while end is None or time.time() < end:
            sock.settimeout(2 if end is None else max(0.05, min(2, end - time.time())))
            try:
                data, (host, _) = sock.recvfrom(4096)
            except socket.timeout:
                continue
            try:
                msg = json.loads(data)
                if msg.get("cipherlab") != "coordinator":
                    continue
                if hmac.compare_digest(str(msg.get("sig", "")), sign(token, "announce", msg["port"], msg["version"])):
                    return f"{host}:{int(msg['port'])}"
            except (ValueError, KeyError, TypeError):
                continue
    finally:
        sock.close()
    return None


def find(token, address=None, timeout=5):
    """The coordinator to talk to: the address given, this computer's own, or one announcing itself nearby."""
    if address:
        return address if ":" in address else f"{address}:{PORT}"
    try:
        request(f"127.0.0.1:{PORT}", token, "GET", "/hello", timeout=2)
        return f"127.0.0.1:{PORT}"
    except (ClusterError, OSError):
        pass
    found = listen(token, timeout)
    if not found:
        raise ClusterError(f"no coordinator found on this network in {timeout} s. Is one running "
                           f"(--coordinate)? Give its address with --coordinator HOST:PORT if broadcasts are blocked.")
    return found


class Worker:
    """Takes parts from a coordinator, runs them on its threads and sends back the results, until stopped.
    Without an address it waits for a coordinator's announcement, and looks again if it loses it.

    When the coordinator runs other code, the worker stops. With updates=True it first finishes the parts it has, then
    run() returns with `outdated` set and `needs` naming the coordinator's commit, for the caller to update to."""

    def __init__(self, token, address=None, threads=None, log=print, discovery_port=DISCOVERY_PORT, updates=False):
        self.token, self.fixed, self.address = token, address, address
        self.threads = threads or max(1, (os.cpu_count() or 2) - 1)
        self.log, self.discovery_port = log, discovery_port
        self.host = socket.gethostname()
        self.machine = f"{self.host}:{os.getpid()}"
        self.info = {"machine": self.machine, "host": self.host, "threads": self.threads, "version": version(),
                     "os": f"{platform.system()} {platform.release()}"}
        self.stop = threading.Event()
        self.updates, self.outdated, self.needs = updates, threading.Event(), ""
        self.threads_running = []
        self.active: dict[tuple, np.ndarray] = {}  # (job, part) -> ticks
        self.lock = threading.Lock()
        self.hunts = {}  # (search, params) -> a Hunt to run parts with, on this computer
        self.scratch = Path(tempfile.gettempdir()) / f"cipherlab-worker-{os.getpid()}"
        self.done = 0

    def _ask(self, method, path, data=None):
        address = self.address
        if address is None:
            raise ConnectionError("no coordinator yet")
        return request(address, self.token, method, path, {**self.info, **(data or {})} if method == "POST" else None)

    def connect(self):
        """Find the coordinator and check it runs the same code. False if stopped first, or if this worker must update."""
        while not self.stop.is_set():
            address = self.fixed
            if address is None:
                self.log("Looking for a coordinator on this network...")
                while address is None and not self.stop.is_set():
                    address = listen(self.token, 5, self.discovery_port)
                if address is None:
                    return False
            try:
                hello = request(address, self.token, "GET", "/hello", timeout=10)
            except (ClusterError, OSError) as e:
                self.log(f"Can't reach the coordinator at {address}: {e}")
                self.stop.wait(5)
                continue
            if hello["version"] != version() and self.updates:
                if not hello.get("commit"):
                    self.log(f"The coordinator at {address} runs other code and can't say which commit: update it, and "
                             "check that its copy has no edited files. Waiting for it.")
                    self.stop.wait(update.RETRY)
                    continue
                self.address, self.needs = address, hello["commit"]  # parts in progress can still be sent there
                self.outdated.set()
                return False
            if hello["version"] != version():
                raise ClusterError(f"The coordinator at {address} runs cipherlab version {hello['version']} and this "
                                   f"computer {version()}. Update both to the same commit (git pull), then start again.")
            self.address = address
            self.log(f"Working for the coordinator at {address} with {self.threads} threads.")
            return True
        return False

    def _hunt(self, search):
        key = (search.name, json.dumps(search.params, sort_keys=True))
        with self.lock:
            if key not in self.hunts:
                self.hunts[key] = search.hunt(self.scratch / search.name, workers=self.threads)
            return self.hunts[key]

    def _thread(self):
        while not self.stop.is_set() and not self.outdated.is_set():
            if self.address is None:
                self.stop.wait(1)
                continue
            try:
                got = self._ask("POST", "/lease")
            except ClusterError as e:
                if "version" in str(e):
                    if self.updates:
                        self.outdated.set()
                        return
                    self.log(str(e))
                    self.stop.set()
                    return
                self.log(f"Coordinator refused: {e}")
                self.stop.wait(5)
                continue
            except OSError:
                self._lost()
                continue
            if "part" not in got:
                self.stop.wait(got.get("wait", 5))
                continue
            key, ticks = (got["job"], got["part"]), np.zeros(2, np.int64)
            with self.lock:
                self.active[key] = ticks
            t = time.time()
            try:
                search = make_search(got["search"], got["params"])
                result = search.run(self._hunt(search), got["part"], ticks)
                to_json(result)  # a result that can't be sent is a crash too
                path, data = "/result", {"result": result, "seconds": time.time() - t}
            except Exception as e:  # noqa: BLE001 - one bad part must not stop this thread, or in time the whole worker
                self.log(f"Job {got['job']} part {got['part']} crashed: {e!r}\n{traceback.format_exc().rstrip()}")
                path, data = "/failure", {"error": repr(e)}
            finally:
                with self.lock:
                    self.active.pop(key, None)
            self._send(got, path, data)

    def _send(self, got, path, data):
        """Send a result or a crash report, retrying for a few minutes: an expired lease is redone elsewhere, so a late
        result is still fine."""
        for attempt in range(30):
            try:
                self._ask("POST", path, {"job": got["job"], "part": got["part"], **data})
                self.done += path == "/result"
                return
            except OSError:
                if self.stop.wait(min(60, 2 ** attempt)):
                    return
            except ClusterError as e:
                self.log(f"Result for job {got['job']} part {got['part']} refused: {e}")
                return
        self.log(f"Gave up sending job {got['job']} part {got['part']}; the coordinator will have it redone.")

    def _lost(self):
        """A request failed. A busy coordinator can refuse one connection, so look for another only if it's gone."""
        address = self.address
        self.stop.wait(1 + secrets.randbelow(4000) / 1000)  # spread the threads' retries out
        if self.fixed is not None or address is None or self.address != address:
            return
        try:
            request(address, self.token, "GET", "/hello", timeout=10)
        except (ClusterError, OSError):
            if self.address == address:
                self.log(f"Lost the coordinator at {address}.")
                self.address = None

    def _heartbeat(self):
        while not self.stop.wait(HEARTBEAT):
            with self.lock:
                leases = [{"job": j, "part": p, "ticks": t.tolist()} for (j, p), t in self.active.items()]
            if leases and self.address:
                try:
                    self._ask("POST", "/progress", {"leases": leases})
                except (ClusterError, OSError):
                    pass

    def run(self):
        """Work until stopped (Ctrl-C, or stop.set())."""
        try:
            if not self.connect():
                return self
            self.threads_running = [threading.Thread(target=self._thread, daemon=True) for _ in range(self.threads)]
            for t in [*self.threads_running, threading.Thread(target=self._heartbeat, daemon=True)]:
                t.start()
            while not self.stop.wait(1) and not self.outdated.is_set():
                if self.address is None:
                    self.connect()
            if self.outdated.is_set() and not self.stop.is_set():
                self.finish()
                if not self.needs:
                    self.connect()  # asks which commit to update to
        except KeyboardInterrupt:
            self.log("Stopping. Parts in progress here go back on the queue when their leases run out.")
            self.stop.set()
        return self

    def finish(self, limit=None):
        """Take no more parts, and wait for those in progress to be done and sent, up to DRAIN seconds."""
        self.outdated.set()
        end = time.time() + (DRAIN if limit is None else limit)
        if self.active:
            self.log(f"Finishing {len(self.active)} parts before updating, for up to {(end - time.time()) / 60:.0f} minutes.")
        for t in self.threads_running:
            while t.is_alive() and time.time() < end and not self.stop.is_set():
                t.join(0.2)
        if self.active and not self.stop.is_set():
            self.log(f"{len(self.active)} parts are still running: they go back on the queue.")

    def start(self):
        """Run in a background thread; returns at once."""
        threading.Thread(target=self.run, daemon=True).start()
        return self


# ---- command-line helpers -------------------------------------------------------------


def describe_jobs(jobs):
    if not jobs:
        return "No jobs."
    out = []
    for j in jobs:
        params = " ".join(f"{k}={v}" for k, v in j["params"].items() if k not in ("text", "cribs"))
        params += " (planted test)" if "text" in j["params"] else ""
        when = time.strftime("%a %H:%M", time.localtime(j["finished"] or j["started"] or j["submitted"]))
        progress = f", {j['done']}/{j['parts']} parts done, {j['running']} running" if "parts" in j else ""
        progress += f", {j['failed']} FAILED" if j.get("failed") else ""
        what = " ".join(x for x in (j["search"], params.strip()) if x)
        out.append(f"  {j['id']:>3}  {j['status']:<9}  {what}{progress}  ({when})  {j['folder']}")
    return "Jobs:\n" + "\n".join(out)
