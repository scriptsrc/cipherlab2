"""The cluster: a job split among workers gives the same answer as one computer, and strangers are refused."""
import json
import socket
import time
import tomllib
import urllib.error
import urllib.request

import pytest

from cipherlab import ciphers as C, cluster as CL, grille as G, hunt as H, samealphabet as SA, tracker as T
from tests.test_hunt import CRIBS, P, enc

TOKEN = "t" * 64
CT = C.columnar(enc(P, "BERLIN"), "ZEBRAS")  # 6 columns, then a key: planted for the every-order search
PLANT = {"text": CT, "cribs": " ".join(f"{c.start}:{c.word}" for c in CRIBS)}


@pytest.fixture
def coord(tmp_path):
    co = CL.Coordinator(tmp_path / "cluster", TOKEN, port=0, announce=False, log=lambda m: None).start()
    co.address = f"127.0.0.1:{co.port}"
    yield co
    co.close()


def wait_for(cond, seconds=60):
    end = time.time() + seconds
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def lines(path):
    return [x for x in path.read_text(encoding="utf-8").split("\n") if x]


def test_two_workers_find_the_planted_answer_and_match_one_computer(coord, tmp_path):
    got = CL.request(coord.address, TOKEN, "POST", "/jobs",
                     {"search": "columnar-every-order", "params": {"narrowest": 5, "widest": 6, **PLANT}})
    workers = [CL.Worker(TOKEN, coord.address, threads=2, log=lambda m: None).start() for _ in range(2)]
    try:
        assert wait_for(lambda: CL.request(coord.address, TOKEN, "GET", "/jobs")["jobs"][0]["status"] == "done")
    finally:
        for w in workers:
            w.stop.set()
    job = coord.folder / got["folder"]
    alone = H.Hunt(CT, CRIBS, tmp_path / "alone", workers=2, widest_exhaustive=6, narrowest_exhaustive=5, log=lambda m: None)
    alone.exhaustive()

    assert sorted(lines(job / "parts-done.txt")) == sorted(lines(tmp_path / "alone" / "parts-done.txt"))
    shared = {json.loads(x)["text"] for x in lines(job / "findings.jsonl")}
    assert P in shared and shared == {f.text for f in alone.full}
    run = json.loads(lines(coord.folder / "runs.jsonl")[0])
    assert run["planted"] and run["full_matches"] == len(alone.full) and run["best_hits"] == 24 and run["parts"] == 44
    status = json.loads((job / "status.json").read_text())
    assert status["finished"] and not status["running"]


@pytest.mark.slow
def test_turning_grille_job_finds_a_planted_answer(coord):
    turns = [3, 1, 0, 2, 2, 0, 1, 3, 3, 0, 2, 1, 0, 0, 3, 2, 1, 1, 2, 3, 0, 1, 3, 2, 0]
    cipher = G.encrypt(P, turns, "KEY", G.SETTINGS[37])
    job = coord.submit("turning-grille", {"shortest": 3, "longest": 3, "text": cipher, "cribs": PLANT["cribs"]})
    w = CL.Worker(TOKEN, coord.address, threads=4, log=lambda m: None).start()
    try:
        assert wait_for(lambda: coord.jobs[job.id].status == "done", 120)
    finally:
        w.stop.set()
    found = [json.loads(x) for x in lines(coord.folder / job.folder / "findings.jsonl")]
    assert max(found, key=lambda f: f["fit"])["text"] == P
    run = json.loads(lines(coord.folder / "runs.jsonl")[0])
    assert run["parts"] == 128 and run["best_hits"] == 24 and not run["gaps"] and not run["failed"]
    assert "128/128 parts" in (coord.folder / job.folder / "summary.txt").read_text(encoding="utf-8")


def test_same_alphabet_job_shows_the_best_reading_and_its_gaps(coord, monkeypatch):
    """The answer arrives among lucky matches and one part with a setting too big to list."""
    monkeypatch.setattr(SA, "slices", lambda m: 3)

    def part(text, cribs, part, ticks):
        k = int(part.split("|")[1])
        return [5, 4, 1000, int(k == 2)], H.Finding(SA.SPACE, f"match {k}", 24, 24, text="ABC"[k] * 97, fit=(0.1, 0.9, 0.05)[k])

    monkeypatch.setattr(SA, "run_part", part)
    job = coord.submit("same-alphabet-columns", {"shortest": 8, "longest": 8})
    w = CL.Worker(TOKEN, coord.address, threads=1, log=lambda m: None).start()
    try:
        assert wait_for(lambda: coord.jobs[job.id].status == "done")
    finally:
        w.stop.set()
    said = (coord.folder / job.folder / "summary.txt").read_text(encoding="utf-8")
    assert "3/3 parts, 15 settings fit the clues, 3,000 alphabets, 1 settings too big" in said
    assert "best reading 0.90 (1 is English, LOOK AT THIS ONE): " + "B" * 97 in said
    run = json.loads(lines(coord.folder / "runs.jsonl")[-1])
    assert "match 1" in run["strongest"][0] and "1 with 8 key letters" in run["gaps"]


def test_a_run_with_gaps_rules_nothing_out(tmp_path):
    runs = tmp_path / "runs.jsonl"
    run = {"run": "job-1-turning-grille", "search": "turning-grille", "params": {"shortest": 1, "longest": 9},
           "finished": time.time(), "hours": 1, "parts": 1, "machines": {}, "known": 24, "best_hits": 0, "full_matches": 0,
           "unlikely_to_be_luck": 0, "strongest": []}
    for gaps, verdict in (("", "ruled out"), ("5 ways were not fully searched.", "not recorded")):
        runs.write_text(json.dumps(run | {"gaps": gaps}) + "\n")
        entry = tomllib.loads(T.draft("job-1-turning-grille", runs))
        assert not T.problems(entry)
        assert entry["tried"][0]["verdict"] == verdict and gaps in entry["tried"][0]["result"]


def test_a_lost_part_is_redone_once(coord, monkeypatch):
    monkeypatch.setattr(CL, "LEASE", 0.2)
    job = coord.submit("columnar-every-order", {"narrowest": 4, "widest": 4, **PLANT})
    o = coord.open[job.id]
    _, part = coord.lease("ghost")
    time.sleep(0.3)
    assert coord.lease("real") == (job, part)  # the ghost went quiet, so its part goes to the next worker
    result = o["search"].run(o["hunt"], part, None)
    assert coord.result("real", job.id, part, result, 1.0)
    assert not coord.result("ghost", job.id, part, result, 1.0)  # a late duplicate is ignored
    assert lines(coord.folder / job.folder / "parts-done.txt") == [part]


def crashing(monkeypatch, crashes):
    """Make part "b" of a small search crash its first `crashes` times. Returns the parts run, in order."""
    ran = []

    class Crashing(CL.QuickSearches):
        name = "crashing"

        def parts(self, hunt):
            return ["a", "b", "c", "d"]

        def run(self, hunt, part, ticks):
            ran.append(part)
            if part == "b" and ran.count("b") <= crashes:
                raise RuntimeError("bad part")
            return {"findings": []}

    monkeypatch.setitem(CL.SEARCHES, "crashing", Crashing)
    return ran


def test_a_part_that_keeps_crashing_is_given_up_and_the_worker_carries_on(coord, monkeypatch):
    ran = crashing(monkeypatch, crashes=99)
    job = coord.submit("crashing")
    w = CL.Worker(TOKEN, coord.address, threads=2, log=lambda m: None).start()
    try:
        assert wait_for(lambda: coord.jobs[job.id].status == "failed")
        assert ran.count("b") == CL.TRIES and sorted(set(ran)) == ["a", "b", "c", "d"] and w.done == 3
        again = coord.submit("columnar-every-order", {"narrowest": 3, "widest": 3, **PLANT})
        assert wait_for(lambda: coord.jobs[again.id].status == "done")  # the worker's threads survived
    finally:
        w.stop.set()
    assert "FAILED b: not searched" in (coord.folder / job.folder / "summary.txt").read_text(encoding="utf-8")
    run = json.loads(lines(coord.folder / "runs.jsonl")[0])
    assert run["failed"] == {"b": "RuntimeError('bad part')"}
    runs = coord.folder / "runs.jsonl"
    assert "INCOMPLETE" in T.report(runs=T.load_runs(runs))
    entry = tomllib.loads(T.draft(run["run"], runs))["tried"][0]
    assert entry["verdict"] == "not recorded" and "Not searched: 1 of 4" in entry["result"]


def test_a_part_that_crashes_once_is_tried_again(coord, monkeypatch):
    ran = crashing(monkeypatch, crashes=1)
    job = coord.submit("crashing")
    w = CL.Worker(TOKEN, coord.address, threads=1, log=lambda m: None).start()
    try:
        assert wait_for(lambda: coord.jobs[job.id].status == "done")
    finally:
        w.stop.set()
    assert ran == ["a", "b", "c", "d", "b"]  # a part that crashed goes to the back of the queue


def test_a_result_that_cannot_be_recorded_is_given_up_too(coord, monkeypatch):
    crashing(monkeypatch, crashes=0)

    def fold(self, hunt, part, *args, **kw):
        if part == "b":
            raise ValueError("can't record")
    monkeypatch.setattr(CL.SEARCHES["crashing"], "fold", fold)
    job = coord.submit("crashing")
    w = CL.Worker(TOKEN, coord.address, threads=1, log=lambda m: None).start()
    try:
        assert wait_for(lambda: coord.jobs[job.id].status == "failed")
    finally:
        w.stop.set()


def test_restart_carries_on_from_the_results_on_disk(tmp_path):
    folder = tmp_path / "cluster"
    co = CL.Coordinator(folder, TOKEN, port=0, announce=False, log=lambda m: None)
    job = co.submit("columnar-every-order", {"narrowest": 4, "widest": 4, **PLANT})
    o = co.open[job.id]
    for _ in range(3):
        _, part = co.lease("w")
        co.result("w", job.id, part, o["search"].run(o["hunt"], part, None), 1.0)
    co.server.server_close()

    again = CL.Coordinator(folder, TOKEN, port=0, announce=False, log=lambda m: None).start()
    try:
        assert again.jobs_list()[0]["done"] == 3
        w = CL.Worker(TOKEN, f"127.0.0.1:{again.port}", threads=2, log=lambda m: None).start()
        assert wait_for(lambda: again.jobs[job.id].status == "done")
        w.stop.set()
        done = lines(folder / job.folder / "parts-done.txt")
        assert len(done) == len(set(done)) == 16  # 4 first columns, 2 alphabets, 2 directions, none twice
        assert len(lines(folder / "runs.jsonl")) == 1
    finally:
        again.close()


def test_strangers_and_replays_are_refused(coord):
    with pytest.raises(CL.ClusterError, match="not signed"):
        CL.request(coord.address, "u" * 64, "GET", "/jobs")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(f"http://{coord.address}/jobs")
    assert e.value.code == 401

    ts, nonce = f"{time.time():.3f}", "n1"
    headers = {"X-Cipherlab-Time": ts, "X-Cipherlab-Nonce": nonce,
               "X-Cipherlab-Signature": CL.sign(TOKEN, "GET", "/jobs", ts, nonce, CL.digest(b""))}
    urllib.request.urlopen(urllib.request.Request(f"http://{coord.address}/jobs", headers=headers))
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(urllib.request.Request(f"http://{coord.address}/jobs", headers=headers))
    assert e.value.code == 401 and b"replayed" in e.value.read()


def test_many_workers_can_call_at_once(coord):
    from concurrent.futures import ThreadPoolExecutor

    def hello(_):
        return CL.request(coord.address, TOKEN, "GET", "/hello")["version"]

    with ThreadPoolExecutor(64) as pool:
        assert set(pool.map(hello, range(256))) == {CL.version()}


def test_only_registered_searches_with_sound_parameters_are_queued(coord):
    for search, params, said in (("rm -rf", {}, "no search called"),
                                 ("columnar-every-order", {"widest": 30}, "widest"),
                                 ("columnar-every-order", {"command": "x"}, "unexpected"),
                                 ("turning-grille", {"longest": 17}, "longest"),
                                 ("turning-grille", {"text": CT[:80], "cribs": "22:EAST"}, "94 to 100"),
                                 ("same-alphabet-columns", {"longest": 13}, "longest"),
                                 ("same-alphabet-columns", {"text": "A" * 128, "cribs": "1:AA"}, "20 to 127"),
                                 ("quick", {"text": CT}, "both text and cribs")):
        with pytest.raises(CL.ClusterError, match=said):
            CL.request(coord.address, TOKEN, "POST", "/jobs", {"search": search, "params": params})
    assert coord.jobs == {}


def test_a_worker_on_other_code_stops(coord):
    coord.submit("quick")
    said = []
    w = CL.Worker(TOKEN, coord.address, threads=1, log=said.append)
    w.info["version"] = "something else"
    w.start()
    assert wait_for(lambda: w.stop.is_set(), 10)
    assert any("update both" in m for m in said)
    assert coord.jobs_list()[0]["status"] == "queued"


def test_workers_find_the_coordinator_by_its_announcement(tmp_path):
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    co = CL.Coordinator(tmp_path, TOKEN, port=0, log=lambda m: None, announce_to=[("127.0.0.1", port)]).start()
    try:
        assert CL.listen("u" * 64, 2, port) is None  # announcements signed with another token are ignored
        assert CL.listen(TOKEN, 5, port) == f"127.0.0.1:{co.port}"
    finally:
        co.close()


def test_tracker_lists_unreviewed_runs_and_drafts_a_valid_entry(tmp_path):
    runs = tmp_path / "runs.jsonl"
    base = {"search": "columnar-every-order", "params": {"narrowest": 14, "widest": 14}, "finished": time.time(),
            "hours": 30.5, "parts": 56, "machines": {"mac": 30, "pc": 26}, "known": 24, "best_hits": 23,
            "full_matches": 0, "unlikely_to_be_luck": 0, "strongest": []}
    runs.write_text("\n".join(json.dumps(base | extra) for extra in (
        {"run": "job-1-columnar-every-order"}, {"run": "job-2-columnar-every-order", "planted": True},
        {"run": "job-3-columnar-every-order"})) + "\n")
    data = T.load()
    data["tried"] = data["tried"] + [{"runs": ["job-3-columnar-every-order"]}]
    assert [r["run"] for r in T.awaiting(data, T.load_runs(runs))] == ["job-1-columnar-every-order"]
    assert "job-1-columnar-every-order" in T.report(runs=T.load_runs(runs))

    entry = tomllib.loads(T.draft("job-1-columnar-every-order", runs))
    assert not T.problems(entry)
    t = entry["tried"][0]
    assert t["verdict"] == "ruled out" and t["runs"] == ["job-1-columnar-every-order"] and "14 columns" in t["model"]
    assert "planted test" in T.draft("job-2-columnar-every-order", runs)
