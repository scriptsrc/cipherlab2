import json
import os
import subprocess
import sys
import time
import pytest

from cipherlab import hunt as H, huntview as V, kryptos

SUMMARY = """Hunt against 24 known letters. Started Sat Dec 26 00:52:38 2026, 120 min so far, 240 min left.

A FULL MATCH means some key of that model fits every known letter. It only means something if 'expected by luck' is well below 1.

Full matches unlikely to be luck: 1
  [FULL MATCH] transposition + key: columnar, 7 columns, expected by luck 0.002
      THISISTHEANSWER

Full matches easily explained by luck: 3455

Best in each space:
  autokey (KRYPTOS): [18/24] autokey: Vigenère autokey, KRYPTOS alphabet, primer length 16
  columnar random search (ordinary alphabet): [FULL MATCH] transposition + key: columnar, 24 columns, expected by luck 3e+06

Progress:
  autokey: done in 0 s, 0 full matches
  columnar 12 (KRYPTOS alphabet): 24/24 parts, best 22/24, last part 744 s
  columnar 13 (ordinary alphabet): 3/26 parts, best 21/24, last part 9000 s
  columnar random search: 98,779 runs, each of 6,624 combinations tried 14 times, widths 13-24
"""


def test_reads_summaries_from_older_hunts():
    st = V.parse_summary(SUMMARY)
    assert st["legacy"] and st["known"] == 24 and st["luck"] == 3455
    assert st["strong"][0]["text"] == "THISISTHEANSWER"
    assert [b["hits"] for b in st["best"]] == [18, 24] and st["best"][1]["full"]
    assert [(w["width"], w["done"], w["total"]) for w in st["widths"]] == [(12, 24, 24), (13, 3, 26)]
    assert st["random"]["runs"] == 98779 and st["notes"] == {"autokey": "done in 0 s, 0 full matches"}
    assert st["deadline"] - st["began"] == 360 * 60
    text = V.render(st, "somewhere", now=st["began"] + 3600).plain
    assert "Probably running" in text and "THISISTHEANSWER" in text and "13 columns, ordinary" in text


def status(**over):
    now = time.time()
    st = {"version": 1, "pid": os.getpid(), "began": now - 3600, "deadline": now + 3600, "updated": now, "workers": 2,
          "known": 24, "phase": "every column order", "finished": False, "strong": [], "luck": 5, "best": [],
          "widths": [{"name": "columnar 13 (ordinary alphabet)", "width": 13, "alphabet": "ordinary alphabet",
                      "done": 2, "total": 26, "best": 21, "part_seconds": [1000.0, 1000.0]}],
          "running": [{"name": "columnar 13 (ordinary alphabet)", "width": 13, "began": now - 500, "fraction": 0.5,
                       "best": 22}],
          "random": None, "notes": {}, "legacy": False}
    st.update(over)
    return st


def test_running_parts_and_time_left():
    st = status()
    assert V.state(st) == "running"
    assert abs(V.eta(st) - (26 - 2 - 0.5) * 1000 / 2) < 1
    text = V.render(st, "x").plain
    assert "Running now (1 part)" in text and "2.5/26 parts" in text and "best 22/24" in text and "About" in text


def test_checking_a_process_leaves_it_running():
    p = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
    try:
        assert V.alive(p.pid) and V.alive(os.getpid())
        time.sleep(0.5)
        assert p.poll() is None and V.alive(p.pid)
    finally:
        p.communicate(b"\n", timeout=30)
    assert p.returncode == 0 and not V.alive(p.pid) and not V.alive(None)


def test_stopped_and_finished_runs_say_how_to_resume():
    gone = status(pid=2 ** 22 + 12345, updated=time.time() - 600)
    assert V.state(gone) == "stopped" and "resume" in V.render(gone, "x").plain
    done = status(finished=True, running=[])
    assert V.state(done) == "finished" and "24 every-order parts not done" in V.render(done, "x").plain


@pytest.mark.slow
def test_a_real_hunt_writes_status_the_view_can_read(tmp_path):
    h = H.Hunt(kryptos.K4, kryptos.CRIBS, tmp_path / "run", hours=1, workers=2, widest_exhaustive=5,
               narrowest_exhaustive=5, log=lambda m: None)
    h.quick(); h.exhaustive(); h.finished = True; h.write_summary()
    st = V.read(tmp_path / "run")
    assert not st["legacy"] and st["finished"] and st["widths"][0]["done"] == 10
    assert V.find_runs(tmp_path) == [tmp_path / "run"]
    assert "5 columns, KRYPTOS" in V.render(st, "run").plain
    json.loads((tmp_path / "run" / "status.json").read_text(encoding="utf-8"))
