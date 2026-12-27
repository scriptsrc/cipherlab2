"""Double columnar must find a planted pair of keyword transpositions, and resume where it stopped."""
import time

import numpy as np

from cipherlab import double as D, hunt as H, kwcolumnar as KC
from tests.test_hunt import CRIBS, KA, P, enc, move


def small(ct, tmp_path=None, words=("CANDLE", "TRIANGULATION", "SHADOW", "LANGLEY")):
    """A Double over a short word list, so the test runs in seconds."""
    d = D.Double.__new__(D.Double)
    d.text, d.cribs, d.log, d.n, d.workers = ct, CRIBS, print, 97, 2
    d.sts = H.setups(ct, CRIBS)
    d.done_file = tmp_path / "done.txt" if tmp_path else None
    d.done = set()
    d.all = d.common = d.firsts = KC.arrangements(list(words), 97)
    d.table = {"all": D._table(d.all, 97), "common": D._table(d.common, 97)}
    d.best, d.found, d.pairs, d.luck, d.progress = {}, [], 0, 0, {}
    return d


def test_finds_a_planted_double_transposition(tmp_path):
    s1 = KC.myszkowski_src("CANDLE", 97)
    s2 = H.columnar_src(KC.keyword_order("TRIANGULATION"), 97, inv=True)
    ct = enc(move(move(P, s1), s2), "LUCID", KA)
    found = small(ct, tmp_path).run(time.time() + 60)
    hits = [f for f in found if f.full and f.chance < 1 and f.text == P]
    assert any(f.params["first"] == "CANDLE" and f.params["second"] == "TRIANGULATION" and f.params["second_inv"]
               for f in hits)


def test_resumes_from_the_done_list(tmp_path):
    d = small(enc(P, "LUCID", KA), tmp_path)
    d.run(time.time() + 60)
    lines = [x for x in (tmp_path / "done.txt").read_text().split("\n") if x]
    assert len(lines) == 2 * len(d.firsts)  # both stages, every first key
    again = small(enc(P, "LUCID", KA), tmp_path)
    again.done = set(lines)
    again.run(time.time() + 60)
    assert again.pairs == 0  # nothing left to do


def test_int8_table_holds_every_position():
    t, inv = D._table(KC.arrangements(["TRIANGULATION"], 97), 97)
    assert t.dtype == np.int8 and sorted(t[0].tolist()) == list(range(97))
    assert (np.argsort(t[0]) == inv[0]).all()
