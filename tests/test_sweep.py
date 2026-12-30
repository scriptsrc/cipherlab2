"""The full-match sweep must agree with the slower scoring search, and find planted answers."""
import numpy as np
import pytest

from cipherlab import hunt as H, kernels as K, kryptos as Y, kwcolumnar as KC, mixed as MX, sweep as SW
from tests.test_hunt import CRIBS, P, move
from tests.test_mixed import fits, quagmire_enc

quiet = {"workers": 2, "log": lambda m: None}


@pytest.mark.parametrize("least", [2, 3])
def test_same_full_matches_as_scoring_every_letter(least):
    # With so few letters having to agree, luck gives plenty of matches to compare.
    sw = SW.Sweep(Y.K4, Y.CRIBS, ["PALIMPSEST", "KRYPTOS", "GNOMON", "EGYPT"], least=least, **quiet)
    rows = range(0, len(sw.mx.srcs), 3)
    got = {h for h in sw.run().hits if h[2] in rows}
    cp, n, want = sw.mx.cp, len(sw.mx.cp), set()
    work = np.empty(n, np.int64), np.empty(n, np.int64), np.zeros((27, 26), np.int64), np.zeros(27, np.int64)
    for w in sw.words:
        for q, t in enumerate(sw._tables(w)):
            for a in rows:
                best = np.full((2, 3, 27), -1, np.int64)
                K.periodic_after_moving(sw.mx.srcs[a].astype(np.int64)[cp], t[6][sw.mx.c], cp, t[4][sw.mx.plain], 26, least, *work, best)
                want |= {(w, q, a, int(o), int(f), int(m)) for o, f, m in zip(*np.nonzero(best == n)) if f < 2}
    assert got == want and len(want) > (20 if least == 2 else 0)


@pytest.mark.parametrize("plain,cipher,order,src", [
    ("ABSCISSA", "ABSCISSA", 0, lambda: H.rail_src(97, 5, 3)), ("GNOMON", "", 1, lambda: H.turning_src(97, 14, 1, 8, 0)),
    ("", "GNOMON", 0, lambda: H.turning_src(97, 9, 0, 0, 0)), ("KRYPTOS", "ABSCISSA", 1, lambda: H.rail_src(97, 7, 2)),
])
def test_planted_answer_is_found_and_decrypted(plain, cipher, order, src):
    key = [9, 4, 17, 0, 22, 13]
    ct = move(quagmire_enc(P, plain, cipher, key), src()) if order == 0 else quagmire_enc(move(P, src()), plain, cipher, key)
    sw = SW.Sweep(ct, CRIBS, ["GNOMON", "ABSCISSA", "EGYPT"], **quiet).run()
    good = [f for f in sw.findings() if f.chance < 1 and fits(f.text)]
    assert any((f.params["plain"], f.params["cipher"], f.params["order"]) == (plain, cipher, order) for f in good)
    assert max(f.fit for f in good) > 0.6


@pytest.mark.parametrize("order,inv", [(0, False), (1, True)])
def test_planted_keyword_columns_are_found(order, inv):
    words = ["CLOCK", "SHADOWFORCES", "PALIMPSEST", "UNDERGROUNDLOCATION"]
    table = (*MX.build_table(words, 97), MX._keyword_name)
    src, key = H.columnar_src(KC.keyword_order("SHADOWFORCES"), 97, inv=inv), [9, 4, 17, 0, 22, 13]
    ct = move(quagmire_enc(P, "GNOMON", "", key), src) if order == 0 else quagmire_enc(move(P, src), "GNOMON", "", key)
    sw = SW.Sweep(ct, CRIBS, ["EGYPT", "GNOMON"], table=table, space=MX.SPACE, **quiet).run()
    good = [f for f in sw.findings() if f.chance < 1 and fits(f.text)]
    assert any("keyed by SHADOWFORCES" in f.model and f.params["plain"] == "GNOMON" and f.space == MX.SPACE for f in good)


def test_words_with_the_same_alphabet_are_tried_once():
    assert SW.distinct(["Clock", "CLOCKS", "CLOCCK", "AB", "ABC", "ABCD"]) == ["CLOCK", "CLOCKS", "ABC"]


def test_resumes_after_an_interruption(tmp_path, monkeypatch):
    monkeypatch.setattr(SW, "BATCH", 2)
    ct = move(quagmire_enc(P, "GNOMON", "GNOMON", [9, 4, 17, 0, 22]), H.rail_src(97, 5, 3))
    words = ["GNOMON", "EGYPT", "BERLIN", "CLOCK", "SHADOW"]
    whole = SW.Sweep(ct, CRIBS, words, **quiet).run()
    SW.Sweep(ct, CRIBS, words, out=tmp_path, **quiet).run(batches=1)
    with open(tmp_path / "sweep.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"done": 4, "ta')  # stopped while writing
    again = SW.Sweep(ct, CRIBS, words, out=tmp_path, **quiet)
    assert again.done == 2
    again.run()
    assert (again.done, again.tabs, again.hits) == (whole.done, whole.tabs, whole.hits) and whole.hits
    with pytest.raises(ValueError, match="different search"):
        SW.Sweep(ct, CRIBS, words[:3], out=tmp_path, **quiet)


def test_more_matches_than_there_is_room_for():
    sw = SW.Sweep(Y.K4, Y.CRIBS, ["EGYPT"], least=1, **quiet).run()
    assert len(sw.hits) > 1000 and len(set(sw.hits)) == len(sw.hits)


def test_the_report_counts_luck(tmp_path):
    text = SW.report(Y.K4, Y.CRIBS, ["EGYPT", "BERLIN"], out=tmp_path, **quiet)
    assert "Luck alone would give about" in text and "Full matches: 0" in text
    assert (tmp_path / "summary.txt").read_text(encoding="utf-8").startswith("Turned grids")
