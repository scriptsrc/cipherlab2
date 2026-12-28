"""Poem code: the poems match the solved K1-K3 texts, and a planted message is found."""
import numpy as np

from cipherlab import kryptos as Y, lang as L, poemcode as PC
from cipherlab.hunt import columnar_src
from tests.test_hunt import CRIBS, KA, P, enc, move


def test_poems_match_the_solved_plaintexts():
    for k in ("K1", "K3"):
        assert L.to_text(L.letters(PC.POEMS[k])) == Y.SOLVED[k][1]
    k2 = L.to_text(L.letters(PC.POEMS["K2"]))
    # the solved text keeps the carved ending (ID BY ROWS); the poem uses the 2006 correction
    assert k2.endswith("WESTXLAYERTWO") and Y.SOLVED["K2"][1].startswith(k2[:-len("XLAYERTWO")])


def planted(combo, twice):
    ws = PC.words_of(PC.POEMS["K1"])
    key = "".join(ws[i] for i in combo)
    s1 = columnar_src(np.argsort(L.letters(key), kind="stable"), 97)
    moved = move(move(P, s1), s1) if twice else move(P, s1)
    return enc(moved, "LUCID", KA), [ws[i] for i in combo]


def test_finds_a_planted_poem_code():
    for twice in (True, False):
        ct, words = planted([0, 3, 5, 8, 12], twice)
        pc = PC.PoemCode(ct, CRIBS, poems={"K1": PC.POEMS["K1"]}, workers=2)
        pc.run()
        hits = [f for f in pc.found if f.text == P and f.chance < 1e-6]
        assert any(f.params["words"] == words and f.params["variant"] == int(twice) for f in hits)


def test_any_order_finds_words_written_out_of_order(tmp_path):
    ws = PC.words_of(PC.POEMS["K1"])
    words = [ws[8], ws[2], ws[5], ws[0]]  # four words, not in the poem's order
    key = "".join(words)
    s1 = columnar_src(np.argsort(L.letters(key), kind="stable"), 97)
    ct = enc(move(move(P, s1), s1), "LUCID", KA)
    done = tmp_path / "done.txt"
    pc = PC.PoemCode(ct, CRIBS, poems={"K1": PC.POEMS["K1"]}, workers=2, choose=(4,), any_order=True,
                     done_file=str(done))
    pc.run()
    assert any(f.params["words"] == words and f.text == P for f in pc.found)
    again = PC.PoemCode(ct, CRIBS, poems={"K1": PC.POEMS["K1"]}, workers=2, choose=(4,), any_order=True,
                        done_file=str(done))
    again.run()
    assert again.keys == pc.keys and not again.found  # resumed: every part already done
