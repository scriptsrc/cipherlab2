"""Chaocipher: Rubin's published example, round trips, and a planted keyword pair under K4's cribs."""
import time

import numpy as np

from cipherlab import chaocipher as CH, cribs as X, kryptos as Y


def arr(s):
    return np.array([ord(ch) - 65 for ch in s], np.int64)


LEFT, RIGHT = arr("HXUCZVAMDSLKPEFJRIGTWOBNYQ"), arr("PTLNBQDEOYSFAVZKGJRIHWXUMC")


def test_rubins_example():
    assert CH.encrypt("WELLDONEISBETTERTHANWELLSAID", LEFT, RIGHT) == "OAHQHCNYNXTSZJRRHJBYHQKSOUJY"
    assert CH.decrypt("OAHQHCNYNXTSZJRRHJBYHQKSOUJY", LEFT, RIGHT) == "WELLDONEISBETTERTHANWELLSAID"


def planted(left_word, right_word):
    p = list("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGANDKEEPSONRUNNINGEASTNORTHEASTUNTILITREACHESTHEBERLINCLOCK"
             "ATNOON"[:97])
    for pos, v in X.letters_at(Y.CRIBS).items():
        p[pos] = chr(65 + v)
    p = "".join(p)
    return p, CH.encrypt(p, CH.alphabet(left_word), CH.alphabet(right_word))


def test_keyword_pair_found():
    p, ct = planted("KRYPTOS", "ANALEMMA")
    ch = CH.Chao(ct, Y.CRIBS, workers=2, words=["GNOMON", "ANALEMMA", "SHADOW"])
    ch.keywords()
    assert [f.text for f in ch.found] == [p]
    assert ch.found[0].chance < 1e-20


def test_resume_skips_finished_words(tmp_path):
    p, ct = planted("KRYPTOS", "ANALEMMA")
    done = tmp_path / "done.txt"
    ch = CH.Chao(ct, Y.CRIBS, workers=2, done_file=done, words=["GNOMON"])
    ch.keywords()
    again = CH.Chao(ct, Y.CRIBS, workers=2, done_file=done, words=["GNOMON"])
    again.keywords()
    assert again.pairs_tried == 0


def test_guided_search_runs_and_judges_by_english():
    ch = CH.Chao(Y.K4, Y.CRIBS, workers=1, words=[])
    ch.anneal(time.time() + 3, steps=5000, seed=1)
    b = ch.anneal_best
    assert ch.restarts >= 1 and 0 <= b.hits <= 24
    assert b.chance == float("inf") or b.fit > CH.ENGLISH  # crib letters alone never count as evidence
