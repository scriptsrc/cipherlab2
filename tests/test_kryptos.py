import numpy as np
import pytest

from cipherlab import analysis, kernels as K, lang as L, samples as S, solvers


def crack(text, only=None, lang=None, **hints):
    r = analysis.analyze(text, lang)
    return solvers.run(r, solvers.jobs_for(only or [s.solver for s in r.suggestions if s.weight >= 0.3], lang), hints)


def test_k2_whole_text_with_default_attacks():
    best = crack(S.K2, alphabet="KRYPTOS")[0]
    text = L.to_text(L.letters(best.text))
    assert best.key == "ABSCISSA" and text.endswith("FORTYFOURSECONDSWESTIDBYROWS")
    assert best.text.count("?") == 3


def test_k3_whole_text_with_default_attacks():
    best = crack(S.K3)[0]
    assert best.solver == "turning" and best.verdict == "Solved"
    assert best.text.endswith("CANYOUSEEANYTHINGQ")


@pytest.mark.parametrize("n,w1,w2", [(100, 7, 0), (101, 9, 13), (300, 21, 8)])
def test_turning_is_undone(n, w1, w2):
    text = L.letters(S.HOLMES + S.MOBY)[:n].astype(np.int64)
    for w in (w1, w2):
        if w:
            out = np.empty(n, np.int64)
            # Undoing a turn means putting each letter back where the turn took it from.
            K.turn_grid(np.arange(n), w, True, out)
            back = np.empty(n, np.int64)
            back[out] = text
            text = back
    best = crack(L.to_text(text), ["turning"], "en")[0]
    assert best.text == L.to_text(L.letters(S.HOLMES + S.MOBY)[:n]) and best.verdict == "Solved"


@pytest.mark.parametrize("n", [30, 60, 100, 336])
def test_scrambled_not_solved(n):
    for seed in range(6):
        t = np.random.default_rng(seed).permutation(L.letters(S.K3))[:n]
        assert all(c.verdict != "Solved" for c in crack(L.to_text(t), ["turning"], "en"))
