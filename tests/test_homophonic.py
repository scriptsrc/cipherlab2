import numpy as np
import pytest

from cipherlab import analysis, ciphers as C, lang as L, samples as S, solvers

FULL = L.to_text(L.letters(S.HOLMES + S.ALICE + S.MOBY))
SYMBOLS = [c for c in S.Z408 if not c.isspace()]


def crack(text, lang="en"):
    r = analysis.analyze(text, lang)
    return solvers.run(r, solvers.jobs_for([s.solver for s in r.suggestions], lang))


def test_zodiac_shape_and_suggestion():
    r = analysis.analyze(S.Z408)
    assert (len(r.tokens), len(r.names)) == (408, 54)
    assert r.suggestions[0].solver == "homophonic"


def test_zodiac_reads_through_to_the_end():
    text = crack(S.Z408)[0].text
    for phrase in ("BECAUSEITISSOMUCHFUN", "WILDGAME", "REBORNINPARADICE", "IWILLNOTGIVEYOUMYNAME"):
        assert phrase in text


@pytest.mark.parametrize("n", [250, 400])
def test_numbers(n):
    best = crack(C.homophonic(FULL[:n], C.number_table(L.UNI["en"]), n))[0]
    assert np.mean([a == b for a, b in zip(best.text, FULL)]) > 0.95 and best.verdict == "Solved"


@pytest.mark.parametrize("lang", ["fr", "de", "es", "it"])
@pytest.mark.slow
def test_wrong_language_not_solved(lang):
    assert all(c.verdict != "Solved" for c in crack(S.Z408, lang))


@pytest.mark.parametrize("n", [100, 180, pytest.param(250, marks=pytest.mark.slow), pytest.param(408, marks=pytest.mark.slow)])
@pytest.mark.parametrize("seed", [1, 2])
def test_shuffled_not_solved(n, seed):
    t = "".join(np.random.default_rng(seed).permutation(SYMBOLS)[:n])
    assert all(c.verdict != "Solved" for c in crack(t))


@pytest.mark.parametrize("text", [S.HOLMES, S.VERNE, S.CITIES.lower(), S.HOLMES + " (1891) [sic]; \"ok\"?! #1 @home", S.K4, S.GOLD_BUG,
                                  "def f(x): return {'a': [1, 2, 3], 'b': x**2 + 7} # Some Python code, not a cipher at all"])
def test_ordinary_text_not_mistaken(text):
    assert analysis.analyze(text).tokens is None
