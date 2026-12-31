import numpy as np
import pytest

from cipherlab import analysis, ciphers as C, lang as L, samples as S, solvers

FULL = L.to_text(L.letters(S.HOLMES + S.ALICE + S.MOBY))
SCRAMBLED = "QXKZJWVGPYBFMLUDCHRSNIOATE"


def crack(text, lang="en", only=("playfair",), **hints):
    r = analysis.analyze(text, lang)
    return r, solvers.run(r, solvers.jobs_for(only, lang), hints)


def test_encryption_matches_wikipedia_example():
    assert C.playfair("Hide the gold in the tree stump", "playfair example") == "BMODZBXDNABEKUDMUIXMMOUVIF"


def test_pt109_transcription():
    text = C.playfair(S.PT109, "ROYAL NEW ZEALAND NAVY", decrypt=True)
    assert text.startswith("PTBOATONEOWENINELOSTINACTIONINBLACKETTSTRAIT") and text.endswith("REQUESTANYINFORMATIONX")


@pytest.mark.slow
def test_pt109_cracked_without_the_key():
    _, res = crack(S.PT109)
    assert "LOSTINACTIONINBLACKETTSTRAITTWOMILES" in res[0].text and res[0].verdict == "Solved"


@pytest.mark.slow
def test_keyword_hint():
    _, res = crack(S.PT109, alphabet="Royal New Zealand Navy")
    assert res[0].text.startswith("PTBOATONEOWENINELOST")


@pytest.mark.parametrize("start,n", [(0, 260), (100, 150), (250, 200)])
def test_scrambled_square(start, n):
    r, res = crack(C.playfair(FULL[start : start + n], SCRAMBLED))
    assert "playfair" in [s.solver for s in r.suggestions[:1]]
    assert res[0].verdict == "Solved"
    assert res[0].text[:60] == FULL[start : start + n].replace("J", "I")[:60]


def test_french():
    _, res = crack(C.playfair(S.VERNE, SCRAMBLED), "fr")
    assert res[0].text.startswith("LANNEEFUTMARQUEEPARUNEVENEMENTBIZARRE")


@pytest.mark.parametrize("n", [60, 80, pytest.param(100, marks=pytest.mark.slow), 160])
@pytest.mark.parametrize("seed", [0, 1])
def test_shuffled_not_solved(n, seed):
    a = np.random.default_rng(seed).permutation(L.letters(C.playfair(FULL, "MONARCHY")))[:n]
    assert all(c.verdict != "Solved" for c in crack(L.to_text(a))[1])


def test_other_samples_not_called_playfair():
    for s in S.SAMPLES:
        if s.id not in ("playfair", "pt109"):
            first = analysis.analyze(s.text).suggestions[0].solver
            assert first != "playfair", s.id


def test_pt109_suggests_playfair_by_default():
    # 0.3 and up are switched on without the user having to choose them.
    assert next(s for s in analysis.analyze(S.PT109).suggestions if s.solver == "playfair").weight >= 0.3
