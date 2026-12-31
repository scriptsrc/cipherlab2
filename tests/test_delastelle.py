import numpy as np
import pytest

from cipherlab import analysis, ciphers as C, delastelle, lang as L, samples as S, solvers

FULL = L.to_text(L.letters(S.HOLMES + S.ALICE + S.MOBY + S.CITIES))
SCRAMBLED = "QXKZWVGPYBFMLUDCHRSNIOATE"
ZEBRAS = C.playfair_square("ZEBRAS")
# Wikipedia's squares leave out Q rather than J.
EXAMPLE, KEYWORD = "EXAMPLBCDFGHIJKNORSTUVWYZ", "KEYWORDABCFGHIJLMNPSTUVXZ"


def crack(text, only, lang="en", **hints):
    r = analysis.analyze(text, lang)
    return r, solvers.run(r, solvers.jobs_for([only], lang), hints)


def test_wikipedia_examples():
    assert C.two_square("help me obi wan kenobi", EXAMPLE, KEYWORD) == "HEDLXWSDJYANHOTKDG"
    plain = "ABCDEFGHIJKLMNOPRSTUVWXYZ"
    assert C.four_square("help me obi wan kenobi", EXAMPLE, KEYWORD, plain=plain) == "FYGMKYHOBXMFKKKIMD"
    assert C.bifid("flee at once", "BGWKZQPNDSIOAXEFCLUMTHYVR") == "UAEOLWRINS"
    cube = C.trifid_cube("FELIX MARIE DELASTELLE")
    assert cube == "FELIXMARDSTBCGHJKNOPQUVWYZ+"
    assert C.trifid("aide-toi, le ciel t'aidera", cube, 5) == "FMJFVOISSUFTFPUFEQQC"


@pytest.mark.parametrize("period", [0, 4, 7])
def test_round_trips(period):
    t = FULL[:101].replace("J", "I")
    assert C.bifid(C.bifid(t, SCRAMBLED, period), SCRAMBLED, period, decrypt=True) == t
    cube = C.trifid_cube("QUICKBROWN")
    assert C.trifid(C.trifid(FULL[:101], cube, period), cube, period, decrypt=True) == FULL[:101]
    even = t[:100]
    assert C.four_square(C.four_square(even, SCRAMBLED, ZEBRAS), SCRAMBLED, ZEBRAS, decrypt=True) == even
    for side in (False, True):
        ct = C.two_square(even, SCRAMBLED, ZEBRAS, horizontal=side)
        assert C.two_square(ct, SCRAMBLED, ZEBRAS, horizontal=side, decrypt=True) == even


@pytest.mark.parametrize("solver,make,n", [
    ("bifid", lambda t: C.bifid(t, SCRAMBLED, 7), 150),
    ("foursquare", lambda t: C.four_square(t, SCRAMBLED, ZEBRAS), 300),
    ("twosquare", lambda t: C.two_square(t, SCRAMBLED, ZEBRAS), 300),
    pytest.param("twosquare", lambda t: C.two_square(t, SCRAMBLED, ZEBRAS, horizontal=True), 300, marks=pytest.mark.slow),
    pytest.param("trifid", lambda t: C.trifid(t, C.trifid_cube("QUICKBROWN"), 5), 300, marks=pytest.mark.slow),
])
def test_cracked_without_the_key(solver, make, n):
    t = FULL[100 : 100 + n]
    r, res = crack(make(t), solver)
    assert next(s for s in r.suggestions if s.solver == solver).weight >= 0.3, "switched on by default"
    assert res[0].verdict == "Solved", res[0]
    assert res[0].text[:60] == t.replace("J", "I")[:60] if solver != "trifid" else res[0].text[:60] == t[:60]


@pytest.mark.slow
def test_keyword_hints():
    t = FULL[:120]
    _, res = crack(C.bifid(t, C.playfair_square("KRYPTOS"), 6), "bifid", alphabet="kryptos")
    assert res[0].text.startswith("TOSHERLOCKHOLMES") and "period 6" in res[0].key
    _, res = crack(C.four_square(FULL[:200], C.playfair_square("EXAMPLE"), C.playfair_square("KEYWORD")), "foursquare",
                   alphabet="example, keyword")
    assert res[0].text.startswith("TOSHERLOCKHOLMES") and res[0].verdict == "Solved"


@pytest.mark.parametrize("solver", ["bifid", "foursquare", "twosquare", pytest.param("trifid", marks=pytest.mark.slow)])
@pytest.mark.parametrize("n", [100, pytest.param(200, marks=pytest.mark.slow)])
def test_shuffled_not_solved(solver, n):
    a = np.random.default_rng(n).permutation(L.letters(FULL.replace("J", "I")))[:n]
    assert all(c.verdict != "Solved" for c in crack(L.to_text(a), solver)[1])


@pytest.mark.parametrize("solver", ["bifid", "foursquare"])
@pytest.mark.parametrize("lang", ["fr", "de"])
@pytest.mark.slow
def test_shuffled_not_solved_in_other_languages(solver, lang):
    a = np.random.default_rng(7).permutation(L.letters(FULL.replace("J", "I")))[:200]
    assert all(c.verdict != "Solved" for c in crack(L.to_text(a), solver, lang)[1])


@pytest.mark.slow
def test_random_letters_not_solved():
    t = L.to_text(np.random.default_rng(3).integers(0, 26, 240))
    for solver in delastelle.SOLVERS:
        assert all(c.verdict != "Solved" for c in crack(t, solver)[1]), solver


def test_trifid_symbol_kept():
    ct = C.trifid(FULL[:200], C.trifid_cube("QUICKBROWN"), 5)
    assert "+" in ct and analysis.analyze(ct).suggestions[0].solver == "trifid"


def test_ordinary_text_with_plus_not_called_trifid():
    assert all(s.solver != "trifid" or s.weight < 0.3 for s in analysis.analyze("1 + 1 = 2, " + S.HOLMES).suggestions)
