import numpy as np
import pytest

from cipherlab import analysis, ciphers as C, lang as L, polybius, samples as S, solvers

FULL = L.to_text(L.letters(S.HOLMES + S.ALICE + S.MOBY + S.CITIES))
ZEBRAS = C.playfair_square("ZEBRAS")
GERMAN = C.adfgvx_square("NACHTBOMMENWERPER")


def crack(text, lang="en", **hints):
    r = analysis.analyze(text, lang)
    return r, solvers.run(r, solvers.jobs_for([r.suggestions[0].solver], lang), hints)


def test_wikipedia_examples():
    ct = C.nihilist("DYNAMITE WINTER PALACE", ZEBRAS, "RUSSIAN")
    assert ct == "37 106 62 36 67 47 86 26 104 53 62 77 27 55 57 66 55 36 54 27"
    assert C.unnihilist(ct, ZEBRAS, "RUSSIAN") == "DYNAMITEWINTERPALACE"
    secret = "BTALPDHOZKQFVSNGICUXMREWY"
    assert C.adfgvx("Attack at once", secret, "CARGO") == "FAXDFADDDGDGFFFAFAXAFAFX"
    assert GERMAN == "NA1C3H8TB2OME5WRPD4F6G7I9J0KLQSUVXYZ"
    assert C.adfgvx("attack at 1200am", GERMAN, "PRIVACY") == "DGDDDAGDDGAFADDFDADVDVFAADVX"
    assert C.adfgvx("DGDDDAGDDGAFADDFDADVDVFAADVX", GERMAN, "PRIVACY", decrypt=True) == "ATTACKAT1200AM"


def test_nihilist_period_and_key():
    x = polybius.nihilist_numbers(C.nihilist(FULL[:150], ZEBRAS, "PETERSBURG"))
    assert polybius.nihilist_period(x) == 10
    _, res = crack(C.nihilist(FULL[:150], ZEBRAS, "PETERSBURG"))
    assert res[0].verdict == "Solved" and res[0].text.startswith("TOSHERLOCKHOLMES")
    # B and G never occur in this text, so their cells can't be named.
    assert res[0].key.startswith("PETERS?UR? (numbers 43 12 45 12 14 21 13 51 14 25)")


@pytest.mark.parametrize("n,key", [(80, "RUSSIAN"), (200, "TSAR")])
def test_nihilist_cracked(n, key):
    r, res = crack(C.nihilist(FULL[100 : 100 + n], C.playfair_square("NARODNAYA VOLYA"), key))
    assert r.suggestions[0].solver == "nihilist"
    want = FULL[100 : 100 + n].replace("J", "I")
    assert res[0].verdict == "Solved"
    # A letter that occurs only once can only be guessed, which short texts show.
    assert sum(a == b for a, b in zip(res[0].text, want)) >= 0.95 * n


@pytest.mark.parametrize("word", ["CARGO", "PRIVACY", "GERMAN", "BERLINWALL", "KAISERWILHELM"])
def test_adfgvx_cracked(word):
    t = FULL[:300]
    r, res = crack(C.adfgvx(t, GERMAN, word))
    assert r.suggestions[0].solver == "adfgvx"
    assert res[0].verdict == "Solved" and res[0].text[:100] == t[:100]
    assert f"{len(word)} columns" in res[0].cipher


def test_adfgx_cracked():
    r, res = crack(C.adfgvx(FULL[:200], ZEBRAS, "CARGO"))
    assert r.suggestions[0].title == "ADFGX" and res[0].cipher.startswith("ADFGX,")
    assert res[0].verdict == "Solved" and res[0].text[:60] == FULL[:60]


def test_adfgvx_with_digits_in_the_plaintext():
    t = "THE ATTACK BEGINS AT 0400 ON THE 21ST " + FULL[:250]
    _, res = crack(C.adfgvx(t, GERMAN, "PRIVACY"))
    assert res[0].verdict == "Solved" and FULL[:60] in res[0].text


def test_shuffled_not_solved():
    rng = np.random.default_rng(1)
    for make in (lambda t: C.nihilist(t, ZEBRAS, "RUSSIAN"), lambda t: C.adfgvx(t, GERMAN, "PRIVACY")):
        shuffled = L.to_text(rng.permutation(L.letters(FULL[:200])))
        for lang in ("en", "fr"):
            assert all(c.verdict != "Solved" for c in crack(make(shuffled), lang)[1])


def test_random_adfgvx_letters_not_solved():
    t = "".join(np.random.default_rng(2).choice(list("ADFGVX"), 300))
    assert all(c.verdict != "Solved" for c in crack(t)[1])


def test_lookalikes_not_claimed():
    # Decimal character codes are not Nihilist numbers (they end in 1, or vary too much), and
    # ordinary words made of A D F G V X letters are too short to be ADFGVX.
    assert analysis.analyze("72 101 108 108 111 32 119 111 114 108 100 " * 3).suggestions[0].solver != "nihilist"
    assert all(s.solver != "adfgvx" for s in analysis.analyze("A DAD GAVE A FAD").suggestions)
    assert analysis.analyze(S.HOLMES).suggestions[0].solver == "plain"


def test_nihilist_sample_is_not_read_as_hex():
    r = analysis.analyze(S.BY_ID["nihilist"].text)
    assert r.layers == [] and r.suggestions[0].solver == "nihilist"
