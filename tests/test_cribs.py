import pytest

from cipherlab import analysis, cribs as X, kryptos as Y, lang as L, samples as S, solvers

K4 = L.letters(S.K4)


def test_parse():
    assert X.parse("22:east, 64=BERLIN;  70:CLOCK") == [X.Crib(22, "EAST"), X.Crib(64, "BERLIN"), X.Crib(70, "CLOCK")]
    assert X.parse("  ") == []
    for bad in ("BERLIN", "0:A", "12:"):
        with pytest.raises(ValueError):
            X.parse(bad)
    with pytest.raises(ValueError):
        X.letters_at(X.parse("1:AB 2:C"))


def test_clues_sit_on_the_published_ciphertext_letters():
    # Guards against a typo in K4 or in a clue: these are the letters Sanborn named.
    s = L.to_text(K4)
    assert len(s) == 97
    for start, cipher, plain in ((22, "FLRV", "EAST"), (26, "QQPRNGKSS", "NORTHEAST"), (64, "NYPVTT", "BERLIN"), (70, "MZFPK", "CLOCK")):
        assert s[start - 1 : start - 1 + len(cipher)] == cipher
        assert "".join(chr(65 + X.letters_at(Y.CRIBS)[start - 1 + i]) for i in range(len(plain))) == plain


def test_implied_key_recovers_k1():
    k1 = L.letters(S.K1)
    key = X.implied_key(k1, X.parse("1:BETWEENSUBTLESHADING"), "vigenere", "KRYPTOS")
    assert X.key_text(key, "KRYPTOS") == "PALIMPSESTPALIMPSEST"
    assert 10 in X.consistent_periods(key, 19)


def test_what_k4_clues_prove():
    assert X.transposition_shortfall(K4, Y.CRIBS) == {"E": (3, 2)}
    assert X.self_encrypted(K4, Y.CRIBS) == [33, 74]
    assert X.untestable_periods(X.letters_at(Y.CRIBS), 48) == [27, 28, 29]
    for a in ("", "KRYPTOS"):
        for fam in X.FAMILIES:
            assert X.consistent_periods(X.implied_key(K4, Y.CRIBS, fam, a), 48) == []
    # The Vigenère key letters the K4 community publishes.
    assert X.key_text(X.implied_key(K4, Y.CRIBS)) == "BLZCDCYYGCKAZMUYKLGKORNA"


def test_solved_sections_are_derived_correctly():
    assert Y.SOLVED["K1"][1].endswith("NUANCEOFIQLUSION")
    assert "UNDERGRUUND" in Y.SOLVED["K2"][1] and Y.SOLVED["K2"][1].endswith("SECONDSWESTIDBYROWS")
    assert Y.SOLVED["K3"][1].startswith("SLOWLYDESPARATLYSLOWLY") and Y.SOLVED["K3"][1].endswith("CANYOUSEEANYTHINGQ")


def test_every_clue_is_labelled():
    assert {c.kind for c in Y.CLUES} == {"crib", "hint", "context"}
    assert all(c.source for c in Y.CLUES)
    assert sum(c.kind == "crib" for c in Y.CLUES) == 4


def test_cribkey_finds_k1_from_one_word():
    r = analysis.analyze(S.K1, None, "27:ABSENCE")
    best = solvers.run(r, [("cribkey", "en")], {"cribs": "27:ABSENCE"})[0]
    assert best.key.startswith("PALIMPSEST") and best.cribs == (7, 7) and best.verdict == "Solved"


def test_cribkey_does_not_pretend_on_k4():
    r = analysis.analyze(S.K4, None, Y.CRIB_TEXT)
    best = solvers.run(r, [("cribkey", "en")], {"cribs": Y.CRIB_TEXT})[0]
    assert best.verdict == "Unlikely" and best.cribs[1] == 24 and best.cribs[0] < 24


def test_wrong_cribs_sink_a_good_reading():
    s = S.BY_ID["caesar"]
    r = analysis.analyze(s.text)
    right = solvers.run(r, [("caesar", "en")], {"cribs": "1:ALICE"})[0]
    wrong = solvers.run(r, [("caesar", "en")], {"cribs": "1:BOB"})[0]
    assert right.verdict == "Solved" and right.cribs == (5, 5)
    assert wrong.verdict == "Unlikely" and wrong.cribs == (0, 3) and "known plaintext" in wrong.caution


def test_k4_analysis_rules_out_transposition():
    r = analysis.analyze(S.K4, None, Y.CRIB_TEXT)
    assert r.suggestions[0].solver == "cribkey"
    assert all(s.weight <= 0.02 for s in r.suggestions if s.solver in ("columnar", "rail", "turning"))
    assert analysis.analyze("HELLO", None, "4:LOWER").crib_facts == ["LOWER at 4 runs past the end (5 letters)."]
    assert not analysis.analyze("HELLO", None, "4:LOWER").cribs


def test_chance_best():
    assert solvers.chance_best(1, 24) <= 2
    assert 7 <= solvers.chance_best(25_000_000, 24) <= 10


def test_sheet_mentions_every_clue():
    text = Y.sheet()
    assert "BERLINCLOCK" in text and "EASTNORTHEAST" in text and "Paradigm" in text and "1986" in text
