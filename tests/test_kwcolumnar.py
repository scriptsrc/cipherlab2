"""Keyword columnar must find planted standard and Myszkowski transpositions."""
from cipherlab import hunt as H, kwcolumnar as KC
from tests.test_hunt import CRIBS, KA, P, enc, move

WORDS = ["CLOCK", "KNIGHTSHOSPITALLERS", "SHADOWFORCES", "PALIMPSEST", "UNDERGROUNDLOCATION"]


def strong(found, kind):
    return [f for f in found if f.full and f.chance < 1 and f.text == P and f.params["kind"] == kind]


def test_myszkowski_without_repeats_is_standard_columnar():
    assert (KC.myszkowski_src("BERLIN", 97) == H.columnar_src(KC.keyword_order("BERLIN"), 97)).all()


def test_myszkowski_reads_repeated_letters_together():
    # ABA: columns 0 and 2 (A) are read row by row together, then column 1 (B)
    assert KC.myszkowski_src("ABA", 7).tolist() == [0, 5, 1, 2, 6, 3, 4]


def test_finds_a_wide_myszkowski():
    ct = enc(move(P, KC.myszkowski_src("KNIGHTSHOSPITALLERS", 97)), "WALL", KA)
    assert any(f.params["key"] == "KNIGHTSHOSPITALLERS" for f in strong(KC.search(ct, CRIBS, WORDS), "Myszkowski"))


def test_finds_a_wide_standard_columnar_written_in_columns():
    src = H.columnar_src(KC.keyword_order("UNDERGROUNDLOCATION"), 97, inv=True)
    ct = enc(move(P, src), "EGYPT", KA)
    assert any(f.params["key"] == "UNDERGROUNDLOCATION" and f.params["inv"]
               for f in strong(KC.search(ct, CRIBS, WORDS), "standard"))


def test_words_with_one_arrangement_are_tried_once():
    # all four give standard order 0-1-2-3; AABC and CCDE also give one Myszkowski arrangement
    arr = KC.arrangements(["ABCD", "BCDE", "AABC", "CCDE"], 97)
    assert [(w, kind) for w, kind, _ in arr] == [("ABCD", "standard"), ("AABC", "Myszkowski")]
