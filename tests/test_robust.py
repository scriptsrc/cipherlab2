"""Crib checks must still find a planted answer when one crib letter is wrong or a crib is a place off."""
import dataclasses
import pytest

from cipherlab import cribs as X, hunt as H, robust as R
from tests.test_hunt import CRIBS, KA, P, enc

THEMES = ["Berlin Wall and Moscow keywords"]


def strong(results, group):
    return [f for g, _, _, res in results if g == group for f in res if f.full and f.chance < 1 and f.text == P]


def test_crib_sets():
    v = R.variants(CRIBS, 97)
    groups = [g for g, _, _ in v]
    assert groups.count("as published") == 1 and groups.count("each crib alone") == 2
    assert groups.count("shifted") == 8 and groups.count("one letter wrong") == 24
    for _, _, cs in v:
        X.letters_at(cs)  # every set is self-consistent


def test_one_wrong_crib_letter_is_a_near_miss():
    ct = enc(P, "MOSCOWRULES", KA)
    bad = list(CRIBS)
    w = bad[1].word
    bad[1] = dataclasses.replace(bad[1], word=w[:3] + ("A" if w[3] != "A" else "B") + w[4:])
    res = R.run(ct, bad, log=lambda m: None, only=THEMES)
    assert not strong(res, "as published")
    found = strong(res, "one letter wrong")
    assert found and all("left out" in f.model for f in found)


def test_a_crib_a_place_off_is_found_by_shifting():
    ct = enc(P, "MOSCOWRULES", KA)
    off = [CRIBS[0], dataclasses.replace(CRIBS[1], start=CRIBS[1].start + 1)]  # the right word, published a place late
    res = R.run(ct, off, log=lambda m: None, only=THEMES)
    assert not strong(res, "as published")
    assert any("at 64 instead of 65" in f.model for f in strong(res, "shifted"))
    assert strong(res, "each crib alone")


@pytest.mark.slow
def test_dictionary_keys_find_a_rare_word():
    ct = enc(P, "ANALEMMA", KA)
    hits = [f for f in H.dictionary_keys(ct, CRIBS) if f.full and f.text == P]
    assert any(f.params["key"] == "ANALEMMA" and f.chance < 1e-6 for f in hits)
