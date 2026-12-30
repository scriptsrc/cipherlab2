"""A running key with moved letters: planted answers must be found, even with key letters wrong."""
import numpy as np
import pytest

from cipherlab import cribs as X, hunt as H, kryptos as Y, kwcolumnar as KC, lang as L, mixed as MX, movedkey as MK, samples as S
from tests.test_hunt import CRIBS, KA, P, move

BOOK = L.to_text(L.letters(S.MOBY + S.ALICE + S.CITIES))  # P is from HOLMES, so the key is never the plaintext
AZ = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
quiet = {"workers": 2, "log": lambda m: None}


def enc(text, key, alpha, fam):
    a, k = [alpha.index(ch) for ch in text], [alpha.index(ch) for ch in key]
    return "".join(alpha[[(x + y) % 26, (y - x) % 26, (x - y) % 26][fam]] for x, y in zip(a, k))


def planted(order, alpha, fam, src, key):
    return move(enc(P, key, alpha, fam), src) if order == 0 else enc(move(P, src), key, alpha, fam)


@pytest.mark.parametrize("order,alpha,fam,src", [
    (0, KA, 0, lambda: H.turning_src(97, 14, 1, 8, 0)), (1, AZ, 1, lambda: H.rail_src(97, 5, 3)),
    (0, AZ, 2, lambda: H.rail_src(97, 7, 2)), (1, KA, 2, lambda: H.turning_src(97, 9, 0, 0, 0)),
    (0, AZ, 0, lambda: np.arange(97)),
])
def test_planted_answer_is_found_and_decrypted(order, alpha, fam, src):
    start = 300
    ct = planted(order, alpha, fam, src(), BOOK[start : start + 97])
    found = MK.MovedKey(ct, CRIBS, {"book": BOOK}, **quiet).run().findings()
    assert found and found[0].text == P and found[0].hits == 24 and found[0].chance < 1e-9
    assert found[0].params["start"] == start and (found[0].params["order"], found[0].params["fam"]) == (order, fam)
    assert found[0].fit > 0.6


def test_backwards_text_and_keyword_columns():
    table = (*MX.build_table(["CLOCK", "SHADOWFORCES", "PALIMPSEST"], 97), MX._keyword_name)
    src = H.columnar_src(KC.keyword_order("SHADOWFORCES"), 97)
    ct = planted(1, KA, 0, src, BOOK[::-1][40:137])
    found = MK.MovedKey(ct, CRIBS, {"book": BOOK}, table, **quiet).run().findings()
    assert found[0].text == P and found[0].params["direction"] == "backwards" and "keyed by SHADOWFORCES" in found[0].what


@pytest.mark.parametrize("wrong", [1, 4, 7, 8])
def test_key_letters_wrong_at_the_clues(wrong):
    # Typos in the book where the known letters fall: up to MISSES are allowed, one more is not.
    src, start = H.rail_src(97, 5, 3), 200
    key = list(BOOK[start : start + 97])
    ct = planted(0, AZ, 0, src, "".join(key))
    known = sorted(X.letters_at(CRIBS))
    book = list(BOOK)
    for p in known[:: 3][:wrong]:
        book[start + p] = "Q" if book[start + p] != "Q" else "Z"
    found = MK.MovedKey(ct, CRIBS, {"book": "".join(book)}, **quiet).run().findings()
    if wrong <= MK.MISSES:
        assert [(f.hits, f.params["start"]) for f in found] == [(24 - wrong, start)]
    else:
        assert not found


def test_a_key_may_not_run_across_two_texts():
    T, segs, bits, valid = MK.text_bits({"a": BOOK[:200], "b": BOOK[200:400], "short": "ABC"}, 97)
    starts = [o for o in range(len(valid) * 64) if int(valid[o // 64]) >> (o % 64) & 1]
    assert len(segs) == 4 and len(starts) == 4 * (200 - 97 + 1)
    assert all(any(at <= o and o + 97 <= at + n for _, _, at, n in segs) for o in starts)
    for x in range(26):  # the bitsets agree with the letters
        got = [o for o in range(len(T)) if int(bits[x, o // 64]) >> (o % 64) & 1]
        assert got == np.nonzero(T == x)[0].tolist()


def test_luck_matches_what_is_found():
    # With one short clue, many starts fit by luck: the count found should be near the count predicted.
    mk = MK.MovedKey(Y.K4, (X.Crib(64, "BERLINCLOCK"),), {"book": BOOK * 3}, misses=4, **quiet).run()
    assert 0.6 < len(mk.hits) / mk.luck() < 1.6 and len(mk.hits) > 20


def test_k4_with_the_kryptos_texts():
    text = MK.report(Y.K4, Y.CRIBS, Y.running_key_texts(), **quiet)
    assert "Found: 0 with 17 or more right" in text
