"""Any one scrambled alphabet on both sides, with a repeating key and keyword columns."""
import itertools

import numpy as np
import pytest

from cipherlab import cribs as X, kryptos, lang as L, mixed as MX, samealphabet as SA

WORDS = ["BERLIN", "ALEXANDERPLATZ", "WELTZEITUHR", "PALIMPSEST", "EGYPT", "CARTER", "SHADOW", "LANGLEY"]


def message():
    """97 letters of K2 with K4's clues in place."""
    p = list(kryptos.SOLVED["K2"][1][89:186])
    for c in kryptos.CRIBS:
        p[c.start - 1:c.start - 1 + len(c.word)] = c.word
    return "".join(p)


@pytest.mark.parametrize("key, row, after, beaufort", ((7, 3, False, False), (8, 4, True, True), (10, 9, True, False)))
def test_planted_message_is_found_among_arrangements(key, row, after, beaufort):
    rng, arrangements = np.random.default_rng(key), MX.build_table(WORDS, 97)
    alphabet = L.to_text(rng.permutation(26))
    cipher = SA.encrypt(message(), alphabet, L.to_text(rng.integers(0, 26, key)), arrangements[0][row], after, beaufort)
    counts, f = SA.run_part(cipher, kryptos.CRIBS, f"{key}|0|1", arrangements=arrangements)
    assert sum(a == b for a, b in zip(f.text, message())) >= 85 and f.fit > 0.5
    assert (f.params["row"], f.params["after"], f.params["beaufort"]) == (row, after, beaufort)
    assert counts[0] >= counts[1] >= 1 and counts[2] >= 1 and counts[3] == 0
    # what it reports is a real decryption: the same settings turn its text back into the ciphertext
    assert SA.encrypt(f.text, f.params["alphabet"], f.params["key"], arrangements[0][row], after, beaufort) == cipher


def test_an_alphabet_is_found_exactly_when_one_exists():
    """Against trying every place for each of the clues' letters."""
    rng, places = np.random.default_rng(3), np.array([(0, *p) for p in itertools.permutations(range(1, 26), 3)])  # the first letter at 0
    seen = set()
    for _ in range(60):
        n, m, sign = int(rng.integers(3, 8)), int(rng.integers(1, 4)), int(rng.choice((1, -1)))
        c, p = rng.integers(0, 4, n), rng.integers(0, 4, n)
        letters, slot = np.unique(np.concatenate([c, p])), np.arange(n) % m
        value = (places[:, c] - sign * places[:, p]) % 26
        # sliding every place is free for Vigenere; for Beaufort it only shifts the key, so 0 is no restriction either
        exists = bool(np.all([np.all(value[:, slot == s] == value[:, slot == s][:, :1], axis=1)
                              for s in range(m) if (slot == s).any()], axis=0).any())
        rows = SA._equations(slot, c, np.arange(n), p, m, sign)
        if SA._clash(rows, letters):
            found = 0
        else:
            order, _ = SA._order(rows, letters, 50, 1)
            found = SA._list(c, slot, np.arange(n), p, m, sign, rows, order, 5, 0.0, SA.ONE, SA.PAIR)[0]
        assert (found > 0) == exists
        seen.add(exists)
    assert seen == {True, False}


def test_parts_cover_every_arrangement_once():
    assert len(set(SA.parts(1, 12))) == len(SA.parts(1, 12))
    for m in (3, 10):
        got = [tuple(map(int, p.split("|"))) for p in SA.parts(m, m)]
        assert sorted(i for _, k, of in got for i in range(1000)[k::of]) == list(range(1000))


def test_only_usable_texts_are_taken():
    SA.check(kryptos.K4, kryptos.CRIBS)
    for text, cribs, said in (("A" * 128, "1:AB", "20 to 127"), ("A" * 50, "1:A", "at least 2")):
        with pytest.raises(ValueError, match=said):
            SA.check(text, X.parse(cribs))
