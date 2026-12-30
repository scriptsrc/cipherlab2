import pytest

from cipherlab import ciphers as C, lang as L, samples as S

FULL = L.to_text(L.letters(S.HOLMES + S.ALICE + S.MOBY))


def test_diagonal_is_a_permutation():
    for n, width in [(1, 1), (10, 4), (37, 6), (340, 12), (63, 63), (100, 1)]:
        order = C.diagonal_indices(n, width)
        assert sorted(order.tolist()) == list(range(n))


def test_diagonal_reads_the_first_row_first():
    assert C.diagonal_indices(10, 4).tolist() == [0, 1, 4, 2, 5, 8, 3, 6, 9, 7]


def test_table_covers_every_letter_once():
    table = C.zodiac_table(L.UNI["en"])
    syms = [sym for syms in table.values() for sym in syms]
    assert len(table) == 26 and len(syms) == len(set(syms)) == 52


def test_round_trip():
    table = C.zodiac_table(L.UNI["en"], seed=1)
    for n, width in [(100, 7), (340, 12), (63, 4), (37, 37), (8, 8), (1, 3)]:
        assert C.unz340(C.z340(FULL[:n], table, width, seed=n), table, width) == FULL[:n]


def test_symbols_come_from_the_zodiac():
    table = C.zodiac_table(L.UNI["en"], seed=2)
    s = C.z340(FULL[:200], table, 9, seed=2)
    assert len(s) == 400  # one pair of symbols per letter, nothing added or lost
    assert set(s[j : j + 2] for j in range(0, len(s), 2)) <= {a + b for a in C.ZODIAC24 for b in C.ZODIAC24}


def test_the_practice_sample_decrypts():
    s = S.BY_ID["z340"]
    assert s.answer is None  # two layers at once: the engine's attacks give up
    plain = C.unz340(s.text, C.zodiac_table(L.UNI["en"]), 12)
    assert plain.startswith(L.to_text(L.letters(S.HOLMES)))


def test_unknown_symbols_are_refused():
    with pytest.raises(KeyError):
        C.unz340(S.Z408.replace("\n", ""), C.zodiac_table(L.UNI["en"]), 12)