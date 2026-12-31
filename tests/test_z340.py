import pytest

from cipherlab import analysis as A, ciphers as C, lang as L, samples as S, solvers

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
    assert s.answer == "TOSHERLOCKHOLMES"
    plain = C.unz340(s.text, C.zodiac_table(L.UNI["en"]), 12)
    assert plain.startswith(s.answer)


def test_the_shape_is_recognised():
    r = A.analyze(S.BY_ID["z340"].text)
    assert r.tokens is not None and len(r.tokens) == 269
    assert r.suggestions[0].solver == "z340"
    # Two-digit numbers (the practice homophonic sample) are not pairs of Zodiac symbols.
    assert not C.z340_shape(S.BY_ID["homophonic"].text.replace(" ", ""))
    assert not C.z340_shape(S.GOLD_BUG)


@pytest.mark.slow
def test_the_solver_cracks_a_fresh_grid():
    text = C.z340(FULL[:320], C.zodiac_table(L.UNI["en"], seed=5), 12, seed=7)
    r = A.analyze(text)
    assert r.suggestions[0].solver == "z340"
    res = solvers.run(r, [("z340", "en")])
    assert res and res[0].verdict == "Solved"
    assert res[0].text.startswith("TOSHERLOCKHOLMES")


def test_times_dates_and_percentages_are_refused():
    # They are written with the 24 symbols' digits and a few of its marks, so they
    # reach the character set and the length gate, but a table of them uses far
    # fewer symbols than a real 340, which at this length uses nearly all 24.
    for text in (
        "12:30 1/2/2020 30% 5:45 7/8/2021 45% 9:15 10/11/2022 60% 11:30 12/13/2023 75% " * 3,
        "12:30 13:45 14:00 15:15 16:30 17:45 18:00 19:15 20:30 21:45 " * 5,
        "1/2/2020 3/4/2021 5/6/2022 7/8/2023 9/10/2024 " * 6,
        "30% 45% 60% 75% 80% 25% 10% 90% 55% 15% 35% 40% 50% 20% 65% 70% 85% 95% " * 4,
    ):
        items = [c for c in text if not c.isspace()]
        assert len(items) >= 120 and len(items) % 2 == 0 and set(items) <= set(C.ZODIAC24)
        assert not C.z340_shape(text)


def test_the_width_search_runs_once_when_languages_start_together(monkeypatch):
    import time

    # An earlier test may have cached this text's width; start from an empty cache.
    monkeypatch.setattr(solvers, "_Z340_WIDTHS", {})
    monkeypatch.setattr(solvers, "_Z340_SEARCHES", {})

    calls = []
    first = [True]

    def fake_attack(p, m, q, steps, seed):
        calls.append(seed)
        if first[0]:  # hold the search while the second language job arrives
            first[0] = False
            time.sleep(0.2)
        return 0.5  # a fake that no width can win with, so only the sweep runs

    monkeypatch.setattr(solvers, "_z340_attack", fake_attack)
    r = A.analyze(S.BY_ID["z340"].text)
    n = len(r.tokens)
    solvers.run(r, [("z340", "en"), ("z340", "fr")])
    assert len(calls) == 8 * (n - 1) + 12  # one sweep, not one per language


def test_unknown_symbols_are_refused():
    with pytest.raises(KeyError):
        C.unz340(S.Z408.replace("\n", ""), C.zodiac_table(L.UNI["en"]), 12)