"""The statistics screen must point at planted layers, and judge luck by random reorderings."""
from cipherlab import ciphers as C, hunt as H, kwcolumnar as KC, screen as SC
from tests.test_hunt import CRIBS, P, enc, move
from tests.test_mixed import WORDS

AB = C.keyed_alphabet("")


def top_rows(sc, section):
    i = next(k for k, line in enumerate(sc.lines) if line.startswith(section))
    return [line for line in sc.lines[i + 1:i + 1 + 3 * SC.TOP] if line.startswith("  z")]


def test_pair_signal_finds_a_simple_substitution_under_a_transposition():
    sub = C.keyed_alphabet("ZEBRA")
    ct = move("".join(sub[ord(ch) - 65] for ch in P), H.columnar_src(KC.keyword_order("PALIMPSEST"), 97, inv=True))
    sc = SC.screen(ct, CRIBS, WORDS)
    first = top_rows(sc, "Pair signal")[0]
    assert "standard columnar keyed by PALIMPSEST" in first and "written in columns" in first
    assert sc.best["pair"][1] < 1  # expected by luck


def test_period_signal_ranks_a_repeating_key_under_a_transposition_near_the_top():
    ct = move(enc(P, "LANGLEY", AB), H.columnar_src(KC.keyword_order("SHADOWFORCES"), 97))
    rows = top_rows(SC.screen(ct, CRIBS, WORDS), "Period signal")[:3]
    assert any("SHADOWFORCES (12 columns, written in rows" in r and "period 7" in r for r in rows)


def test_random_text_shows_nothing_unlikely():
    import random

    random.seed(7)
    ct = "".join(random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(97))
    sc = SC.screen(ct, CRIBS, WORDS)
    assert all(luck > 0.01 for _, luck, _ in sc.best.values())
