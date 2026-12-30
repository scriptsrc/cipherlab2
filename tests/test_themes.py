"""The Berlin Wall and Moscow keyword search must find answers planted with its own keywords."""
import numpy as np

from cipherlab import hunt as H, kryptos as Y, themes as T
from tests.test_hunt import CRIBS, KA, P, enc, move


def found(ct, model):
    return [f for f in T.search(ct, CRIBS) if f.full and f.params.get("model") == model and f.text == P]


def test_keyword_order_reads_columns_alphabetically():
    assert T.keyword_order("MAUER").tolist() == [1, 3, 0, 4, 2]  # A E M R U
    assert T.keyword_order("BERLIN").tolist() == [0, 1, 4, 3, 5, 2]  # B E I L N R


def test_the_list_has_phrases_and_both_themes():
    ws = T.words()
    assert {"CHECKPOINTCHARLIE", "MOSCOWRULES", "GLASNOST", "WELTZEITUHR"} <= set(ws)
    assert all(w.isalpha() and w.isupper() for w in ws)


def test_long_keyword_as_columns_then_repeating_key():
    src = H.columnar_src(T.keyword_order("CHECKPOINTCHARLIE"), 97)
    hits = found(enc(move(P, src), "WALL", KA), "columns")
    assert any(f.params["key"] == "CHECKPOINTCHARLIE" and f.chance < 1 for f in hits)


def test_phrase_as_repeating_key():
    hits = found(enc(P, "MOSCOWRULES", KA), "keyword")
    assert any(f.params["key"] == "MOSCOWRULES" and f.chance < 1 for f in hits)


def test_k4_has_no_theme_match_beyond_luck():
    assert not [f for f in T.search(Y.K4, Y.CRIBS) if f.full and f.chance < 1]
