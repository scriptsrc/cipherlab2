"""Text as the key: planted phrases must be found, and real key text must read as text."""
import pytest

from cipherlab import ciphers as C, cribs as X, kryptos as Y, textkey as TK
from tests.test_hunt import CRIBS, KA, P

BOOK = "ITWASADARKANDSTORMYNIGHTANDTHERAINFELLINTORRENTSEXCEPTATOCCASIONALINTERVALSWHENITWASCHECKEDBYAVIOLENTGUST"


@pytest.mark.parametrize("m,start,back,alphabet,beaufort", [(27, 11, False, None, False), (28, 30, True, KA, False), (29, 5, False, KA, True)])
def test_a_planted_phrase_is_found(m, start, back, alphabet, beaufort):
    key = (BOOK[::-1] if back else BOOK)[start : start + m]
    ct = C.vigenere(P, key, *([alphabet] if alphabet else []), beaufort=beaufort)
    tried, best = TK.stretches(ct, CRIBS, {"book": BOOK})
    assert best[0][0] == best[0][1] and best[0][3] == key and tried > 1000
    assert "[FULL MATCH]" in TK.report(ct, CRIBS, {"book": BOOK})


def test_a_running_key_reads_as_text_without_knowing_the_book():
    ct = C.vigenere(P, BOOK[: len(P)])
    rows, real, noise = TK.key_reading(ct, CRIBS)
    assert rows[0][1] == "Vigenère" and rows[0][3].split()[0] == BOOK[21:34]
    assert rows[0][0] > real.min() > noise.max()
    assert "isn't ruled out" in TK.report(ct, CRIBS, {})


def test_k4_has_no_text_key():
    rows, real, noise = TK.key_reading(Y.K4, Y.CRIBS)
    assert len(rows) == 6 and rows[0][0] < noise.max() < real.min()
    text = TK.report(Y.K4, Y.CRIBS)
    assert "Full matches: 0" in text and "None does" in text


def test_short_clues_are_not_judged():
    assert TK.key_reading(Y.K4, (X.Crib(64, "BERLIN"),)) is None
