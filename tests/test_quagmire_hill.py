"""The Quagmire and Hill searches must find answers planted with their own models, and nothing in K4."""
import numpy as np

from cipherlab import ciphers as C, hill as Hl, kryptos as Y, quagmire as Q
from tests.test_hunt import CRIBS, P

WORDS = ["CLOCK", "ANALEMMA", "SHADOW", "LUCID"]  # a short list keeps the tests quick


def quag(plain_word, cipher_word, key, beaufort=False):
    pa, ca = C.keyed_alphabet(plain_word), C.keyed_alphabet(cipher_word)
    m = len(key)
    if beaufort:
        return "".join(ca[(key[i % m] - pa.index(ch)) % 26] for i, ch in enumerate(P))
    return "".join(ca[(pa.index(ch) + key[i % m]) % 26] for i, ch in enumerate(P))


def strong(found):
    return [f for f in found if f.full and f.chance < 1 and f.text == P]


def test_quagmire_iv_with_kryptos_plain_side():
    hits = strong(Q.search(quag("KRYPTOS", "ANALEMMA", [3, 17, 5, 22, 9, 0, 14]), CRIBS, WORDS))
    assert any(f.params["plain"] == "KRYPTOS" and f.params["cipher"] == "ANALEMMA" and f.params["period"] == 7 for f in hits)


def test_quagmire_i_and_beaufort():
    hits = strong(Q.search(quag("SHADOW", "", [4, 11, 19, 2, 8], beaufort=True), CRIBS, WORDS))
    assert any(f.model.startswith("Quagmire I ") and f.params["fam"] == 1 for f in hits)


def test_inverse_mod_26():
    k = np.array([[6, 24, 1], [13, 16, 10], [20, 17, 15]])  # no column has a unit pivot
    assert ((k @ Hl.inverse(k)) % 26 == np.eye(3)).all()
    assert Hl.inverse(np.array([[2, 4], [6, 8]])) is None


def test_hill_3x3_kryptos_alphabet():
    s = C.keyed_alphabet("KRYPTOS")
    k = np.array([[6, 24, 1], [13, 16, 10], [20, 17, 15]])
    a = np.array([s.index(ch) for ch in P])
    for i in range(0, 96, 3):
        a[i:i + 3] = (k @ a[i:i + 3]) % 26
    hits = strong(Hl.search("".join(s[x] for x in a), CRIBS))
    assert any(f.params["size"] == 3 and f.params["alphabet"] == "KRYPTOS" and f.params["way"] == 0 for f in hits)


def test_k4_is_no_hill_cipher():
    assert not [f for f in Hl.search(Y.K4, Y.CRIBS) if f.full]
