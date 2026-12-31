"""Progressive, number and seed-grown keys: each finds a planted answer under K4's cribs."""
import pytest

from cipherlab import ciphers as C, cribs as X, keystreams as KS, kryptos as Y

A = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def plain():
    p = list(("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGANDKEEPSONRUNNINGEASTNORTHEASTUNTILITREACHESTHEBERLINCLOCK"
              "ATNOON")[:97])
    for pos, v in X.letters_at(Y.CRIBS).items():
        p[pos] = chr(65 + v)
    return "".join(p)


def enc(p, key, pa=A, ca=A):
    return "".join(ca[(pa.index(ch) + k) % 26] for ch, k in zip(p, key))


def test_progressive_key_found():
    p = plain()
    base, m, step, o = [ord(c) - 65 for c in "SHADOWS"], 7, 3, 2
    key = [(base[(i + o) % m] + step * ((i + o) // m)) % 26 for i in range(97)]
    found = [f for f in KS.progressive(enc(p, key), Y.CRIBS) if f.full]
    assert any(f.text == p and f.chance < 1e-6 for f in found)


def test_gromark_found_with_a_keyword_alphabet():
    p = plain()
    d = KS._grow(31415, 5, 4, 5, 10, 97)
    found = KS.number_keys(enc(p, d, A, C.keyed_alphabet("ANALEMMA")), Y.CRIBS,
                           words=["ANALEMMA", "GNOMON", "SHADOW", "LUCID"], workers=2)
    assert any(f.full and f.text == p and f.params.get("taps") == (4, 5) for f in found)


def test_gromark_alphabet():
    # keyword alphabet in rows under DOG, columns read in the order D, G, O
    rows = "DOGABCEFHIJKLMNPQRSTUVWXYZ"
    assert KS.gromark_alphabet("DOG") == rows[0::3] + rows[2::3] + rows[1::3]


@pytest.mark.slow
def test_seed_grown_key_found():
    p = plain()
    k = C.keyed_alphabet("KRYPTOS")
    g = KS._grow(4321, 4, 2, 4, 26, 97)
    found = [f for f in KS.seed_grown(enc(p, g, k, k), Y.CRIBS, workers=2) if f.full]
    assert any(f.text == p and f.params["taps"] == (2, 4) for f in found)
