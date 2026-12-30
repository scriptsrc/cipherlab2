"""A keyword transposition with autokey or a Quagmire must find answers planted in it."""
import numpy as np

from cipherlab import ciphers as C, hunt as H, kwcolumnar as KC, mixed as MX
from tests.test_hunt import CRIBS, KA, P, move

AB = C.keyed_alphabet("")
WORDS = ["CLOCK", "SHADOWFORCES", "PALIMPSEST", "UNDERGROUNDLOCATION", "KNIGHTSHOSPITALLERS"]


def autokey_enc(text, primer, feed_plain, fam=0, alpha=AB):
    """Reference autokey: Vigenère c = p + k, Beaufort c = k - p, variant Beaufort c = p - k."""
    key = [alpha.index(ch) for ch in primer]
    out = []
    for i, ch in enumerate(text):
        p = alpha.index(ch)
        k = key[i]
        c = (p + k) % 26 if fam == 0 else (k - p) % 26 if fam == 1 else (p - k) % 26
        out.append(alpha[c])
        key.append(p if feed_plain else c)
    return "".join(out)


def quagmire_enc(text, plain_word, cipher_word, key):
    pa, ca = C.keyed_alphabet(plain_word), C.keyed_alphabet(cipher_word)
    return "".join(ca[(pa.index(ch) + key[i % len(key)]) % 26] for i, ch in enumerate(text))


def fits(text):
    return len(text) == len(P) and all(a in ("?", b) for a, b in zip(text, P)) and text.count("?") < 30


def found(ct, alphabet_words=()):
    mx = MX.Mixed(ct, CRIBS, workers=2, log=lambda m: None, words=WORDS, alphabet_words=list(alphabet_words))
    mx.run()
    return [f for f in mx.found if f.full and f.chance < 1 and fits(f.text)]


def src_of(word, inv=False):
    src = H.columnar_src(KC.keyword_order(word), 97, inv=inv)
    return src


def test_move_then_plaintext_autokey():
    ct = autokey_enc(move(P, src_of("SHADOWFORCES")), "LUCID", True)
    assert any(f.params["feed"] == 1 and f.params["order"] == 1 for f in found(ct))


def test_move_then_ciphertext_autokey_beaufort():
    ct = autokey_enc(move(P, src_of("PALIMPSEST", inv=True)), "EGYPT", False, fam=1)
    assert any(f.params["feed"] == 0 and f.params["order"] == 1 and f.params["fam"] == 1 for f in found(ct))


def test_plaintext_autokey_then_move_kryptos_alphabet():
    ct = move(autokey_enc(P, "SHADOW", True, alpha=KA), src_of("UNDERGROUNDLOCATION"))
    assert any(f.params["feed"] == 1 and f.params["order"] == 0 and f.params["alphabet"] == "KRYPTOS"
               for f in found(ct))


def test_ciphertext_autokey_then_move_myszkowski():
    ct = move(autokey_enc(P, "BERLIN", False, fam=2), KC.myszkowski_src("KNIGHTSHOSPITALLERS", 97))
    assert any(f.params["feed"] == 0 and f.params["order"] == 0 for f in found(ct))


def test_move_then_quagmire_one():
    key = [3, 14, 1, 21, 7]
    ct = quagmire_enc(move(P, src_of("CLOCK")), "ANALEMMA", "", key)
    assert any(f.params["plain"] == "ANALEMMA" and f.params["cipher"] == "" for f in found(ct, ["ANALEMMA"]))


def test_quagmire_four_then_move():
    key = [5, 0, 19, 2, 11, 8, 23]
    ct = move(quagmire_enc(P, "GNOMON", "KRYPTOS", key), src_of("SHADOWFORCES", inv=True))
    assert any(f.params["plain"] == "GNOMON" and f.params["cipher"] == "KRYPTOS" for f in found(ct, ["GNOMON"]))


def test_pairs_leave_out_what_plain_searches_cover():
    labels = [(p, c) for p, c, _ in MX.quagmire_pairs("KRYPTOS")]
    assert ("KRYPTOS", "KRYPTOS") not in labels and ("", "KRYPTOS") in labels


def test_resume_skips_finished_work(tmp_path):
    ct = autokey_enc(move(P, src_of("CLOCK")), "LUCID", True)
    done = tmp_path / "mixed-done.txt"
    MX.Mixed(ct, CRIBS, workers=2, log=lambda m: None, done_file=done, words=WORDS, alphabet_words=["GNOMON"]).run()
    again = MX.Mixed(ct, CRIBS, workers=2, log=lambda m: None, done_file=done, words=WORDS, alphabet_words=["GNOMON"])
    again.run()
    assert not again.found and again.tried() > 0
    assert np.isfinite(again.tried())


# ---- K3's turned grids and rail fences in place of keyword columns ----

def grid_found(ct, alphabet_words=()):
    found = MX.grid_search(ct, CRIBS, alphabet_words=list(alphabet_words), workers=2)
    return [f for f in found if f.full and f.chance < 1 and fits(f.text) and f.space == MX.GRID_SPACE]


def test_grid_table_holds_every_named_transposition_both_ways():
    rows, names, describe = MX.grid_table(97)
    assert len(rows) == 2 * len(names) == 2 * len(H.transpositions(97))
    assert all(sorted(r.tolist()) == list(range(97)) for r in rows[::997])
    assert describe(names[5], True).endswith("undone the other way")


def test_double_turned_grid_then_plaintext_autokey():
    ct = autokey_enc(move(P, H.turning_src(97, 14, 1, 8, 0)), "KRYPTOS", True)
    hits = grid_found(ct)
    assert any(f.params["feed"] == 1 and "rows of 14 clockwise, then rows of 8" in f.model for f in hits)


def test_quagmire_three_then_rail_fence():
    key = [9, 4, 17, 0, 22, 13]
    ct = move(quagmire_enc(P, "ABSCISSA", "ABSCISSA", key), H.rail_src(97, 5, 3))
    hits = grid_found(ct, ["ABSCISSA"])
    assert any(f.params["plain"] == f.params["cipher"] == "ABSCISSA" and "rail fence, 5 rails, offset 3" in f.model
               for f in hits)


def test_grids_on_random_text_find_nothing_unlikely():
    rng = np.random.default_rng(7)
    ct = "".join(chr(65 + x) for x in rng.integers(0, 26, 97))
    assert not grid_found(ct, ["ABSCISSA", "GNOMON"])
