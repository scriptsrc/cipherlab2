"""Each search space must find an answer planted in it, and nothing on real K4."""
import numpy as np
import pytest

from cipherlab import ciphers as C, cribs as X, hunt as H, kernels as K, kryptos as Y, lang as L, samples as S

P = L.to_text(L.letters(S.HOLMES))[:97]
CRIBS = [X.Crib(22, P[21:34]), X.Crib(64, P[63:74])]  # same places as K4's clues
KA = C.keyed_alphabet("KRYPTOS")


def enc(text, key, alpha=KA, fam=0):
    a, k = [alpha.index(ch) for ch in text], [alpha.index(ch) for ch in key]
    return "".join(alpha[(x + k[i % len(k)]) % 26 if fam == 0 else (k[i % len(k)] - x) % 26] for i, x in enumerate(a))


def move(text, src):
    out = np.empty(len(src), np.int64)
    out[src] = L.letters(text)
    return L.to_text(out)


def test_columnar_key_then_move():
    ct = C.columnar(enc(P, "BERLIN"), "ZEBRAS")
    st = H.Setup(ct, CRIBS, "KRYPTOS")
    best, rows = H.columnar_exhaustive(st, 6, C.key_order("ZEBRAS")[0])
    assert best == 24 and any(H.columnar_finding(st, 6, r, 1).text == P for r in rows)


def test_columnar_move_then_key():
    ct = enc(C.columnar(P, "HARPOON"), "CLOCKS", fam=1)
    st = H.Setup(ct, CRIBS, "KRYPTOS")
    best, rows = H.columnar_exhaustive(st, 7, C.key_order("HARPOON")[0])
    assert any(H.columnar_finding(st, 7, r, 1).text == P for r in rows)


def test_inverse_columnar():
    src = H.columnar_src(C.key_order("TOMBS"), 97, inv=True)
    st = H.Setup(enc(move(P, src), "EGYPT"), CRIBS, "KRYPTOS")
    _, rows = H.columnar_exhaustive(st, 5, C.key_order("TOMBS")[0], inv=True)
    assert any(H.columnar_finding(st, 5, r, 1, True).text == P for r in rows)


def test_wide_columnar_search_and_polish():
    w = 18
    src = H.columnar_src(np.random.default_rng(w).permutation(w), 97)
    st = H.Setup(enc(move(P, src), "BCRLINO", L.to_text(np.arange(26))), CRIBS, "")
    K.seed(1)
    order = np.random.default_rng(1).permutation(w).astype(np.int64)
    assert K.anneal_columnar_cribs(w, 97, st.ca, st.cp, st.cv, 1, 0, 7, 300_000, order, False) == 24
    order, _ = H.polish_columnar(st, w, order, 1, 0, 7, False)
    assert H.columnar_finding(st, w, np.array([24, 1, 0, 7, *order]), 1).text == P


def test_turned_grid_then_key():
    st_text = move(enc(P, "PALIMPSEST"), H.turning_src(97, 7, 1, 13, 0))
    assert any(f.text == P for f in H.named_transpositions(st_text, CRIBS) if f.full)


def autokey_encrypt(text, primer, plain_feed):
    out, key = [], [ord(ch) - 65 for ch in primer]
    for i, ch in enumerate(text):
        c = (ord(ch) - 65 + key[i]) % 26
        out.append(chr(c + 65))
        key.append(ord(ch) - 65 if plain_feed else c)
    return "".join(out)


def test_autokey():
    full = [f for f in H.autokey(autokey_encrypt(P, "EGYPT", True), CRIBS) if f.full]
    assert any(f.text == P and f.params["length"] == 5 for f in full)
    full = [f for f in H.autokey(autokey_encrypt(P, "EGYPT", False), CRIBS) if f.full]
    assert any(f.text == "?????" + P[5:] for f in full)  # the primer itself can't be recovered


def test_running_key():
    body = S.MOBY + S.ALICE
    ct = enc(P, L.to_text(L.letters(body))[40:137], L.to_text(np.arange(26)))
    assert [f.params["offset"] for f in H.running_key(ct, CRIBS, {"moby": body}) if f.full and f.text == P] == [40]


def test_berlin_clock():
    v = H._berlin_values()["lamps lit"]
    key = [(v[(36900 + i * 300) % 86400] + 3) % 26 for i in range(97)]
    ct = "".join(chr((ord(ch) - 65 + key[i]) % 26 + 65) for i, ch in enumerate(P))
    assert any(f.text == P for f in H.berlin(ct, CRIBS) if f.full)


def test_berlin_lamps():
    sec, r1, r2, r3, r4 = H.berlin_lamps(17, 46, 2)  # 17:46 is 3x5 + 2 hours, 9x5 + 1 minutes
    assert sec == [1] and sum(r1) == 3 and sum(r2) == 2 and sum(r3) == 9 and sum(r4) == 1


def test_quick_spaces_rule_out_on_k4():
    texts = Y.running_key_texts()
    for f in H.autokey(Y.K4, Y.CRIBS) + H.running_key(Y.K4, Y.CRIBS, texts) + H.berlin(Y.K4, Y.CRIBS) \
            + H.named_transpositions(Y.K4, Y.CRIBS):
        assert not f.full or f.chance > 1


@pytest.mark.slow
def test_exact_models_solver_in_the_app():
    from cipherlab import analysis, solvers
    cribs = " ".join(f"{c.start}:{c.word}" for c in CRIBS)
    ct = move(enc(P, "PALIMPSEST"), H.turning_src(97, 7, 1, 13, 0))
    best = solvers.run(analysis.analyze(ct, None, cribs), [("cribmodels", "en")], {"cribs": cribs})[0]
    assert best.text == P and best.verdict == "Solved"
    k4 = solvers.run(analysis.analyze(Y.K4, None, Y.CRIB_TEXT), [("cribmodels", "en")], {"cribs": Y.CRIB_TEXT})[0]
    assert k4.verdict == "Unlikely" and "Ruled out" in k4.how


def test_hunt_resumes_columnar_parts_from_its_ledger(tmp_path):
    from cipherlab import kryptos

    first = H.Hunt(kryptos.K4, kryptos.CRIBS, tmp_path, workers=2, widest_exhaustive=4, narrowest_exhaustive=4, log=lambda m: None)
    first.exhaustive()
    assert len((tmp_path / "parts-done.txt").read_text().split("\n")) - 1 == 2 * 2 * 4  # 2 alphabets, 2 directions, 4 first columns
    said = []
    again = H.Hunt(kryptos.K4, kryptos.CRIBS, tmp_path, workers=2, widest_exhaustive=5, narrowest_exhaustive=4, log=said.append)
    again.exhaustive()
    assert any("Skipping 16" in m for m in said)
    assert again.progress["columnar 4 (ordinary alphabet)"] == "8/8 parts, finished by an earlier run"  # not rerun
    assert again.progress["columnar 5 (ordinary alphabet)"].startswith("10/10")
