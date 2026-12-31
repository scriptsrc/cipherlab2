import numpy as np
import pytest

from cipherlab import analysis, ciphers as C, delastelle, encodings, lang as L, samples as S, solvers

# Delastelle's attacks take seconds per language even on noise; test_delastelle.py checks them on noise.
QUICK = [s for s in solvers.SOLVERS if s not in delastelle.SOLVERS]


def crack(text, only=None, lang=None, **hints):
    r = analysis.analyze(text, lang)
    return r, solvers.run(r, solvers.jobs_for(only or [s.solver for s in r.suggestions], lang), hints)


def plain(c):
    return L.to_text(L.letters(c.text))


# Samples whose attack takes 5 seconds or more run only with --slow
SLOW_SAMPLES = {"mono", "homophonic", "bifid", "foursquare", "pt109", "z408"}


@pytest.mark.parametrize("s", [pytest.param(s, id=s.id, marks=[pytest.mark.slow] if s.id in SLOW_SAMPLES else [])
                               for s in S.SAMPLES if s.answer])
def test_sample_solved_end_to_end(s):
    _, res = crack(s.text, alphabet=s.alphabet)
    assert plain(res[0]).startswith(s.answer)
    assert res[0].verdict == "Solved"


def test_gold_bug_full_text():
    _, res = crack(S.GOLD_BUG, ["mono"], "en")
    assert plain(res[0]).endswith("THROUGHTHESHOTFIFTYFEETOUT")


def test_caesar_preferred_over_general_substitution():
    _, res = crack(S.BY_ID["caesar"].text)
    assert res[0].cipher == "Caesar shift" and res[0].key == "shift 7"


def test_k4_is_not_claimed_solved():
    _, res = crack(S.K4, alphabet="KRYPTOS")
    assert all(c.verdict != "Solved" for c in res)


@pytest.mark.parametrize("n", [20, 40, 80, pytest.param(160, marks=pytest.mark.slow), pytest.param(320, marks=pytest.mark.slow)])
def test_random_letters_never_solved(n):
    for seed in range(3):
        t = L.to_text(np.random.default_rng(seed * 100 + n).integers(0, 26, n))
        _, res = crack(t, QUICK)
        bad = [(c.cipher, c.lang, c.confidence, c.pretty) for c in res if c.verdict == "Solved"]
        assert not bad


@pytest.mark.parametrize("n", [30, 80, pytest.param(200, marks=pytest.mark.slow)])
def test_scrambled_english_never_solved(n):
    # Real letter counts in a random order: the hardest noise to reject.
    for seed in range(3):
        a = np.random.default_rng(seed).permutation(L.letters(S.HOLMES + S.MOBY))[:n]
        _, res = crack(L.to_text(a), QUICK)
        bad = [(c.cipher, c.lang, c.confidence, c.pretty) for c in res if c.verdict == "Solved"]
        assert not bad


@pytest.mark.parametrize("make,solver", [
    (lambda t: C.affine(t, 5, 8), "caesar"), (lambda t: C.affine(t, 25, 25), "caesar"),
    (lambda t: C.vigenere(t, "CRYPTOGRAM"), "vigenere"), (lambda t: C.vigenere(t, "FORTRESS", beaufort=True), "vigenere"),
    (lambda t: C.vigenere(t, "ABSCISSA", C.keyed_alphabet("KRYPTOS")), "dictionary"),
    (lambda t: C.columnar(t, "WATERMELONS"), "columnar"), (lambda t: C.rail_fence(t, 9, 4), "rail"),
])
def test_top_answer(make, solver):
    _, res = crack(make(S.HOLMES))
    assert plain(res[0]) == L.to_text(L.letters(S.HOLMES)), res[0]
    family = {"vigenere", "dictionary"}
    assert res[0].solver == solver or {res[0].solver, solver} <= family


def test_first_suggestion_is_right():
    want = {"mono": "mono", "french": "mono", "vigenere": "vigenere", "columnar": "columnar", "layers": "encodings",
            "xor": "xor", "goldbug": "mono", "k1": "vigenere"}
    assert {i: analysis.analyze(S.BY_ID[i].text).suggestions[0].solver for i in want} == want


def test_layers_then_caesar():
    r, res = crack(S.BY_ID["layers"].text)
    assert [n for n, _ in r.layers] == ["Base64", "hexadecimal", "Base64"]
    _, res = crack(res[0].text)
    assert plain(res[0]).startswith("CALLMEISHMAEL") and res[0].verdict == "Solved"


@pytest.mark.parametrize("text,want", [
    ("8-5-12-12-15 23-15-18-12-4", b"HELLO WORLD"), (".... . .-.. .-.. --- / .-- --- .-. .-.. -..", b"HELLO WORLD"),
    ("48656c6c6f20776f726c64", b"Hello world"), ("SGVsbG8gd29ybGQh", b"Hello world!"),
    ("01001000 01101001 00100001", b"Hi!"), ("72 101 108 108 111", b"Hello"),
])
def test_encodings(text, want):
    assert encodings.peel(text)[0][1] == want


@pytest.mark.parametrize("text", ["", " ", "A", "?!", "HELLO", "1", "😀😀😀", "aaaaaaaaaaaaaaaaaaaaaaaa", "ñandú", "....", "== ==",
                                  "0" * 40, "日本語のテキスト", "A" * 5 + "\n" * 5])
def test_odd_input_does_not_crash(text):
    crack(text)
    crack(text, list(solvers.SOLVERS))


def test_plaintext_recognised():
    r, res = crack(S.HOLMES)
    assert r.suggestions[0].solver == "plain" and res[0].solver == "plain"


def test_stop_is_prompt():
    import threading, time
    stop = threading.Event(); stop.set()
    t = time.perf_counter()
    solvers.run(analysis.analyze(S.HOLMES * 5), solvers.jobs_for(["mono", "vigenere", "columnar"]), stop=stop)
    assert time.perf_counter() - t < 1
