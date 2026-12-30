"""Félix Delastelle's ciphers (1890s-1900s): Bifid, Trifid, Four-square and Two-square.

Each key is one or two 5x5 squares (Trifid: a 3x3x3 cube), found by simulated annealing:
start from a random square, swap cells, and keep changes that make the text read more
like the language. Bifid and Trifid also have a period, found by a short attack on each.
"""
import math, zlib

import numpy as np

from . import kernels as K, lang as L
from .ciphers import playfair_square, trifid_cube

PERIODS = list(range(2, 21))
SQUARE_BITS = math.log2(math.factorial(25))
CUBE_BITS = math.log2(math.factorial(27))
TRIFID_SYMBOLS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ+"


def _ids(s):
    return np.array([ord(c) - 65 for c in s], np.int64)


def _letters(r):
    """The ciphertext as the squares see it: J shares I's cell."""
    return np.where(r.arr == 9, 8, r.arr).astype(np.int64)


def trifid_symbols(raw):
    """Trifid's ciphertext keeps its 27th symbol, +, which the letter solvers drop."""
    return np.array([TRIFID_SYMBOLS.index(c) for c in L.fold(raw) if c in TRIFID_SYMBOLS], np.int64)


def _decrypt(c, key, kind, period):
    p = np.empty(len(c), np.int64)
    K.undelastelle(c, key, kind, period, np.zeros(52, np.int64), p)
    return p


def _rows(key, size=5):
    s = "".join(TRIFID_SYMBOLS[k] for k in key)
    return [" ".join(s[i : i + size]) for i in range(0, len(s), size)]


def _show(key, kind):
    if kind == K.TRIFID:
        layers = [_rows(key[i : i + 9], 3) for i in (0, 9, 18)]
        return "\n" + "\n".join("     " + "   ".join(layer[j] for layer in layers) for j in range(3))
    if kind == K.BIFID:
        return "\n" + "\n".join("     " + row for row in _rows(key))
    a, b = _rows(key[:25]), _rows(key[25:])
    if kind == K.TWO_UP:
        return "\n" + "\n".join("     " + row for row in a + [""] + b)
    left, right = (b, a) if kind == K.TWO_SIDE else (a, b)  # side by side: the first cipher letter's square is on the right
    return "\n" + "\n".join(f"     {x}    {y}" for x, y in zip(left, right))


def _judge(r, solver, cipher, key_text, lang, arr, keybits, how, n):
    from .solvers import _cand

    found = _cand(r, solver, cipher, key_text, lang, arr, keybits, how, keep_layout=False)
    # As with Playfair, whole words separate real answers from bent noise; letter
    # statistics alone can be fooled by this many keys.
    if n >= 90:
        found.confidence = min(found.confidence, max(0, min(1, (L.word_score(arr, lang)[0] + 1.4) / 0.3)))
    else:
        found.confidence = min(found.confidence, 0.45)
        found.caution = found.caution or "Under about 90 letters, this attack can turn even nonsense into something wordlike."
    return found


def _restarts(c, kind, period, q, tries, steps, rng, stop):
    """Anneal from random keys. Yields (score, key) each time the best improves."""
    best = -math.inf
    for _ in range(tries):
        if stop.is_set():
            return
        if kind == K.TRIFID:
            key = rng.permutation(27).astype(np.int64)
        elif kind == K.BIFID:
            key = rng.permutation(K.PLAIN25).astype(np.int64)
        else:
            key = np.concatenate([rng.permutation(K.PLAIN25), rng.permutation(K.PLAIN25)]).astype(np.int64)
        s = K.anneal_delastelle(c, key, kind, period, q, steps, 0.05)
        if s > best + 1e-6:
            best = s
            yield s, key


def _find_periods(c, kind, q, rng, stop, light=False):
    """A short attack at every period, best first. For Bifid the right period stands out at
    once; for Trifid it is usually near the top, but not always first."""
    steps, tries = (30_000, 2) if kind == K.BIFID or light else (100_000, 3)
    found = []
    for p in PERIODS:
        if p >= len(c) or stop.is_set():
            break
        found.append((max((s for s, _ in _restarts(c, kind, p, q, tries, steps, rng, stop)), default=-99), p))
    return [p for _, p in sorted(found, reverse=True)]


def _fractionating(r, lang, hints, stop, kind):
    name, solver = ("Trifid", "trifid") if kind == K.TRIFID else ("Bifid", "bifid")
    c = trifid_symbols(r.raw) if kind == K.TRIFID else _letters(r)
    n = len(c)
    if n < 40 or (r.tokens is not None) or r.layers:
        return
    q, rng = L.QUAD[lang], np.random.default_rng(zlib.crc32((solver + lang).encode()))
    keybits = (CUBE_BITS if kind == K.TRIFID else SQUARE_BITS) + math.log2(len(PERIODS))
    cells = "cube" if kind == K.TRIFID else "square"

    word = (hints or {}).get("alphabet", "").strip()
    if word:
        key = _ids(trifid_cube(word).replace("+", "[") if kind == K.TRIFID else playfair_square(word))
        s, p = max((K.score(_decrypt(c, key, kind, p), q), p) for p in PERIODS + [0])
        yield _judge(r, solver, name, f"period {p or 'none'}" + _show(key, kind), lang, _decrypt(c, key, kind, p),
                     math.log2(len(PERIODS) + 1), f"Used your keyword, {word.upper()}, to fill the {cells}, and tried every period.", n)

    # Trifid ciphertext of any length almost always shows the 27th symbol. Without it,
    # Trifid is a long shot, so it gets a lighter attack.
    light = kind == K.TRIFID and (c == 26).sum() == 0
    periods = _find_periods(c, kind, q, rng, stop, light)
    if kind == K.BIFID:
        shortlist, rounds, steps = periods[:3], [8, 3, 3], 200_000
    else:  # take turns between the likeliest periods
        shortlist, steps = periods[: 3 if light else 6], 2_000_000 if n < 260 else 800_000
        rounds = [2 if light else 4] * len(shortlist)
    best = -math.inf
    for turn in range(max(rounds, default=0)):
        for period, tries in zip(shortlist, rounds):
            if turn >= tries:
                continue
            for s, key in _restarts(c, kind, period, q, 1, steps, rng, stop):
                if s <= best + 1e-6:
                    continue
                best = s
                found = _judge(r, solver, name, f"period {period}" + _show(key, kind), lang, _decrypt(c, key, kind, period),
                               keybits, f"Tried periods 2 to {PERIODS[-1]} with a short attack each, then the likeliest "
                               f"in turn: started from random {cells}s and swapped cells, {steps:,} times per attempt, "
                               f"keeping changes that made the text more like {L.NAMES[lang]}. Period {period} read best.", n)
                yield found
                if found.confidence >= 0.95:
                    return


def bifid(r, lang, hints, stop):
    yield from _fractionating(r, lang, hints, stop, K.BIFID)


def trifid(r, lang, hints, stop):
    yield from _fractionating(r, lang, hints, stop, K.TRIFID)


def _two_keys(hints):
    """'FIRST, SECOND' as the keywords of the two squares; one word fills both."""
    words = [w.strip() for w in (hints or {}).get("alphabet", "").split(",") if w.strip()]
    return (words * 2)[:2] if words else None


def _digraphic(r, lang, hints, stop, kinds, solver, name):
    c = _letters(r)[: len(r.arr) // 2 * 2]
    n = len(c)
    if n < 120 or r.tokens is not None or r.layers:  # shorter, the key can't be told from luck
        return
    q, rng = L.QUAD[lang], np.random.default_rng(zlib.crc32((solver + lang).encode()))
    labels = {K.FOUR: name, K.TWO_UP: name + ", squares one above the other", K.TWO_SIDE: name + ", squares side by side"}
    words = _two_keys(hints)
    if words:
        for kind in kinds:
            key = np.concatenate([_ids(playfair_square(w)) for w in words])
            if kind == K.TWO_SIDE:
                key = np.concatenate([key[25:], key[:25]])
            yield _judge(r, solver, labels[kind], _show(key, kind), lang, _decrypt(c, key, kind, 0), 1,
                         f"Used your keywords, {' and '.join(w.upper() for w in words)}, to fill the squares.", n)

    sample = c[:400]
    steps = 600_000 if n < 200 else 400_000
    tries = 12 if n < 300 else 8
    for kind in kinds:
        for s, key in _restarts(sample, kind, 0, q, tries, steps, rng, stop):
            found = _judge(r, solver, labels[kind], _show(key, kind), lang, _decrypt(c, key, kind, 0), 2 * SQUARE_BITS,
                           f"Started from two random squares and swapped cells, {steps:,} times per attempt, keeping changes "
                           f"that made the text more like {L.NAMES[lang]}. No keyword was needed.", n)
            yield found
            if found.confidence >= 0.95:
                return


def four_square(r, lang, hints, stop):
    yield from _digraphic(r, lang, hints, stop, (K.FOUR,), "foursquare", "Four-square")


def two_square(r, lang, hints, stop):
    yield from _digraphic(r, lang, hints, stop, (K.TWO_UP, K.TWO_SIDE), "twosquare", "Two-square")


SOLVERS = {"bifid": bifid, "trifid": trifid, "foursquare": four_square, "twosquare": two_square}
TITLES = {"bifid": "Bifid", "trifid": "Trifid", "foursquare": "Four-square", "twosquare": "Two-square"}
