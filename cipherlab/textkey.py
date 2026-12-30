"""Could K4's key be a piece of text? Two tests, both for a single layer (no letters moved).

A key of 27 to 29 letters is the one repeating length up to 48 that K4's clues can't test: every
known letter then has a key slot to itself. But a key that is a piece of text can be tested:

  * Exactly: every stretch of 27, 28 or 29 letters in a set of texts, as the repeating key.
  * By reading it: the clues give the key letters beside them, 13 in a row and 11 in a row. If the
    key is text, of any length and from any book, those runs must read as language.

The second test needs no list of texts, and covers running keys as well as repeating phrases.
"""
from pathlib import Path

import numpy as np

from . import cribs as X, lang as L, samples as S

LENGTHS = (27, 28, 29)
CLOCKS = ("world-clock-cities.txt", "world-clock-cities-1990.txt")


def _needed(text, cribs):
    """(family, alphabet, {position: key letter 0-25}) for each way of reading the clues."""
    c = L.letters(text)
    for alphabet in ("", "KRYPTOS"):
        for fam, (name, _) in X.FAMILIES.items():
            key = X.implied_key(c, cribs, fam, alphabet)
            yield name, alphabet, dict(zip(key, L.letters(X.key_text(key, alphabet)).tolist()))


def stretches(text, cribs, texts, lengths=LENGTHS):
    """Every stretch of each text, forwards and backwards, as a repeating key from letter 1.
    Returns (keys tried, best first [(letters right, known, description, key)])."""
    tried, best = 0, []
    needs = list(_needed(text, cribs))
    for name, body in texts.items():
        t = L.letters(body)
        for way, src in (("forwards", t), ("backwards", t[::-1])):
            for m in lengths:
                if len(src) < m:
                    continue
                keys = np.lib.stride_tricks.sliding_window_view(src, m)
                for fam, alphabet, need in needs:
                    right = (keys[:, [p % m for p in need]] == np.array(list(need.values()))).sum(1)
                    tried += len(keys)
                    o = int(right.argmax())
                    best.append((int(right[o]), len(need), f"{name} {way}, {m} letters from letter {o + 1}, {fam}, "
                                 f"{alphabet or 'ordinary'} alphabet", L.to_text(keys[o])))
    return tried, sorted(best, key=lambda b: -b[0])


def _score(runs, lang):
    """Mean four-letter score over the runs: higher reads more like the language."""
    quads = [L.quad_mean(r[i : i + 4], lang) for r in runs for i in range(len(r) - 3)]
    return float(np.mean(quads)) if quads else None


def _runs(known):
    """Unbroken runs of positions."""
    out = []
    for p in sorted(known):
        if out and p == out[-1][-1] + 1:
            out[-1].append(p)
        else:
            out.append([p])
    return out


def key_reading(text, cribs):
    """How much the key letters beside the clues read as text, for each family and alphabet, in the
    best of the languages and either direction. Returns (rows, scores of real English in the same
    layout, scores of random letters), or None if no run is long enough to judge."""
    runs = _runs(X.letters_at(cribs))
    if sum(max(0, len(r) - 3) for r in runs) < 8:
        return None
    rows = []
    for fam, alphabet, need in _needed(text, cribs):
        letters = [np.array([need[p] for p in r], np.uint8) for r in runs]
        both = (letters, [r[::-1] for r in letters])
        rows.append((max(_score(r, lang) for r in both for lang in L.LANGS), fam, alphabet or "ordinary",
                     " ".join(L.to_text(r) for r in letters)))
    english = L.letters(S.HOLMES + S.MOBY + S.ALICE + S.CITIES)
    first, span = runs[0][0], runs[-1][-1] - runs[0][0] + 1
    real = [_score([english[i + r[0] - first : i + r[-1] - first + 1] for r in runs], "en") for i in range(len(english) - span + 1)]
    rng = np.random.default_rng(1)
    noise = [_score([rng.integers(0, 26, len(r)) for r in runs], "en") for _ in range(1000)]
    return sorted(rows, reverse=True), np.array(real), np.array(noise)


def default_texts():
    """The Kryptos texts, and the World Clock's names round the drum if the lists are here."""
    from . import kryptos, worldclock

    texts = kryptos.running_key_texts()
    for f in CLOCKS:
        if Path(f).exists():
            names = "".join(worldclock.load(f).cities)
            texts[f"World Clock names ({f})"] = names + names[:40]  # round the drum and on past the start
    return texts


def report(text, cribs, texts=None):
    texts = default_texts() if texts is None else texts
    tried, best = stretches(text, cribs, texts)
    full = [b for b in best if b[0] == b[1]]
    known = len(X.letters_at(cribs))
    lines = [f"Phrases of {LENGTHS[0]}-{LENGTHS[-1]} letters as a repeating key: {tried:,} keys from {len(texts)} texts.",
             f"Full matches: {len(full)}. A wrong key gets about {known / 26:.1f} of {known} letters right by luck."]
    for right, of, what, key in full or best[:3]:
        lines.append(f"  {'[FULL MATCH]' if right == of else f'[{right}/{of}]'} {what}: {key}")
    reading = key_reading(text, cribs)
    if reading:
        rows, real, noise = reading
        lines += ["", "Do the key letters beside the clues read as text? (average four-letter score; higher reads better)",
                  f"  Real English, same layout: {real.min():.1f} to {real.max():.1f} over {len(real):,} passages. "
                  f"Random letters: {noise.min():.1f} to {noise.max():.1f}."]
        for score, fam, alphabet, letters in rows:
            lines.append(f"  {score:6.1f}  {fam}, {alphabet} alphabet: {letters}")
        if rows[0][0] < real.min():
            lines.append("  None does: each scores below every real passage. So no ordinary text is the key on its own, whether "
                         "a repeating phrase or a running key. Text used with moved letters, other mixed alphabets or "
                         "in code is not covered.")
        else:
            lines.append("  At least one scores as well as some real text, so a text key isn't ruled out.")
    return "\n".join(lines)
