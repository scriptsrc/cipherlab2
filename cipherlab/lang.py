"""Language statistics: how much does a run of letters look like real text?"""
import gzip, math, unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
NAMES = {"en": "English", "fr": "French", "de": "German", "es": "Spanish", "it": "Italian"}
LANGS = list(NAMES)
_npz = np.load(DATA / "ngrams.npz")
QUAD = {l: _npz[f"{l}_quad"].astype(np.float32) for l in LANGS}
UNI = {l: _npz[f"{l}_uni"] for l in LANGS}
REF = {l: tuple(float(x) for x in _npz[f"{l}_ref"]) for l in LANGS}
IC = {l: float((UNI[l] ** 2).sum()) for l in LANGS}


def fold(text: str) -> str:
    """Strip accents and uppercase, so é counts as E."""
    text = text.replace("œ", "oe").replace("Œ", "OE").replace("æ", "ae").replace("Æ", "AE")
    text = "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))
    return text.upper()


def letters(text: str) -> np.ndarray:
    """A-Z as 0-25; everything else dropped."""
    b = np.frombuffer(fold(text).encode("ascii", "ignore"), np.uint8)
    return (b[(b >= 65) & (b <= 90)] - 65).astype(np.uint8)


def to_text(arr) -> str:
    return (np.asarray(arr, np.uint8) + 65).tobytes().decode()


def quad_mean(arr, lang) -> float:
    if len(arr) < 4:
        return REF[lang][0]
    a = np.asarray(arr).astype(np.int64)
    return float(QUAD[lang][a[:-3] * 17576 + a[1:-2] * 676 + a[2:-1] * 26 + a[3:]].mean())


def fit(arr, lang) -> float:
    """0 = letters in random order, 1 = typical text in this language."""
    lo, hi = REF[lang]
    return (quad_mean(arr, lang) - lo) / (hi - lo)


@lru_cache(None)
def words(lang) -> dict:
    with gzip.open(DATA / f"words_{lang}.txt.gz", "rt") as f:
        return {w: float(p) for w, p in (line.split("\t") for line in f)}


@lru_cache(None)
def keywords() -> list:
    with gzip.open(DATA / "keywords.txt.gz", "rt") as f:
        return f.read().upper().split("\n")


@lru_cache(None)
def keywords_extra() -> list:
    """Rarer words, names and phrases run together (from the public-domain Moby lists), for the
    known-plaintext searches only: see tools/build_extra_keywords.py."""
    with gzip.open(DATA / "keywords_extra.txt.gz", "rt") as f:
        return f.read().upper().split("\n")


def segment(arr, lang, limit=1500):
    """Put spaces back between words. Returns (text, share of letters in known words of 3+)."""
    s = to_text(arr[:limit]).lower()
    if not s:
        return "", 0.0
    known, n = words(lang), len(s)
    best, back = [0.0] + [-math.inf] * n, [(0, False)] * (n + 1)
    for i in range(1, n + 1):
        if best[i - 1] - 6 > best[i]:  # unknown letter
            best[i], back[i] = best[i - 1] - 6, (i - 1, False)
        for j in range(max(0, i - 20), i):
            p = known.get(s[j:i])
            if p is not None and best[j] + p > best[i]:
                best[i], back[i] = best[j] + p, (j, True)
    out, i, covered, prev_known = [], n, 0, True
    while i > 0:
        j, ok = back[i]
        if ok and i - j >= 3:
            covered += i - j
        if not ok and out and not prev_known:
            out[-1] = s[j:i] + out[-1]
        else:
            out.append(s[j:i])
        prev_known, i = ok, j
    text = " ".join(reversed(out)).upper()
    return text + (" …" if len(arr) > limit else ""), covered / n


def word_score(arr, lang):
    """Log-probability per letter of the best split into words, and the share
    of letters that fall in words of five or more."""
    s = to_text(arr).lower()
    known, n = words(lang).get, len(s)
    best, back = [0.0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        b, j0 = best[i - 1] - 6, i - 1
        for j in range(max(0, i - 14), i):
            p = known(s[j:i])
            if p is not None and best[j] + p > b:
                b, j0 = best[j] + p, j
        best[i], back[i] = b, j0
    i, long = n, 0
    while i > 0:
        if i - back[i] >= 5:
            long += i - back[i]
        i = back[i]
    return best[n] / max(n, 1), long / max(n, 1)
