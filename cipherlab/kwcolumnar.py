"""Columnar transposition keyed by real words, then a repeating key, tested exactly.

The every-order search settles widths up to 13; past that, so many orders exist that some
always fit the cribs by luck. A column order taken from a keyword (columns read in the
alphabetical order of its letters, as keys are made by hand) is one guess per word, so a
word that fits every known letter would stand out.

Every word in the keyword lists (736,000, up to 48 letters) is tried, at its own width:
  * standard columnar: repeated letters read left to right, one column at a time;
  * Myszkowski: columns under a repeated letter are read together, row by row;
each with the text written in rows and read off by columns, or the reverse, with the key
applied before or after, Vigenère, Beaufort or variant Beaufort, in the ordinary and KRYPTOS
alphabets, at every key length the cribs can test. Words giving the same arrangement are
tried once.
"""
import os
import threading

import numpy as np

from . import lang as L
from .hunt import FAMS, LONGEST, ORDERS, Finding, columnar_src, complete, score_src, setups, shared_letters

SPACE = "keyword columnar"


def keyword_order(word):
    return np.argsort(L.letters(word), kind="stable").astype(np.int64)


def myszkowski_src(word, n):
    """Plaintext written in rows under the keyword; for each letter in alphabetical order, the
    columns under it are read together, row by row. Returns src (plaintext i -> position)."""
    key = L.letters(word)
    w = len(key)
    read = []
    for letter in np.unique(key):
        cols = np.nonzero(key == letter)[0]
        for r in range((n + w - 1) // w):
            read += [r * w + c for c in cols if r * w + c < n]
    src = np.empty(n, np.int64)
    src[np.array(read, np.int64)] = np.arange(n)
    return src


def arrangements(words, n):
    """(label, kind, src) for each distinct arrangement, with one word that gives it."""
    seen, out = set(), []
    for w in words:
        if not 4 <= len(w) < n:
            continue
        ranks = tuple(np.unique(L.letters(w), return_inverse=True)[1].tolist())
        standard = ("standard", tuple(np.argsort(ranks, kind="stable").tolist()))
        # with no repeated letter, Myszkowski is the same as standard
        kinds = (standard,) if len(set(ranks)) == len(ranks) else (standard, ("Myszkowski", ranks))
        for kind, sig in kinds:
            if (kind, sig) in seen:
                continue
            seen.add((kind, sig))
            src = columnar_src(keyword_order(w), n) if kind == "standard" else myszkowski_src(w, n)
            out.append((w, kind, src))
    return out


def search(text, cribs, words=None, workers=None, log=None):
    n = len(L.letters(text))
    words = words or L.keywords() + L.keywords_extra()
    arr = arrangements(words, n)
    if log:
        log(f"{len(arr):,} distinct arrangements from {len(words):,} words")
    tried = float(len(arr) * 2 * 6 * LONGEST)
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out, lock = [], threading.Lock()
    for st in setups(text, cribs):
        best = [-1, None]

        def work(chunk):
            local_best, found = -1, []
            for w, kind, src0 in chunk:
                for inv in (False, True):
                    src = np.argsort(src0) if inv else src0
                    b = score_src(st, src)
                    top = int(b.max())
                    if top > local_best:
                        local_best, at = top, (w, kind, inv, src, np.unravel_index(int(b.argmax()), b.shape))
                    if top == len(st.cp):
                        for o, f, m in zip(*np.nonzero(b == len(st.cp))):
                            found.append((w, kind, inv, src, int(o), int(f), int(m)))
            with lock:
                out_found.extend(found)
                if local_best > best[0]:
                    best[0], best[1] = local_best, at

        out_found = []
        threads = [threading.Thread(target=work, args=(arr[i::workers],)) for i in range(workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        for w, kind, inv, src, o, f, m in out_found:
            name = _name(w, kind, inv)
            shared = shared_letters(st, src, o, m)
            fi = Finding(SPACE, f"{name}; {FAMS[f]} key of length {m}, {ORDERS[o]}, {st.aname}", len(st.cp), len(st.cp),
                         shared, tried, params={"key": w, "kind": kind, "inv": inv, "order": o, "fam": f, "period": m,
                                                "alphabet": st.alphabet})
            if fi.chance < 1 or len([x for x in out if x.full]) < 50:
                fi.text, key = complete(st, src, o, f, m)
                fi.model += f" ({key})"
            out.append(fi)
        w, kind, inv, src, (o, f, m) = best[1]
        out.append(Finding(SPACE, f"best: {_name(w, kind, inv)}; {FAMS[f]} key of length {m}, {ORDERS[o]}, {st.aname}",
                           best[0], len(st.cp), shared_letters(st, src, int(o), int(m)), tried,
                           params={"key": w, "kind": kind, "inv": inv, "order": int(o), "fam": int(f), "period": int(m),
                                   "alphabet": st.alphabet}))
    return out


def _name(w, kind, inv):
    return (f"{kind} columnar keyed by {w}, {len(w)} columns, "
            f"{'written in columns, read in rows' if inv else 'written in rows, read off by columns'}")


def report(text, cribs, log=None):
    found = search(text, cribs, log=log)
    strong = sorted((f for f in found if f.full and f.chance < 1), key=lambda f: f.chance)
    luck = [f for f in found if f.full and f.chance >= 1]
    lines = [f"Keyword columnar search: every word as a column key, standard and Myszkowski, then a repeating key.", "",
             f"Full matches unlikely to be luck: {len(strong)}"]
    for f in strong[:20]:
        lines += ["  " + f.line(), "      " + f.text]
    lines += [f"Full matches explained by luck: {len(luck)}"]
    for f in sorted(luck, key=lambda f: f.chance)[:5]:
        lines.append("  " + f.line())
    lines += ["", "Best in each alphabet:"] + ["  " + f.line() for f in found if f.model.startswith("best")]
    return "\n".join(lines)
