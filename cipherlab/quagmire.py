"""Quagmire ciphers: a Vigenère with keyword-mixed alphabets, tested exactly against the cribs.

K1 and K2 used one KRYPTOS-mixed alphabet on both sides of the tableau (a Quagmire III).
The other members of the family mix only one side, or each side with its own keyword:

  * Quagmire I: plain side mixed by a keyword, cipher side in order;
  * Quagmire II: plain side in order, cipher side mixed;
  * Quagmire III: both sides mixed by the same keyword (any word, not only KRYPTOS);
  * Quagmire IV: each side its own keyword. Every word is paired with KRYPTOS,
    PALIMPSEST and ABSCISSA (the K1-K3 keywords) on the other side, both ways round.

Each word in the full keyword list (736,000) is tried. With the two alphabets fixed, the cribs
fix the key letter at each of their 24 positions; a repeating key must give the same letter
wherever two positions share a key slot. Every key length up to 26 at which at least 8 known
letters share a slot is tried (shorter keys of the others can't be told from luck),
Vigenère-style and Beaufort-style (variant Beaufort is the same test as Vigenère).
"""
import os
import threading

import numpy as np

from . import ciphers as C, cribs as X, kernels as K, lang as L
from .hunt import LEAST, Finding

SPACE = "Quagmire"
LONGEST = 26
FIXED = ("KRYPTOS", "PALIMPSEST", "ABSCISSA")
FAMS = ("Vigenère", "Beaufort")


def table(words):
    """Row per keyword: letter -> position in that keyword's mixed alphabet."""
    t = np.empty((len(words), 26), np.int64)
    for i, w in enumerate(words):
        t[i, [ord(ch) - 65 for ch in C.keyed_alphabet(w)]] = np.arange(26)
    return t


def kinds(words):
    """(name, plain row, cipher row) index arrays over a table of [''] + FIXED + words."""
    n, base = len(words), 1 + len(FIXED)
    w = np.arange(n) + base
    zero = np.zeros(n, np.int64)
    out = [("Quagmire I (keyword plain alphabet, plain cipher alphabet)", w, zero),
           ("Quagmire II (plain alphabet in order, keyword cipher alphabet)", zero, w),
           ("Quagmire III (one keyword alphabet on both sides)", w, w)]
    for j, f in enumerate(FIXED):
        out.append((f"Quagmire IV ({f} plain alphabet, keyword cipher alphabet)", np.full(n, 1 + j), w))
        out.append((f"Quagmire IV (keyword plain alphabet, {f} cipher alphabet)", w, np.full(n, 1 + j)))
    return out


def label(i, words):
    return "the alphabet in order" if i == 0 else (FIXED[i - 1] if i <= len(FIXED) else words[i - 1 - len(FIXED)])


def decrypt(text, cribs, prow, crow, fam, m):
    """Plaintext with the key letters the cribs fix; each free key letter picked to make its
    letters most like English, one key slot at a time."""
    c = L.letters(text).astype(np.int64)
    pinv = np.argsort(prow)  # position -> letter
    key = X.letters_at(cribs)
    fixed = {}
    for p, v in key.items():
        k = (crow[c[p]] - prow[v]) % 26 if fam == 0 else (crow[c[p]] + prow[v]) % 26
        fixed.setdefault(p % m, k)
    uni = np.log(L.UNI["en"] + 1e-6)
    out = np.empty(len(c), np.int64)
    for s in range(m):
        idx = np.arange(s, len(c), m)
        options = [fixed[s]] if s in fixed else range(26)
        best = max(options, key=lambda k: uni[pinv[(crow[c[idx]] - k) % 26 if fam == 0 else (k - crow[c[idx]]) % 26]].sum())
        out[idx] = pinv[(crow[c[idx]] - best) % 26 if fam == 0 else (best - crow[c[idx]]) % 26]
    return L.to_text(out), "".join("?" if s not in fixed else "*" for s in range(m))


def search(text, cribs, words=None, workers=None):
    n_text = len(L.letters(text))
    words = words or [w for w in L.keywords() + L.keywords_extra() if 3 <= len(w)]
    tab = table([""] + list(FIXED) + words)
    known = X.letters_at(cribs)
    c = L.letters(text).astype(np.int64)
    cpos = np.array(sorted(known), np.int64)
    cplain = np.array([known[p] for p in cpos], np.int64)
    ccipher = c[cpos]
    periods = np.array([m for m in range(1, min(LONGEST, n_text) + 1)
                        if len(cpos) - len({int(p) % m for p in cpos}) >= LEAST], np.int64)
    shared = {int(m): len(cpos) - len({int(p) % int(m) for p in cpos}) for m in periods}
    groups = kinds(words)
    tried = float(sum(len(p) for _, p, _ in groups) * len(FAMS) * len(periods))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    out, lucky = [], [0]
    for name, prows, crows in groups:
        pairs = np.stack([prows, crows], 1).astype(np.int64)
        for fam in range(len(FAMS)):
            hits, per = np.empty(len(pairs), np.int64), np.empty(len(pairs), np.int64)
            chunks = np.array_split(np.arange(len(pairs)), workers)
            threads = [threading.Thread(target=K.quag_best, args=(tab, tab, pairs[ch], cpos, cplain, ccipher, periods, fam,
                                                                  hits[ch[0]:ch[-1] + 1] if len(ch) else hits[:0],
                                                                  per[ch[0]:ch[-1] + 1] if len(ch) else per[:0]))
                       for ch in chunks]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            full = np.nonzero(hits == len(cpos))[0]
            sh = np.array([shared[int(m)] for m in per[full]], np.int64)
            strong = full[tried * 26.0 ** -sh.astype(float) < 1]
            luck = full[tried * 26.0 ** -sh.astype(float) >= 1]
            lucky[0] += len(luck)
            pick = list(strong) + list(luck[np.argsort(-sh[tried * 26.0 ** -sh.astype(float) >= 1])][:5])
            pick.append(int(np.lexsort((per, -hits))[0]))
            seen = set()
            for j in pick:
                pi, ci, m = int(pairs[j, 0]), int(pairs[j, 1]), int(per[j])
                if (pi, ci, m) in seen:
                    continue
                seen.add((pi, ci, m))
                f = Finding(SPACE, f"{name}: plain {label(pi, words)}, cipher {label(ci, words)}, {FAMS[fam]}, key of "
                                   f"length {m}", int(hits[j]), len(cpos), shared[m], tried,
                            params={"model": name.split(" (")[0], "plain": label(pi, words), "cipher": label(ci, words),
                                    "fam": fam, "period": m})
                if f.full:
                    f.text, f.params["slots"] = decrypt(text, cribs, tab[pi], tab[ci], fam, m)
                out.append(f)
    for f in out:
        f.params["luck_full"] = lucky[0]  # full matches luck explains, most of them not kept
    return out


def report(text, cribs):
    found = search(text, cribs)
    strong = sorted((f for f in found if f.full and f.chance < 1), key=lambda f: f.chance)
    luck = found[0].params["luck_full"] if found else 0
    lines = [f"{SPACE} search: every keyword as a mixed alphabet, I to IV, key lengths where at least {LEAST} known letters share key letters.", "",
             f"Full matches unlikely to be luck: {len(strong)}"]
    for f in strong[:20]:
        lines += ["  " + f.line(), "      " + f.text]
    lines += [f"Full matches explained by luck: {luck:,}", "", "Best of each kind, at the shortest key that fits best:"]
    kinds_seen = {}
    for f in found:
        k = f.model.split(":")[0] + str(f.params["fam"])
        if k not in kinds_seen or (f.hits, f.shared) > (kinds_seen[k].hits, kinds_seen[k].shared):
            kinds_seen[k] = f
    lines += ["  " + f.line() for f in kinds_seen.values()]
    return "\n".join(lines)
