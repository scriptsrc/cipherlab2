"""Keys that change as they go, tested exactly against the cribs.

Three kinds, none of which repeats the way our repeating-key searches assume:

  * Progressive keys: a repeating key of length m that moves on by a fixed step each time it
    repeats (key letter i = base[(i + o) mod m] + step * ((i + o) div m)). Every testable length,
    every step 1-25 and every starting point o. Variant Beaufort is the Vigenère test with the
    signs flipped, so only Vigenère and Beaufort are counted.
  * Number keys (Gronsfeld, Gromark): each key value is a digit 0-9 added within a mixed
    alphabet. Whatever rule makes the digits, the cribs then need every one of their 24 key
    values to be a digit, which a wrong alphabet passes only about once in ten billion times.
    So every alphabet pair from the full keyword list is tested at once, with no rule assumed.
    Gromark's own rule (k[i] = k[i-5] + k[i-4] mod 10, and others like it) is then run on any
    alphabet pair that passes.
  * Seed-grown keys mod 26: k[i] = k[i-a] + k[i-b] mod 26 from every seed of up to 5 letters,
    for every pair of taps a < b <= 5 (a lagged-Fibonacci key; Gromark with letters).
"""
import math
import os
import threading

import numpy as np

from . import ciphers as C, cribs as X, kernels as K, lang as L
from .hunt import ALPHABETS, LEAST, LONGEST, Finding, Setup

FAMS = ("Vigenère", "Beaufort")
SPACES = ("progressive key", "number key", "seed-grown key")
FIXED = ("", "KRYPTOS")  # the plain-side alphabets paired with every word: in order, KRYPTOS
SEED = 5  # longest seed for keys mod 26
DIGIT_SEED = 6  # longest seed for digit keys (Gromark's own is 5)


def _implied(st, fam):
    return (st.ca[st.cp] - st.cv) % 26 if fam == 0 else (st.ca[st.cp] + st.cv) % 26


def _decrypt(st, fam, key):
    c = st.ca
    return st.letters((c - key) % 26 if fam == 0 else (key - c) % 26)


def _threads(fn, total, workers):
    chunks = np.array_split(np.arange(total), workers)
    outs = []
    threads = []
    for ch in chunks:
        if not len(ch):
            continue
        out = np.zeros(4, np.int64)
        outs.append(out)
        threads.append(threading.Thread(target=fn, args=(int(ch[0]), int(ch[-1]) + 1, out)))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    best = max(outs, key=lambda o: o[0])
    full = sum(int(o[2]) for o in outs)
    first = next((int(o[3]) for o in outs if o[3] >= 0), -1)
    return int(best[0]), int(best[1]), full, first


# ---- progressive keys --------------------------------------------------------------


def progressive(text, cribs):
    out, seen = [], set()
    sts = [Setup(text, cribs, a) for a in ALPHABETS]
    cp = sts[0].cp
    periods = [m for m in range(1, LONGEST + 1) if len(cp) - len({int(p) % m for p in cp}) >= LEAST]
    tried = float(len(sts) * len(FAMS) * 25 * sum(periods))
    for st in sts:
        for fam in range(len(FAMS)):
            k = _implied(st, fam)
            best = None
            for m in periods:
                shared = len(cp) - len({int(p) % m for p in cp})
                for step in range(1, 26):
                    for o in range(m):
                        q = cp + o
                        adj = (k - step * (q // m)) % 26
                        slots = {}
                        for s, v in zip((q % m).tolist(), adj.tolist()):
                            slots.setdefault(s, {}).setdefault(v, 0)
                            slots[s][v] += 1
                        h = sum(max(c.values()) for c in slots.values())
                        if h == len(cp) or best is None or (h, shared) > (best[0], best[1]):
                            f = Finding(SPACES[0], f"{FAMS[fam]} key of length {m}, moving on {step} each cycle, "
                                                   f"starting at its letter {o + 1}, {st.aname}",
                                        h, len(cp), shared, tried,
                                        params={"alphabet": st.alphabet, "fam": fam, "period": m, "step": step, "offset": o})
                            if f.full:
                                base = {}
                                for s, v in zip((q % m).tolist(), adj.tolist()):
                                    base[s] = v
                                i = np.arange(st.n) + o
                                slot = i % m
                                key = np.array([base.get(int(s), -1) for s in slot])
                                key = np.where(key < 0, -1, (key + step * (i // m)) % 26)
                                text_ = _decrypt(st, fam, np.where(key < 0, 0, key))
                                f.text = "".join("?" if kk < 0 else ch for kk, ch in zip(key, text_))
                                if f.text not in seen:  # other starting points often give the same key
                                    seen.add(f.text)
                                    out.append(f)
                            if best is None or (h, shared) > (best[0], best[1]):
                                best = (h, shared, f)
            if best and not best[2].full:
                out.append(best[2])
    return out


# ---- number keys (Gronsfeld, Gromark) ------------------------------------------------


def gromark_alphabet(word):
    """Gromark's mixed alphabet: the keyword alphabet written in rows under the keyword's
    distinct letters, read off by columns in the keyword's alphabetical order."""
    w = "".join(dict.fromkeys(C.fold(word)))
    rows = C.keyed_alphabet(w)
    cols = [rows[i::len(w)] for i in range(len(w))]
    return "".join(cols[i] for i in sorted(range(len(w)), key=lambda i: w[i]))


def _pos_table(alphabets):
    t = np.empty((len(alphabets), 26), np.int64)
    for i, a in enumerate(alphabets):
        t[i, [ord(ch) - 65 for ch in a]] = np.arange(26)
    return t


def number_keys(text, cribs, words=None, workers=None):
    words = words or [w for w in L.keywords() + L.keywords_extra() if 3 <= len(w)]
    from . import double, themes
    small = list(dict.fromkeys(list(double.KRYPTOS_WORDS) + list(themes.words())))
    alphabets = [C.keyed_alphabet(a) for a in FIXED] + [C.keyed_alphabet(w) for w in words] + \
                [gromark_alphabet(w) for w in small if len(set(w)) > 1]
    names = ["the alphabet in order", "KRYPTOS"] + words + [f"{w} (Gromark columns)" for w in small if len(set(w)) > 1]
    tab = _pos_table(alphabets)
    known = X.letters_at(cribs)
    cpos = np.array(sorted(known), np.int64)
    pl = np.array([known[p] for p in cpos], np.int64)
    c = L.letters(text).astype(np.int64)
    cc = c[cpos]
    n_alpha = len(alphabets)
    every = np.arange(n_alpha)
    # (plain alphabet rows, cipher alphabet rows): fixed plain with every cipher side, every plain
    # side with a fixed cipher side, and the same alphabet on both sides
    kinds = []
    for j in range(len(FIXED)):
        kinds.append(("plain " + names[j], np.full(n_alpha, j), every))
        kinds.append(("cipher " + names[j], every, np.full(n_alpha, j)))
    kinds.append(("same alphabet both sides", every, every))
    p_each = 10 / 26
    shared = len(cpos) * math.log(1 / p_each) / math.log(26)  # the evidence in 24 digits, in letters
    # Keyword alphabets differ only in their first few letters, so many give the same 24 key
    # values. Luck counts distinct key-value patterns, not alphabet pairs.
    patterns = set()
    passes, best = {}, (-1, None)
    for kind, prow, crow in kinds:
        cpos_c = tab[crow[:, None], cc[None, :]]
        ppos = tab[prow[:, None], pl[None, :]]
        for fam in range(len(FAMS)):
            d = (cpos_c - ppos) % 26 if fam == 0 else (cpos_c + ppos) % 26
            rows = np.ascontiguousarray(d.astype(np.int8))
            patterns.update(np.unique(rows.view(np.dtype((np.void, rows.shape[1])))).tolist())
            ok = (d < 10).sum(1)
            top = int(ok.argmax())
            if ok[top] > best[0]:
                best = (int(ok[top]), (kind, int(prow[top]), int(crow[top]), fam))
            for i in np.nonzero(ok == len(cpos))[0]:
                passes.setdefault((fam, d[i].tobytes()), []).append((int(prow[i]), int(crow[i]), d[i]))
    tried = float(len(patterns))
    out = []
    h, (kind, pi, ci, fam) = best
    out.append(Finding(SPACES[1], f"best alphabet pair: plain {names[pi]}, cipher {names[ci]}, {FAMS[fam]}-style digits "
                                  f"({h} of {len(cpos)} key values are digits)", h, len(cpos), shared, tried,
                       params={"plain": names[pi], "cipher": names[ci], "fam": fam, "passes": len(passes),
                               "pairs": sum(len(v) for v in passes.values()), "patterns": len(patterns)}))
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    for (fam, _), group in passes.items():
        pi, ci, d = group[0]
        others = f" (and {len(group) - 1} other alphabet pairs with the same digits)" if len(group) > 1 else ""
        f = Finding(SPACES[1], f"every key value a digit: plain {names[pi]}, cipher {names[ci]}{others}, {FAMS[fam]}-style",
                    len(cpos), len(cpos), shared, tried, params={"plain": names[pi], "cipher": names[ci], "fam": fam,
                                                                 "digits": "".join(map(str, d.tolist()))})
        out.append(f)
        options = [(tab[a], tab[b], names[a], names[b]) for a, b, _ in group]
        out += _gromark_rules(text, cpos, d, options, fam, workers)
    return out


def _gromark_rules(text, cpos, d, options, fam, workers):
    """Run digit recurrences on alphabet pairs whose crib key values are all the digits d.
    The cribs can't tell those pairs apart, so a full match is decrypted with each and the
    one that reads most like English is kept."""
    out = []
    c = L.letters(text).astype(np.int64)
    prow, crow, pname, cname = options[0]
    rules = [(a, b) for b in range(2, DIGIT_SEED + 1) for a in range(1, b)]
    tried = float(sum(10 ** b for _, b in rules))
    for a, b in rules:
        res = _threads(lambda lo, hi, o: K.recurrence_scan(d.astype(np.int64), cpos, b, a, b, 10, lo, hi, o), 10 ** b, workers)
        h, bseed, full, first = res
        seed = first if full else bseed
        key = _grow(seed, b, a, b, 10, len(c))
        f = Finding(SPACES[1], f"Gromark-style digits k[i] = k[i-{a}] + k[i-{b}] mod 10, seed "
                               f"{''.join(map(str, key[:b]))}: plain {pname}, cipher {cname}, {FAMS[fam]}-style",
                    h, len(cpos), len(cpos) - b, tried, params={"taps": (a, b), "full_seeds": full})
        if f.full:
            reads = []
            for pr, cr, pn, cn in options:
                arr = np.argsort(pr)[(cr[c] - key) % 26 if fam == 0 else (key - cr[c]) % 26]
                reads.append((L.fit(arr, "en"), L.to_text(arr), pn, cn))
            fit, f.text, pn, cn = max(reads)
            f.fit = fit
            f.model = f.model.replace(f"plain {pname}, cipher {cname}", f"plain {pn}, cipher {cn}")
        if f.full or h >= len(cpos) - 2:
            out.append(f)
    return out


def _grow(seed, s, a, b, M, n):
    key = np.zeros(max(n, s), np.int64)
    for i in range(s):
        key[i] = seed % M
        seed //= M
    for i in range(s, n):
        key[i] = (key[i - a] + key[i - b]) % M
    return key[:n]


# ---- seed-grown keys mod 26 -----------------------------------------------------------


def seed_grown(text, cribs, workers=None):
    workers = workers or max(1, (os.cpu_count() or 2) - 1)
    sts = [Setup(text, cribs, a) for a in ALPHABETS]
    rules = [(a, b) for b in range(2, SEED + 1) for a in range(1, b)]
    tried = float(len(sts) * len(FAMS) * sum(26 ** b for _, b in rules))
    out = []
    for st in sts:
        for fam in range(len(FAMS)):
            k = _implied(st, fam).astype(np.int64)
            best = None
            for a, b in rules:
                h, bseed, full, first = _threads(
                    lambda lo, hi, o: K.recurrence_scan(k, st.cp, b, a, b, 26, lo, hi, o), 26 ** b, workers)
                seed = first if full else bseed
                key = _grow(seed, b, a, b, 26, st.n)
                f = Finding(SPACES[2], f"{FAMS[fam]} key k[i] = k[i-{a}] + k[i-{b}] mod 26 from seed "
                                       f"{st.letters(key[:b])}, {st.aname}", h, len(st.cp), len(st.cp) - b, tried,
                            params={"alphabet": st.alphabet, "fam": fam, "taps": (a, b), "full_seeds": full})
                if f.full:
                    f.text = _decrypt(st, fam, key)
                    out.append(f)
                elif best is None or (f.hits, f.shared) > (best.hits, best.shared):
                    best = f
            if best:
                out.append(best)
    return out


# ---- all three ------------------------------------------------------------------------


def search(text, cribs, words=None, workers=None):
    return progressive(text, cribs) + number_keys(text, cribs, words, workers) + seed_grown(text, cribs, workers)


def report(text, cribs):
    found = search(text, cribs)
    lines = ["Keys that change as they go: progressive keys, number keys (Gronsfeld, Gromark), seed-grown keys.", ""]
    strong = sorted((f for f in found if f.full and f.chance < 1), key=lambda f: f.chance)
    lines.append(f"Full matches unlikely to be luck: {len(strong)}")
    for f in strong[:20]:
        lines += ["  " + f.line(), "      " + f.text]
    luck = [f for f in found if f.full and f.chance >= 1]
    lines += [f"Full matches explained by luck: {len(luck)}", "", "Best of each kind:"]
    for space in SPACES:
        mine = [f for f in found if f.space == space]
        if mine:
            top = max(mine, key=lambda f: (f.hits, f.shared))
            lines.append("  " + top.line())
    info = next((f.params for f in found if "passes" in f.params), {})
    lines += ["", f"Number keys: {info.get('patterns', 0):,} distinct key-value patterns from every alphabet pair; "
                  f"{info.get('passes', 0):,} of them all digits 0-9 ({info.get('pairs', 0):,} alphabet pairs)."]
    return "\n".join(lines)
