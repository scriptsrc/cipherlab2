"""A running key from a text, combined with moving the letters (a transposition).

textkey.py shows that no ordinary text is K4's key if no letters are moved: the key letters beside
the clues would read as text, and they don't. With a transposition as well, those key letters are
scattered through the key, so nothing can be read off; the texts have to be tried one by one.

For each arrangement, family, alphabet and order (key then move, or move then key), every known
letter needs one particular key letter at one particular place in the key. So each test asks: at
which starting letters of the texts do 24 letters sit at given offsets? Each text, forwards and
backwards, is held as 26 bitsets, one per letter, and ANDing shifted bitsets tests 64 starting
letters at once, stopping at the first wrong letter.

The texts are OCR scans, so a typo could spoil the right answer. A key may get up to MISSES of the
known letters wrong: the 24 are split into MISSES + 1 groups, at least one of which must then be
entirely right, and every start that fits a whole group is counted against all 24.

A running key fixes every letter of the plaintext, so any match decrypts in full and can be read.
"""
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import lang as L, mixed as MX
from .hunt import FAMS, ORDERS, setups
from .kernels import _plain_of, fast, need_key
from .sweep import reads

MISSES = 7  # known letters a key may get wrong: 17 of 24 right is still far beyond luck
CHUNK = 2048  # arrangements per piece of work


def text_bits(texts, n):
    """Every text forwards and backwards, end to end. Returns (letters, segments [(name, direction,
    start, length)], bits [26, words] with bit p of letter x set where letter p is x, valid [words]
    with bit o set where a key of n letters starting at o stays inside one text)."""
    parts, segs, at = [], [], 0
    for name, body in texts.items():
        t = L.letters(body)
        if len(t) < n:
            continue
        for way, s in (("forwards", t), ("backwards", t[::-1])):
            parts.append(s)
            segs.append((name, way, at, len(s)))
            at += len(s)
    T = np.concatenate(parts).astype(np.uint8) if parts else np.zeros(0, np.uint8)
    words = (len(T) + 63) // 64 + 3  # room to read past the end when shifting
    bits = np.zeros((26, words * 64), bool)
    bits[T, np.arange(len(T))] = True
    valid = np.zeros(words * 64, bool)
    for _, _, start, length in segs:
        valid[start : start + length - n + 1] = True
    pack = lambda b: np.packbits(b.reshape(-1, 64)[:, ::-1], axis=1).view(">u8").astype(np.uint64).ravel()
    return T, segs, np.stack([pack(b) for b in bits]), pack(valid)


@fast
def _load(bits, x, d, w):
    """Word w of letter x's bitset moved down by d places: bit o is set where letter o + d is x."""
    q, r = w + (d >> 6), d & 63
    if r == 0:
        return bits[x, q]
    return (bits[x, q] >> np.uint64(r)) | (bits[x, q + 1] << np.uint64(64 - r))


@fast
def scan(srcs, lo, hi, order, fam, cp, ca, cv, alpha, bits, valid, T, freq, groups, least, out, found):
    """Every start in the texts where a key fits at least `least` known letters, for arrangements
    lo..hi-1. Adds (arrangement, start, letters right) to out; returns the new count, which may be
    more than out holds. groups: rows of known-letter indices, one of which must be entirely right."""
    n, words = len(cp), len(valid) - 3
    d, v = np.empty(n, np.int64), np.empty(n, np.int64)
    g = np.empty(groups.shape[1], np.int64)
    for a in range(lo, hi):
        for i in range(n):
            at = srcs[a, cp[i]]
            d[i] = cp[i] if order == 0 else at
            v[i] = alpha[need_key(ca[at], cv[i], fam)]
        for k in range(groups.shape[0]):
            for j in range(groups.shape[1]):  # rarest letters first, so most words stop at once
                g[j] = groups[k, j]
                m = j
                while m > 0 and freq[v[g[m]]] < freq[v[g[m - 1]]]:
                    g[m], g[m - 1] = g[m - 1], g[m]
                    m -= 1
            for w in range(words):
                acc = valid[w]
                for j in range(len(g)):
                    if acc == 0:
                        break
                    acc &= _load(bits, v[g[j]], d[g[j]], w)
                while acc != 0:
                    b = 0
                    while (acc >> np.uint64(b)) & np.uint64(1) == 0:
                        b += 1
                    acc &= ~(np.uint64(1) << np.uint64(b))
                    o = w * 64 + b
                    hits, earlier = 0, False
                    for i in range(n):
                        hits += T[o + d[i]] == v[i]
                    for e in range(k):  # an earlier group fitting whole has already reported this start
                        whole = True
                        for j in range(groups.shape[1]):
                            if T[o + d[groups[e, j]]] != v[groups[e, j]]:
                                whole = False
                        if whole:
                            earlier = True
                    if hits >= least and not earlier:
                        if found < len(out):
                            out[found, 0], out[found, 1], out[found, 2] = a, o, hits
                        found += 1
    return found


def _identity_first(table, n):
    """The arrangements with 'no letters moved' put first as row 0; returns (rows, name of row)."""
    rows, labels, describe = table
    srcs = np.vstack([np.arange(n, dtype=np.int8)[None, :], rows])
    return srcs, lambda r: "no letters moved" if r == 0 else describe(labels[(r - 1) // 2], (r - 1) % 2 == 1)


class Found:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    def line(self):
        mark = "FULL MATCH" if self.hits == self.known else f"{self.hits}/{self.known}"
        return (f"[{mark}] {self.what}, expected by luck {self.chance:.2g}"
                + (f", reads as English {self.fit:.2f}" if self.fit is not None else ""))


class MovedKey:
    def __init__(self, text, cribs, texts, table=None, misses=MISSES, workers=None, log=print):
        """table is (rows, labels, describe) as mixed.grid_table gives; by default the turned grids
        and rail fences. Row 0 is always the text with no letters moved."""
        self.text, self.cribs, self.log = text, cribs, log
        self.n = len(L.letters(text))
        self.srcs, self.name = _identity_first(table or MX.grid_table(self.n), self.n)
        self.T, self.segs, self.bits, self.valid = text_bits(texts, self.n)
        self.freq = np.bincount(self.T, minlength=26) / max(1, len(self.T))
        self.st = setups(text, cribs)
        known = len(self.st[0].cp)
        self.known, self.misses = known, misses
        self.least = known - misses
        self.groups = np.array([list(range(k, known, misses + 1))[: known // (misses + 1)] for k in range(misses + 1)],
                               np.int64)
        if self.groups.shape[1] < 2:
            raise ValueError("too few known letters for that many misses")
        self.starts = int(sum(bin(int(w)).count("1") for w in self.valid))
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.hits = []  # (alphabet index, order, fam, arrangement, start, letters right)
        self.tests = 0

    def run(self):
        rows = len(self.srcs)
        chunks = [(lo, min(lo + CHUNK, rows)) for lo in range(0, rows, CHUNK)]
        started = time.time()
        combos = [(s, o, f) for s in range(len(self.st)) for o in range(2) for f in range(3)]
        with ThreadPoolExecutor(self.workers) as pool:
            for step, (s, o, f) in enumerate(combos, 1):
                st = self.st[s]
                args = (o, f, st.cp, st.ca, st.cv, st.alpha, self.bits, self.valid, self.T, self.freq, self.groups,
                        self.least)
                for a, start, h in [h for part in pool.map(lambda c: self._piece(c, args), chunks) for h in part]:
                    self.hits.append((s, o, f, a, start, h))
                self.tests += rows * self.starts
                left = (time.time() - started) / step * (len(combos) - step)
                self.log(f"{step}/{len(combos)}: {st.aname}, {ORDERS[o]}, {FAMS[f]}: {len(self.hits)} found so far, "
                         f"about {left / 60:.1f} min left")
        return self

    def _piece(self, chunk, args):
        room = 64
        while True:
            out = np.empty((room, 3), np.int64)
            got = scan(self.srcs, *chunk, *args, out, 0)
            if got <= room:
                return [tuple(r) for r in out[:got].tolist()]
            room = got

    def luck(self, hits=None):
        """Starts that luck alone would fit this well over the whole search (1 in 26 per letter)."""
        lo = self.least if hits is None else hits
        p = sum(math.comb(self.known, h) * 26.0 ** -h * (25 / 26) ** (self.known - h) for h in range(lo, self.known + 1))
        return self.tests * p

    def where(self, start):
        for name, way, at, length in self.segs:
            if at <= start < at + length:
                return name, way, start - at

    def decrypt(self, s, o, f, a, start):
        st, src = self.st[s], self.srcs[a].astype(np.int64)
        k = st.pos[self.T[start : start + self.n].astype(np.int64)]
        if o == 0:  # key, then move: the key runs along the plaintext
            p = [_plain_of(st.ca[src[i]], k[i], f) for i in range(self.n)]
        else:  # move, then key: the key runs along the ciphertext
            y = [_plain_of(st.ca[j], k[j], f) for j in range(self.n)]
            p = [y[src[i]] for i in range(self.n)]
        return st.letters(p), L.to_text(self.T[start : start + self.n])

    def findings(self):
        out = []
        for s, o, f, a, start, h in self.hits:
            st, src = self.st[s], self.srcs[a].astype(np.int64)
            name, way, at = self.where(start)
            text, key = self.decrypt(s, o, f, a, start)
            # Chance of this many right by luck, with the texts' own letter frequencies.
            need = [st.alpha[need_key(st.ca[src[p]], v, f)] for p, v in zip(st.cp, st.cv)]
            got = [self.T[start + (p if o == 0 else src[p])] == x for p, x in zip(st.cp, need)]
            p_right = math.prod(self.freq[x] for x, ok in zip(need, got) if ok)
            chance = self.tests * math.comb(self.known, h) * p_right
            what = f"{name} {way} from letter {at + 1}, {self.name(a)}, {FAMS[f]}, {st.aname}, {ORDERS[o]}"
            out.append(Found(what=what, hits=h, known=self.known, chance=chance, text=text, key=key,
                             fit=reads(text, self.cribs), params={"alphabet": st.alphabet, "order": o, "fam": f,
                                                                  "row": a, "text": name, "direction": way,
                                                                  "start": at}))
        return sorted(out, key=lambda x: (-x.hits, x.chance))


def report(text, cribs, texts, columns=False, workers=None, log=print, misses=MISSES, out=None):
    """The whole search as text, over keyword columns or over turned grids and rail fences; with out,
    also written to out/summary.txt."""
    if columns:
        from .sweep import keyword_table

        log("Building the keyword arrangements (about a minute)")
        what, table = "keyword columns (standard and Myszkowski, rows or columns)", keyword_table(len(L.letters(text)))
    else:
        what, table = "turned grids and rail fences, as in K3", None
    mk = MovedKey(text, cribs, texts, table, misses, workers, log).run()
    found = mk.findings()
    letters = sum(length for _, _, _, length in mk.segs) // 2
    lines = [f"Running key from a text, with the letters moved: {what}.", "",
             f"{len(mk.segs) // 2} texts ({letters:,} letters, each forwards and backwards), {len(mk.srcs):,} arrangements "
             f"(the first moves nothing), 3 families, 2 alphabets, key before or after moving: {mk.tests:.3g} keys.",
             f"A key may get up to {mk.misses} of the {mk.known} known letters wrong, in case of typos in the texts.",
             f"Found: {len(found)} with {mk.least} or more right. Luck alone would give about {mk.luck():.2g}.", ""]
    for x in found[:30]:
        lines += ["  " + x.line(), "      plain " + x.text, "      key   " + x.key]
    text = "\n".join(lines).rstrip()
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return text
