"""Double columnar transposition keyed by words, then a repeating key, tested exactly.

Two columnar transpositions in a row was the standard hand cipher of the Cold War. Each
column order comes from a keyword (standard or Myszkowski, written in rows or in columns),
then a repeating key is applied before or after, in any family and either alphabet.

Every pair from the whole keyword list is far too many, so the search goes in two stages:
  1. the commonest words paired with each other (COMMON of them, both ways round);
  2. first keys in priority order (Kryptos and theme words, then the commonest words, then
     the rest) against every arrangement from the whole list as the second key, until time
     runs out.
Only where the 24 known letters land is computed, so each pair costs microseconds. Finished
first keys are listed in double-done.txt, so an interrupted run resumes.
"""
import os
import threading
import time

import numpy as np

from . import kernels as K, lang as L, themes as T
from .hunt import FAMS, LEAST, LONGEST, ORDERS, Finding, complete, score_src, setups, shared_letters
from .kwcolumnar import arrangements

SPACE = "double columnar"
COMMON = 10000
KRYPTOS_WORDS = ["KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "LUCID", "MEMORY", "INVISIBLE", "UNDERGROUND",
                 "LANGLEY", "SANBORN", "SCHEIDT", "BERLIN", "CLOCK", "EAST", "NORTHEAST", "EASTNORTHEAST",
                 "BERLINCLOCK", "EGYPT", "CARTER", "TUTANKHAMUN", "LAYERTWO", "IQLUSION", "DESPARATLY",
                 "ILLUSION", "NUANCE", "MAGNETIC", "LODESTONE", "VIRTUALLY", "SLOWLY", "DESPERATELY", "CANDLE"]


def _table(arr, n):
    """Second-key arrangements as an int8 table (positions are under 128), plus their inverses."""
    t = np.empty((len(arr), n), np.int8)
    for i, (_, _, src) in enumerate(arr):
        t[i] = src
    inv = np.argsort(t, axis=1).astype(np.int8)
    return t, inv


class Double:
    def __init__(self, text, cribs, workers=None, log=print, done_file=None):
        self.text, self.cribs, self.log = text, cribs, log
        self.n = len(L.letters(text))
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.sts = setups(text, cribs)
        self.done_file = done_file
        self.done = set(done_file.read_text(encoding="utf-8").split("\n")) if done_file and done_file.exists() else set()
        words = L.keywords() + L.keywords_extra()
        self.all = arrangements(words, self.n)
        self.common = arrangements(L.keywords()[:COMMON], self.n)
        firsts = KRYPTOS_WORDS + list(T.words()) + words
        self.firsts = arrangements(firsts, self.n)
        self.table = {"all": _table(self.all, self.n), "common": _table(self.common, self.n)}
        self.best = {}  # alphabet -> Finding
        self.found = []
        self.pairs = 0
        self.luck = 0  # full matches luck explains, counted but not kept
        self.progress = {}

    def tried(self):
        """Models tried so far, but never fewer than stage 1's, so an early match isn't judged too kindly.
        Each pair is tried with the key before or after, in 3 families, at every key length."""
        floor = len(self.sts) * 4 * len(self.common) ** 2
        return float(max(self.pairs, floor, 1) * 6 * LONGEST)

    def _first(self, item, which, stage):
        """One first key against every second key in a table; both directions for each."""
        w, kind, src0 = item
        second, second_inv = self.table[which]
        hits = np.empty(len(second), np.int64)
        code = np.empty(len(second), np.int64)
        for st in self.sts:
            for inv1 in (False, True):
                src1 = np.argsort(src0) if inv1 else src0
                mid = src1[st.cp].astype(np.int64)
                for inv2, tab in ((False, second), (True, second_inv)):
                    chunks = np.array_split(np.arange(len(tab)), self.workers)
                    threads = [threading.Thread(target=K.double_batch, args=(
                        mid, tab[c[0]:c[-1] + 1], st.ca, st.cp, st.cv, LONGEST, LEAST,
                        hits[c[0]:c[-1] + 1], code[c[0]:c[-1] + 1])) for c in chunks if len(c)]
                    for t in threads:
                        t.start()
                    for t in threads:
                        t.join()
                    self.pairs += len(tab)
                    b = int(hits.argmax())
                    old = self.best.get(st.aname)
                    if old is None or hits[b] > old.hits:
                        self.best[st.aname] = self._finding(st, (w, kind, inv1, src1), self._second(which, b, inv2),
                                                            int(code[b]), int(hits[b]))
                    for j in np.nonzero(hits == len(st.cp))[0]:
                        sec = self._second(which, int(j), inv2)
                        o, rest = divmod(int(code[j]), 3 * (LONGEST + 1))
                        shared = shared_letters(st, sec[3][src1], o, rest % (LONGEST + 1))
                        if self.tried() * 10 * 26.0 ** -shared < 1:  # could beat luck: keep and decrypt
                            self.found.append(self._finding(st, (w, kind, inv1, src1), sec, int(code[j]), len(st.cp)))
                        else:
                            self.luck += 1

    def _second(self, which, b, inv):
        w, kind, src = (self.all if which == "all" else self.common)[b]
        return w, kind, inv, (np.argsort(src) if inv else src)

    def _finding(self, st, first, second, code, hits):
        o, rest = divmod(code, 3 * (LONGEST + 1))
        f, m = divmod(rest, LONGEST + 1)
        w1, k1, i1, s1 = first
        w2, k2, i2, s2 = second
        src = s2[s1]  # plaintext i -> after both transpositions
        name = (f"{k1} {w1}{' (written in columns)' if i1 else ''}, then {k2} {w2}"
                f"{' (written in columns)' if i2 else ''}; {FAMS[f]} key of length {m}, {ORDERS[o]}, {st.aname}")
        fi = Finding(SPACE, name, hits, len(st.cp), shared_letters(st, src, o, m), 0.0,
                     params={"first": w1, "first_kind": k1, "first_inv": i1, "second": w2, "second_kind": k2,
                             "second_inv": i2, "order": o, "fam": f, "period": m, "alphabet": st.alphabet})
        if fi.full:
            fi.text, key = complete(st, src, o, f, m)
            fi.model += f" ({key})"
        return fi

    def _mark(self, label):
        self.done.add(label)
        if self.done_file:
            with open(self.done_file, "a", encoding="utf-8") as fh:
                fh.write(label + "\n")

    def run(self, deadline, on_progress=None):
        """Stage 1, then stage 2 until the deadline. Returns findings, with luck counted over every pair tried."""
        stages = [("common pairs", "common", self.common), ("priority first keys against every word", "all", self.firsts)]
        for stage, which, firsts in stages:
            todo = [x for x in firsts if f"{stage}|{x[0]}|{x[1]}" not in self.done]
            t0, done0 = time.time(), len(firsts) - len(todo)
            for k, item in enumerate(todo):
                if time.time() > deadline:
                    break
                self._first(item, which, stage)
                self._mark(f"{stage}|{item[0]}|{item[1]}")
                if on_progress and (k % 10 == 0 or k == len(todo) - 1):
                    rate = (time.time() - t0) / (k + 1)
                    left = (len(todo) - k - 1) * rate
                    best = max((f.hits for f in self.best.values()), default=0)
                    remaining = deadline - time.time()
                    if left > remaining:  # stage 2 lists every word; only the first of them fit in a run
                        ahead = f"about {int(remaining / rate):,} more first keys before the run's time is up"
                    else:
                        ahead = f"about {left / 3600:.1f} h to finish this stage"
                    self.progress[f"double columnar, {stage}"] = (
                        f"{done0 + k + 1:,}/{len(firsts):,} first keys, best {best}/{len(self.sts[0].cp)}, "
                        f"{rate:.1f} s per key, {ahead}")
                    on_progress(self)
            if time.time() > deadline:
                break
        for f in self.found + list(self.best.values()):
            f.tried = self.tried()
        return self.found + [f for f in self.best.values() if not f.full]
