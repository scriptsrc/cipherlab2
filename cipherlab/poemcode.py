"""SOE-style poem code with the K1-K3 plaintexts as the poems, then a repeating key.

In the Second World War, SOE agents memorised a poem. For each message they chose five of
its words, wrote them one after another, and numbered the letters alphabetically (repeated
letters left to right) to make a column key. The message went through a columnar
transposition with that key, and then through the same transposition again (Leo Marks,
Between Silk and Cyanide; Wikipedia, "Poem code").

Sanborn had his own poems: the K1-K3 plaintexts, as carved. This tries every choice of five
words from each, in the poem's order, as the key for:
  * the poem code itself: the same columnar transposition twice;
  * a single transposition, as early poem-code messages used;
each written in rows and read off by columns, or the reverse. A transposition alone can't
give K4 (the cribs need three E's and K4 has two), so a repeating key is applied before or
after, in all three families and both alphabets, at every testable key length, as in the
other transposition searches.
"""
import itertools
import math
import os
import threading
import time

import numpy as np

from . import lang as L
from .hunt import FAMS, LEAST, LONGEST, ORDERS, Finding, columnar_src, complete, setups, shared_letters
from .kernels import _columnar_dest, fast, periodic_after_moving

SPACE = "poem code"
CHOOSE = 5

# As carved, with Sanborn's spellings; K2 with its 2006 correction (LAYER TWO). The X's and the
# final Q are punctuation, not words. A test checks these against the solved plaintexts.
POEMS = {
    "K1": "BETWEEN SUBTLE SHADING AND THE ABSENCE OF LIGHT LIES THE NUANCE OF IQLUSION",
    "K2": "IT WAS TOTALLY INVISIBLE HOWS THAT POSSIBLE THEY USED THE EARTHS MAGNETIC FIELD X THE INFORMATION WAS "
          "GATHERED AND TRANSMITTED UNDERGRUUND TO AN UNKNOWN LOCATION X DOES LANGLEY KNOW ABOUT THIS THEY SHOULD "
          "ITS BURIED OUT THERE SOMEWHERE X WHO KNOWS THE EXACT LOCATION ONLY WW THIS WAS HIS LAST MESSAGE X "
          "THIRTY EIGHT DEGREES FIFTY SEVEN MINUTES SIX POINT FIVE SECONDS NORTH SEVENTY SEVEN DEGREES EIGHT "
          "MINUTES FORTY FOUR SECONDS WEST X LAYER TWO",
    "K3": "SLOWLY DESPARATLY SLOWLY THE REMAINS OF PASSAGE DEBRIS THAT ENCUMBERED THE LOWER PART OF THE DOORWAY "
          "WAS REMOVED WITH TREMBLING HANDS I MADE A TINY BREACH IN THE UPPER LEFT HAND CORNER AND THEN WIDENING "
          "THE HOLE A LITTLE I INSERTED THE CANDLE AND PEERED IN THE HOT AIR ESCAPING FROM THE CHAMBER CAUSED THE "
          "FLAME TO FLICKER BUT PRESENTLY DETAILS OF THE ROOM WITHIN EMERGED FROM THE MIST X CAN YOU SEE ANYTHING Q",
    # the Morse code on the copper plates by the sculpture, as carved
    "Morse": "VIRTUALLY INVISIBLE DIGETAL INTERPRETATIT SHADOW FORCES LUCID MEMORY T IS YOUR POSITION SOS RQ",
}


def words_of(poem):
    return [w for w in poem.split() if w not in ("X", "Q")]


@fast
def poem_batch(flat, starts, lens, combos, perms, n, ca, cp, cv, longest, least, inv, out_hits, out_code):
    """For each combo (row of word indices) and each perm (an order to write those words in), the
    key is the words joined; row b * len(perms) + p of out_*. Column 0 scores a single columnar
    transposition with it, column 1 the same transposition twice. Codes as in double_batch:
    order * 3 * (longest + 1) + fam * (longest + 1) + m."""
    m = len(cp)
    key = np.empty(n + 64, np.int64)
    order = np.empty(n + 64, np.int64)
    start = np.empty(n + 64, np.int64)
    d1 = np.empty(m, np.int64)
    d2 = np.empty(m, np.int64)
    slots = np.empty(m, np.int64)
    keys = np.empty(m, np.int64)
    counts = np.zeros((longest + 1, 26), np.int64)
    top = np.zeros(longest + 1, np.int64)
    best = np.empty((2, 3, longest + 1), np.int64)
    for bp in range(combos.shape[0] * perms.shape[0]):
        b, pi = bp // perms.shape[0], bp % perms.shape[0]
        w = 0
        for j in range(combos.shape[1]):
            wi = combos[b, perms[pi, j]]
            for k in range(lens[wi]):
                key[w] = flat[starts[wi] + k]
                w += 1
        if w < 2 or w >= n:
            out_hits[bp, 0] = out_hits[bp, 1] = -1
            continue
        r = 0  # stable argsort of the key letters: the poem code's numbering
        for letter in range(26):
            for j in range(w):
                if key[j] == letter:
                    order[r] = j
                    r += 1
        _columnar_dest(order[:w], n, cp, start[:w], d1, inv)
        _columnar_dest(order[:w], n, d1, start[:w], d2, inv)
        for v in range(2):
            best[:] = -1
            periodic_after_moving(d1 if v == 0 else d2, ca, cp, cv, longest, least, slots, keys, counts, top, best)
            h, code = -1, 0
            for o in range(2):
                for f in range(3):
                    for mm in range(1, longest + 1):
                        if best[o, f, mm] > h:
                            h, code = best[o, f, mm], o * 3 * (longest + 1) + f * (longest + 1) + mm
            out_hits[bp, v], out_code[bp, v] = h, code


class PoemCode:
    """Every choice of `choose` words from each poem, in the poem's order or (any_order) in every
    order, as the key. Finished parts are listed in done_file, so a long run resumes."""

    def __init__(self, text, cribs, poems=None, workers=None, log=print, choose=(CHOOSE,), any_order=False,
                 done_file=None):
        self.text, self.log = text, log
        self.n = len(L.letters(text))
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.sts = setups(text, cribs)
        self.poems = {k: words_of(v) for k, v in (poems or POEMS).items()}
        self.choose = tuple(choose)
        self.any_order = any_order
        self.done_file = done_file
        self.done = set(open(done_file, encoding="utf-8").read().split("\n")) if done_file and os.path.exists(done_file) else set()
        self.keys = 0
        self.best = {}  # (alphabet, variant) -> Finding
        self.found = []
        self.luck = 0
        self.progress = {}

    def _orders(self, k):
        return math.factorial(k) if self.any_order else 1

    def total(self):
        return sum(math.comb(len(ws), k) * self._orders(k) for ws in self.poems.values() for k in self.choose)

    def tried(self):
        """Each key: 2 variants x 2 directions x 2 alphabets x 2 orders x 3 families x every key length."""
        return float(max(self.keys, self.total(), 1) * 2 * 2 * 2 * 6 * LONGEST)

    def _finding(self, st, poem, ws, words, variant, inv, code, hits):
        o, rest = divmod(code, 3 * (LONGEST + 1))
        f, m = divmod(rest, LONGEST + 1)
        key = "".join(ws[i] for i in words)
        s1 = columnar_src(np.argsort(L.letters(key), kind="stable"), self.n, inv)
        src = s1 if variant == 0 else s1[s1]
        name = (f"{poem} words {' '.join(ws[i] for i in words)} ({len(key)} columns), "
                f"{'once' if variant == 0 else 'twice (the poem code)'}"
                f"{', written in columns' if inv else ''}; {FAMS[f]} key of length {m}, {ORDERS[o]}, {st.aname}")
        fi = Finding(SPACE, name, hits, len(st.cp), shared_letters(st, src, o, m), self.tried(),
                     params={"poem": poem, "words": [ws[i] for i in words], "variant": variant, "inv": inv,
                             "order": o, "fam": f, "period": m, "alphabet": st.alphabet})
        if fi.full:
            fi.text, kk = complete(st, src, o, f, m)
            fi.model += f" ({kk})"
        return fi

    def _mark(self, label):
        self.done.add(label)
        if self.done_file:
            with open(self.done_file, "a", encoding="utf-8") as fh:
                fh.write(label + "\n")

    def run(self, deadline=float("inf"), on_progress=None):
        total, t0, keys0 = self.total(), time.time(), 0
        for k in self.choose:
            perms = np.array(list(itertools.permutations(range(k))) if self.any_order else [tuple(range(k))], np.int64)
            for poem, ws in self.poems.items():
                if len(ws) < k:
                    continue
                letters = [L.letters(w).astype(np.int64) for w in ws]
                flat = np.concatenate(letters)
                lens = np.array([len(x) for x in letters], np.int64)
                starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
                for first in range(len(ws) - k + 1):
                    label = f"{poem}|{k}|{'any' if self.any_order else 'poem'}|{first}"
                    size = math.comb(len(ws) - first - 1, k - 1) * len(perms)
                    if label in self.done:
                        self.keys += size
                        keys0 += size
                        continue
                    if time.time() > deadline:
                        return
                    rest = itertools.combinations(range(first + 1, len(ws)), k - 1)
                    while True:  # batches of combos, so any-order runs stay within memory
                        block = list(itertools.islice(rest, max(1, 2_000_000 // len(perms))))
                        if not block:
                            break
                        combos = np.concatenate([np.full((len(block), 1), first, np.int64),
                                                 np.array(block, np.int64).reshape(len(block), k - 1)], 1)
                        self._batch(poem, ws, flat, starts, lens, combos, perms)
                        self.keys += len(combos) * len(perms)
                    self._mark(label)
                    rate = (self.keys - keys0) / max(time.time() - t0, 1e-9)
                    top = max((f.hits for f in self.best.values()), default=0)
                    self.progress["poem code"] = (
                        f"{self.keys:,}/{total:,} keys ({', '.join(map(str, self.choose))} words, "
                        f"{'any order' if self.any_order else 'poem order'}), now {poem} {k} words, "
                        f"best {top}/{len(self.sts[0].cp)}, about {(total - self.keys) / max(rate, 1e-9) / 3600:.1f} h left")
                    if on_progress:
                        on_progress(self)
        for f in self.found + list(self.best.values()):
            f.tried = self.tried()

    def _batch(self, poem, ws, flat, starts, lens, combos, perms):
        rows = len(combos) * len(perms)
        hits = np.empty((rows, 2), np.int64)
        code = np.empty((rows, 2), np.int64)
        for st in self.sts:
            for inv in (False, True):
                chunks = [c for c in np.array_split(np.arange(len(combos)), self.workers) if len(c)]
                P = len(perms)
                threads = [threading.Thread(target=poem_batch, args=(
                    flat, starts, lens, combos[c[0]:c[-1] + 1], perms, self.n, st.ca, st.cp, st.cv, LONGEST, LEAST, inv,
                    hits[c[0] * P:(c[-1] + 1) * P], code[c[0] * P:(c[-1] + 1) * P])) for c in chunks]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                for v in range(2):
                    b = int(hits[:, v].argmax())
                    key = (st.aname, v)
                    if key not in self.best or hits[b, v] > self.best[key].hits:
                        words = combos[b // P][perms[b % P]]
                        self.best[key] = self._finding(st, poem, ws, words, v, inv, int(code[b, v]), int(hits[b, v]))
                    for j in np.nonzero(hits[:, v] == len(st.cp))[0]:
                        words = combos[j // P][perms[j % P]]
                        f = self._finding(st, poem, ws, words, v, inv, int(code[j, v]), len(st.cp))
                        if f.chance < 1:
                            self.found.append(f)
                        else:
                            self.luck += 1

    def summary(self):
        lines = [f"Poem code: {', '.join(map(str, self.choose))} words from {', '.join(self.poems)} as the column key, "
                 f"{'in any order' if self.any_order else 'in the poem order'}, once or twice, then a repeating key.",
                 f"Keys tried: {self.keys:,} of {self.total():,}", f"Full matches unlikely to be luck: {len(self.found)}"]
        for f in self.found[:20]:
            lines += ["  " + f.line(), "      " + f.text]
        lines += [f"Full matches luck explains: {self.luck:,}", "", "Best of each:"]
        lines += ["  " + f.line() for f in self.best.values()]
        if self.progress:
            lines += ["", "Progress: " + self.progress.get("poem code", "")]
        return "\n".join(lines)


def search(text, cribs, workers=None):
    pc = PoemCode(text, cribs, workers=workers)
    pc.run()
    return pc.found + [f for f in pc.best.values() if not f.full]


def report(text, cribs, log=print, choose=(CHOOSE,), any_order=False, out=None, hours=None):
    """Run the search; with out, keep summary.txt and a resume list there, updated as it goes."""
    from pathlib import Path

    done = None
    if out:
        Path(out).mkdir(parents=True, exist_ok=True)
        done = str(Path(out) / "poem-done.txt")
    pc = PoemCode(text, cribs, log=log, choose=choose, any_order=any_order, done_file=done)
    log(f"Poem code: {pc.total():,} keys")

    def progress(p):
        log(p.progress["poem code"])
        if out:
            (Path(out) / "summary.txt").write_text(p.summary() + "\n", encoding="utf-8")

    pc.run(time.time() + 3600 * hours if hours else float("inf"), on_progress=progress)
    if out:
        (Path(out) / "summary.txt").write_text(pc.summary() + "\nFinished.\n", encoding="utf-8")
    return pc.summary()
