"""Every keyword as the Quagmire alphabet, combined with a transposition: full matches only.

mixed.py scores every key against all the known letters, so it can report near misses. A search
that only wants keys fitting every known letter can skip nearly all of that work:

  * two known letters that share a key slot must need the same key letter, and only about 1 wrong
    key in 26 passes even the first such check. So the arrangements are indexed by their first
    check, and each alphabet looks up the few groups that pass, instead of reading every one;
  * a key that fits at some length fits at its multiples, so only the longest are looked up.

That makes the whole keyword list (737,000 words, five Quagmires each) practical over K3's turned
grids and rail fences (22,188 arrangements) and over keyword columns (1.77 million).

Words that give the same mixed alphabet are tried once. With an output folder, each finished
batch of words is a line in sweep.jsonl, so an interrupted run resumes.
"""
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import cribs as X, kernels as K, lang as L, mixed as MX, themes as T
from .ciphers import keyed_alphabet
from .double import KRYPTOS_WORDS
from .hunt import LEAST, LONGEST

BATCH = 600  # words between progress lines and saved steps


def distinct(words):
    """The first word giving each mixed alphabet, in order."""
    out = {}
    for w in words:
        w = "".join(ch for ch in w.upper() if "A" <= ch <= "Z")
        if len(w) >= 3:
            out.setdefault(keyed_alphabet(w), w)
    return list(out.values())


def all_words():
    """Kryptos and theme words first, then both keyword lists."""
    return distinct(KRYPTOS_WORDS + list(T.words()) + L.keywords() + L.keywords_extra())


def reads(text, cribs):
    """How English the text reads (0 random, 1 typical), leaving out unknown letters and the cribs,
    which read as English in any full match."""
    known = X.letters_at(cribs)
    lo, hi = L.REF["en"]
    got = [L.quad_mean(L.letters(text[i : i + 4]), "en") for i in range(len(text) - 3)
           if "?" not in text[i : i + 4] and not all(j in known for j in range(i, i + 4))]
    return (float(np.mean(got)) - lo) / (hi - lo) if got else None


class Sweep:
    def __init__(self, text, cribs, words=None, workers=None, log=print, out=None, least=LEAST, table=None, space=MX.GRID_SPACE):
        """table and space are as for Mixed; by default, the turned grids and rail fences."""
        self.words = distinct(words) if words is not None else all_words()
        self.mx = MX.Mixed(text, cribs, workers, log, alphabet_words=self.words, table=table or MX.grid_table(len(L.letters(text))),
                           space=space)
        self.cribs, self.log, self.least = cribs, log, least
        rows = len(self.mx.srcs)
        self.count = K.slot_counts(self.mx.srcs, self.mx.cp, LONGEST)
        shapes = np.bincount(self.count[:-1, 1:].ravel(), minlength=len(self.mx.cp)) + \
            rows * np.bincount(self.count[-1, 1:], minlength=len(self.mx.cp))
        shapes[:least] = 0  # too few letters share a slot to test
        self.tests = 2 * int(shapes.sum())  # key shapes tested for one pair of alphabets, in 2 families
        self.luck = 2 * float(shapes @ 26.0 ** -np.arange(len(shapes)))  # full matches luck gives one pair
        with ThreadPoolExecutor(min(4, self.mx.workers)) as pool:  # each needs room to sort
            self.index = [i for i in pool.map(self._index, [(o, m) for o in range(2) for m in range(1, LONGEST + 1)]) if i]
        self.done = 0  # words
        self.tabs = 0  # alphabet pairs
        self.hits = []  # (word, pair, arrangement, order, family, key length)
        self.out = Path(out) if out else None
        self.started = 0
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            self._resume()

    def _index(self, shape):
        order, m = shape
        first, rest, which = K.slot_index(self.mx.srcs, self.mx.cp, self.mx.c, self.count, order, m, self.least)
        if not len(first):
            return None
        by = np.argsort(first, kind="stable")
        groups, starts = np.unique(first[by], return_index=True)
        return order, m, groups, np.append(starts, len(first)), rest[by], which[by]

    def _signature(self):
        parts = [self.words, self.mx.text, str(X.letters_at(self.cribs)), self.least, LONGEST]
        return hashlib.sha256(json.dumps(parts).encode() + self.mx.srcs.tobytes()).hexdigest()[:16]

    def _resume(self):
        self.file = self.out / "sweep.jsonl"
        lines = self.file.read_text(encoding="utf-8").splitlines() if self.file.exists() else []
        if not lines:
            self.file.write_text(json.dumps({"search": self._signature()}) + "\n", encoding="utf-8")
            return
        if json.loads(lines[0]).get("search") != self._signature():
            raise ValueError(f"{self.file} belongs to a different search. Choose another --out folder.")
        good = lines[:1]
        for line in lines[1:]:
            try:
                step = json.loads(line)
            except ValueError:  # cut off when the last run was stopped
                break
            good.append(line)
            self.done, self.tabs = step["done"], step["tabs"]
            self.hits += [tuple(h) for h in step["hits"]]
        self.file.write_text("\n".join(good) + "\n", encoding="utf-8")

    def _tables(self, word):
        return [(p, c, lab, *MX._alpha_pos(p), *MX._alpha_pos(c)) for p, c, lab in MX.quagmire_pairs(word)]

    def _word(self, word):
        mx, tabs = self.mx, self._tables(word)
        cpos = np.array([t[6] for t in tabs], np.int64)
        cv = np.array([t[4][mx.plain] for t in tabs], np.int64)
        room = 1000
        while True:
            out = np.empty((room, 5), np.int64)
            n = 0
            for order, m, groups, starts, rest, which in self.index:
                n = K.index_full(mx.srcs, mx.cp, mx.c, self.count, order, m, self.least, groups, starts, rest, which, cpos, cv, out, n)
            if n <= room:
                return len(tabs), [(word, *h) for h in sorted(set(map(tuple, out[:n].tolist())))]
            room = n

    def run(self, batches=None):
        """Every word not yet done, or only the next few batches."""
        self.started, first = time.time(), self.done
        with ThreadPoolExecutor(self.mx.workers) as pool:
            while self.done < len(self.words) and batches != 0:
                res = list(pool.map(self._word, self.words[self.done : self.done + BATCH]))
                new = [h for _, hs in res for h in hs]
                self.hits += new
                self.done += len(res)
                self.tabs += sum(n for n, _ in res)
                if self.out:
                    with open(self.file, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({"done": self.done, "tabs": self.tabs, "hits": new}) + "\n")
                left = (time.time() - self.started) / (self.done - first) * (len(self.words) - self.done)
                self.log(f"{self.done:,}/{len(self.words):,} alphabets, {len(self.hits)} full matches, about {left / 60:.0f} min left")
                batches = None if batches is None else batches - 1
        return self

    def findings(self):
        """Each full match, decrypted, with what luck alone would give."""
        mx, found = self.mx, []
        for word, q, row, order, fam, m in self.hits:
            tab = self._tables(word)[q]
            ca, cv = tab[6][mx.c], tab[4][mx.plain]
            src = mx.srcs[row].astype(np.int64)
            f = mx._quag_model(tab, row, (order * 3 + fam) * (LONGEST + 1) + m, len(mx.cp))
            f.tried = float(self.tests * self.tabs)
            f.text = mx._quag_text(src, order, fam, m, ca, cv, tab[3])
            f.fit = reads(f.text, self.cribs)
            found.append(f)
        return sorted(found, key=lambda f: f.chance)


def keyword_table(n):
    """Every keyword columnar arrangement, standard and Myszkowski, written in rows or columns."""
    return *MX.build_table(L.keywords() + L.keywords_extra(), n), MX._keyword_name


def report(text, cribs, words=None, workers=None, log=print, out=None, columns=False):
    """The whole search as text: over keyword columns, or over turned grids and rail fences."""
    if columns:
        log("Building the keyword arrangements (about a minute)")
        what, table, space = "Keyword columns", keyword_table(len(L.letters(text))), MX.SPACE
    else:
        what, table, space = "Turned grids and rail fences", None, MX.GRID_SPACE
    sw = Sweep(text, cribs, words, workers, log, out, table=table, space=space).run()
    found = sorted(sw.findings(), key=lambda f: -(f.fit if f.fit is not None else -9))
    lines = [f"{what} with a Quagmire, every keyword as the alphabet (full matches only).", "",
             f"{sw.done:,} distinct alphabets, {len(sw.mx.srcs):,} arrangements, {sw.tests * sw.tabs:.3g} tests.",
             f"Full matches: {len(found)}. Luck alone would give about {sw.luck * sw.tabs:.2g}.",
             f"Unlikely to be luck on their own: {sum(f.chance < 1 for f in found)}.",
             f"Reading as English away from the clues (0.5 or more): {sum((f.fit or 0) >= 0.5 for f in found)}.", ""]
    if found:
        lines += ["Full matches, best reading first:" if len(found) <= 50 else "The 50 full matches that read best:"]
    for f in found[:50]:
        lines += ["  " + f.line(), "      " + f.text]
    text = "\n".join(lines).rstrip()
    if sw.out:
        (sw.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return text
