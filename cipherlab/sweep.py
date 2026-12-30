"""Every keyword as the Quagmire alphabet, over K3's turned grids and rail fences: full matches only.

mixed.py scores every key against all the known letters, so it can report near misses. Nearly
every wrong key already fails at the first two letters that share a key slot, so a search that
only wants keys fitting every known letter can stop there. That makes the whole keyword list
(737,000 words, five Quagmires each, 22,188 arrangements) a matter of minutes instead of days.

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

BATCH = 1500  # words between progress lines and saved steps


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
    def __init__(self, text, cribs, words=None, workers=None, log=print, out=None, least=LEAST):
        self.words = distinct(words) if words is not None else all_words()
        self.mx = MX.Mixed(text, cribs, workers, log, alphabet_words=self.words, table=MX.grid_table(len(L.letters(text))),
                           space=MX.GRID_SPACE)
        self.cribs, self.log, self.least = cribs, log, least
        self.pairs, self.count = K.slot_pairs(self.mx.srcs, self.mx.cp, LONGEST)
        rows = len(self.mx.srcs)
        shared = np.concatenate([np.repeat(self.count[-1:], rows, 0), self.count[:-1]]).astype(float)
        shared = shared[:, 1:][shared[:, 1:] >= least]
        self.tests = 2 * len(shared)  # keys' shapes tested for one pair of alphabets: 2 families each
        self.luck = 2 * float((26.0 ** -shared).sum())  # full matches luck gives one pair of alphabets
        self.done = 0  # words
        self.tabs = 0  # alphabet pairs
        self.hits = []  # (word, pair, arrangement, order, family, key length)
        self.out = Path(out) if out else None
        self.started = 0
        if self.out:
            self.out.mkdir(parents=True, exist_ok=True)
            self._resume()

    def _signature(self):
        parts = [self.words, self.mx.text, str(X.letters_at(self.cribs)), self.least, LONGEST, self.mx.srcs.shape[0]]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]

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
        ca = np.array([t[6][mx.c] for t in tabs], np.int64)
        cv = np.array([t[4][mx.plain] for t in tabs], np.int64)
        room = 1000
        while True:
            out = np.empty((room, 5), np.int64)
            n = K.tq_full(mx.srcs, mx.cp, ca, cv, self.pairs, self.count, self.least, out)
            if n <= room:
                return len(tabs), [(word, *h) for h in out[:n].tolist()]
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


def report(text, cribs, words=None, workers=None, log=print, out=None):
    sw = Sweep(text, cribs, words, workers, log, out).run()
    found = sw.findings()
    strong = [f for f in found if f.chance < 1]
    lines = ["Turned grids and rail fences with a Quagmire, every keyword as the alphabet (full matches only).", "",
             f"{sw.done:,} distinct alphabets, {len(sw.mx.srcs):,} arrangements, {sw.tests * sw.tabs:.3g} tests.",
             f"Full matches: {len(found)}. Luck alone would give about {sw.luck * sw.tabs:.2g}.",
             f"Unlikely to be luck on their own: {len(strong)}.", ""]
    for f in found[:50]:
        lines += ["  " + f.line(), "      " + f.text]
    text = "\n".join(lines).rstrip()
    if sw.out:
        (sw.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    return text
