"""Chaocipher (John F. Byrne, 1918; method published by Moshe Rubin, 2010), tested against the cribs.

Two alphabets: the left one for ciphertext, the right one for plaintext. Each letter is
enciphered by reading across from the right alphabet to the left, and then both alphabets
are permuted in a fixed way that depends on that letter. No key letter ever repeats in a
pattern, which fits K4: its key letters at the 24 crib positions show no period at all.

The only key is the pair of starting alphabets: 26! each, far too many to try. Two searches:

  * Keyword alphabets, exactly: each starting alphabet a keyword alphabet. Every word in the
    lists is paired with each priority word (the alphabet in order, KRYPTOS and the other
    Kryptos words, the Berlin Wall and Moscow keywords), both ways round, and with itself.
    About 200 million pairs; a pair that fits all 24 crib letters can't be luck.
  * Guided search over any starting alphabets: simulated annealing that swaps letters in either
    alphabet, rewarding crib letters and English-looking text. Chaocipher hides its structure
    well, so this can only find an answer by being lucky enough to start near it; it runs as
    long as it is given. A true answer would match all 24 crib letters and read as English
    everywhere else, not just at the cribs.
"""
import os
import threading
import time

import numpy as np

from . import ciphers as C, cribs as X, kernels as K, lang as L
from .hunt import Finding

SPACE = "Chaocipher"
ENGLISH = 0.6  # 'reads as English' a guided-search answer must pass: 0 is random text, 1 typical English
WEIGHT = 0.6  # annealing reward per crib letter, against a quadgram score that moves by ~0.1 per step


def alphabet(word):
    return np.array([ord(ch) - 65 for ch in C.keyed_alphabet(word)], np.int64)


def decrypt(text, left, right):
    c = L.letters(text).astype(np.int64)
    out = np.empty(len(c), np.int64)
    K.chao_decrypt(np.asarray(left, np.int64), np.asarray(right, np.int64), c, len(c), out)
    return L.to_text(out)


def encrypt(text, left, right):
    """Reference encryption, for tests: the same permutations, driven by the plaintext."""
    L_, R_ = [int(x) for x in left], [int(x) for x in right]
    out = []
    for ch in L.letters(text).tolist():
        i = R_.index(ch)
        out.append(L_[i])
        L_ = L_[i:] + L_[:i]
        L_ = [L_[0]] + L_[2:14] + [L_[1]] + L_[14:]
        R_ = R_[i + 1:] + R_[:i + 1]
        R_ = R_[:2] + R_[3:14] + [R_[2]] + R_[14:]
    return L.to_text(np.array(out))


def priority_words():
    from . import double, themes
    return list(dict.fromkeys(["", *double.KRYPTOS_WORDS, *themes.words()]))


class Chao:
    """Both searches, with progress for the Hunt tab and a resume list of finished priority words."""

    def __init__(self, text, cribs, workers=None, log=print, done_file=None, words=None):
        self.text, self.cribs, self.log = text, cribs, log
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.c = L.letters(text).astype(np.int64)
        known = X.letters_at(cribs)
        self.cpos = np.array(sorted(known), np.int64)
        self.cplain = np.array([known[p] for p in self.cpos], np.int64)
        self.words = words if words is not None else list(dict.fromkeys(
            w for w in L.keywords() + L.keywords_extra() if 3 <= len(w)))
        self.firsts = priority_words()
        self.names = list(dict.fromkeys(self.firsts + self.words))
        self.index = {w: i for i, w in enumerate(self.names)}
        self.alphas = np.stack([alphabet(w) for w in self.names])
        self.done_file = done_file
        self.done = set(open(done_file, encoding="utf-8").read().split("\n")) if done_file and os.path.exists(done_file) else set()
        self.pairs_tried = 0
        self.best = None  # best keyword pair
        self.found = []
        self.anneal_best = None
        self.restarts = 0
        self.progress = {}

    def n_known(self):
        return len(self.cpos)

    def name(self, i):
        return self.names[i] or "the alphabet in order"

    def _scan(self, pairs):
        hits = np.empty(len(pairs), np.int64)
        chunks = [ch for ch in np.array_split(np.arange(len(pairs)), self.workers) if len(ch)]
        threads = [threading.Thread(target=K.chao_pairs, args=(self.alphas, pairs[ch], self.c, self.cpos, self.cplain,
                                                               hits[ch[0]:ch[-1] + 1])) for ch in chunks]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.pairs_tried += len(pairs)
        return hits

    def _keep(self, pairs, hits):
        for j in np.nonzero(hits == self.n_known())[0]:
            self.found.append(self._finding(int(pairs[j, 0]), int(pairs[j, 1]), int(hits[j])))
        j = int(hits.argmax())
        if self.best is None or hits[j] > self.best.hits:
            self.best = self._finding(int(pairs[j, 0]), int(pairs[j, 1]), int(hits[j]))

    def _finding(self, li, ri, h):
        f = Finding(SPACE, f"keyword alphabets: left (cipher) {self.name(li)}, right (plain) {self.name(ri)}",
                    h, self.n_known(), self.n_known(), 0.0, params={"left": self.names[li], "right": self.names[ri]})
        if f.full:
            f.text = decrypt(self.text, self.alphas[li], self.alphas[ri])
            f.fit = L.fit(L.letters(f.text), "en")
        return f

    def _mark(self, label):
        self.done.add(label)
        if self.done_file:
            with open(self.done_file, "a", encoding="utf-8") as fh:
                fh.write(label + "\n")

    def tried(self):
        """Keyword pairs in the whole planned search (an upper bound until it finishes)."""
        n = len(self.names)
        return float(max(self.pairs_tried, n + 2 * len(self.firsts) * n))

    def keywords(self, deadline=float("inf"), on_progress=None):
        """Every word with itself, then each priority word against every word, both ways round."""
        n = len(self.names)
        allw = np.arange(n)
        if "same" not in self.done:
            pairs = np.stack([allw, allw], 1)
            self._keep(pairs, self._scan(pairs))
            self._mark("same")
        todo = [w for w in self.firsts if f"first|{w}" not in self.done]
        t0, done0 = time.time(), len(self.firsts) - len(todo)
        for k, w in enumerate(todo):
            if time.time() > deadline:
                break
            i = self.index[w]
            pairs = np.concatenate([np.stack([np.full(n, i), allw], 1), np.stack([allw, np.full(n, i)], 1)])
            self._keep(pairs, self._scan(pairs))
            self._mark(f"first|{w}")
            rate = (time.time() - t0) / (k + 1)
            self.progress["Chaocipher, keyword alphabets"] = (
                f"{done0 + k + 1:,}/{len(self.firsts):,} priority words, best {self.best.hits}/{self.n_known()}, "
                f"{rate:.0f} s per word, about {(len(todo) - k - 1) * rate / 60:.0f} min to finish")
            if on_progress:
                on_progress(self)
        for f in self.found + ([self.best] if self.best else []):
            f.tried = self.tried()

    def anneal(self, deadline, steps=200_000, on_progress=None, seed=None):
        """Annealing restarts on every worker until the deadline."""
        q = L.QUAD["en"]
        lock = threading.Lock()
        rng = np.random.default_rng(seed)
        seeds = iter(rng.integers(0, 2**31, size=10**7).tolist())

        def worker():
            while time.time() < deadline:
                with lock:
                    s = next(seeds)
                K.seed(s)
                r = np.random.default_rng(s)
                left, right = r.permutation(26).astype(np.int64), r.permutation(26).astype(np.int64)
                val, h = K.chao_anneal(self.c, self.cpos, self.cplain, q, left, right, steps, 1.0, WEIGHT)
                with lock:
                    self.restarts += 1
                    b = self.anneal_best
                    if b is None or (h, val) > (b.hits, b.params["value"]):
                        text = decrypt(self.text, left, right)
                        fit = L.fit(L.letters(text), "en")
                        # The search bends both alphabets towards the cribs, so crib letters alone prove
                        # nothing (90 seconds on K4 reaches 17/24 with gibberish elsewhere). Only a full
                        # match that also reads as English counts as evidence.
                        f = Finding(SPACE, "guided search over any starting alphabets: left (cipher) "
                                           f"{L.to_text(left)}, right (plain) {L.to_text(right)}",
                                    int(h), self.n_known(), self.n_known() if fit > ENGLISH else 0,
                                    float(self.restarts), text=text,
                                    params={"left": L.to_text(left), "right": L.to_text(right), "value": float(val)},
                                    fit=fit)
                        if f.full and fit > ENGLISH:
                            self.found.append(f)
                        self.anneal_best = f
                    self.progress["Chaocipher, guided search"] = (
                        f"{self.restarts:,} restarts, best {self.anneal_best.hits}/{self.n_known()} crib letters, "
                        f"reads as English {self.anneal_best.fit:.2f}")
                if on_progress:
                    on_progress(self)

        threads = [threading.Thread(target=worker) for _ in range(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()


def search(text, cribs, words=None, workers=None):
    """The exact keyword search only (minutes); the guided search runs in the hunt."""
    ch = Chao(text, cribs, workers, words=words)
    ch.keywords()
    return ch.found + ([ch.best] if ch.best else [])


def report(text, cribs, minutes=0.0, log=print):
    ch = Chao(text, cribs, log=log)
    log(f"Chaocipher: {len(ch.names):,} keyword alphabets, {len(ch.firsts)} priority words")
    ch.keywords(on_progress=lambda c: log(c.progress.get("Chaocipher, keyword alphabets", "")))
    lines = ["Chaocipher, keyword alphabets: every word with itself, and each priority word against every word.",
             f"Pairs tried: {ch.pairs_tried:,}", f"Full matches: {len(ch.found)}"]
    for f in ch.found[:20]:
        lines += ["  " + f.line(), "      " + f.text]
    if ch.best:
        from .solvers import luck_count
        lines += ["Best: " + ch.best.line(),
                  f"Random pairs expected to do as well by luck: {luck_count(ch.pairs_tried, ch.n_known(), ch.best.hits):.3g}"]
    if minutes:
        ch.anneal(time.time() + 60 * minutes)
        b = ch.anneal_best
        lines += ["", f"Guided search, {minutes:g} min, {ch.restarts:,} restarts: " + b.line(), "      " + b.text]
    return "\n".join(lines)
