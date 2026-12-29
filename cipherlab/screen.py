"""A statistics screen of the text between layers, alongside the crib tests.

The crib tests only recognise second layers someone has written a check for. This screen asks a
looser question of every keyword arrangement (the 1.77 million from kwcolumnar.py), assuming the
letters were moved last: undo the move, and does the text in between look like the output of a
simpler cipher?

A transposition never changes letter counts, so only statistics that depend on position can
change, and the screen measures two:

  * period signal: same-letter pairs within the columns of every period from 2 to MAXP. A
    repeating key underneath makes each column one alphabet, so the right period has far more
    matching pairs than chance. Reported as the strongest period's z-score;
  * pair signal: how often adjacent letter pairs repeat. A simple substitution of English
    underneath keeps English's lopsided pair counts, so pairs repeat more than chance.

Luck is judged against the same statistics for random reorderings of K4's letters (NULL_PER_ROW
of them for every arrangement), so "expected by luck" is a plain count: how many random
reorderings did as well, scaled to the number of arrangements tried. No distribution is assumed.
With 97 letters these signals are weak, and the screen is only a pointer: the top candidates also
show their best crib score, so the two kinds of evidence can be compared.
"""
import os
import threading

import numpy as np

from . import kernels as K, lang as L
from .hunt import FAMS, LONGEST, score_src, setups

MAXP = 12
NULL_PER_ROW = 4
SAMPLE = 200_000
TOP = 10


class Screen:
    def __init__(self, text, cribs, srcs, name, workers=None, log=None):
        """srcs: arrangements as rows (plaintext i -> position); name(row) describes a row."""
        self.text, self.cribs, self.srcs, self.name = text, cribs, srcs, name
        self.c = L.letters(text).astype(np.int64)
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.log = log or (lambda m: None)
        self.lines, self.best, self.progress = [], {}, {}

    def _moments(self):
        raw = np.zeros((SAMPLE, MAXP + 1), np.int64)
        d = np.zeros(SAMPLE, np.int64)
        K.screen_sample(self.c, SAMPLE, 12345, MAXP, raw, d)
        mean, sd = raw.mean(0).astype(np.float64), raw.std(0).astype(np.float64)
        sd[sd == 0] = 1.0
        return mean, sd, float(d.mean()), float(d.std() or 1.0)

    def _threads(self, total, fn):
        step = (total + self.workers - 1) // self.workers
        threads = [threading.Thread(target=fn, args=(lo, min(lo + step, total), 1000 + t))
                   for t, lo in enumerate(range(0, total, step))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    def run(self):
        rows = len(self.srcs)
        mean, sd, bmean, bsd = self._moments()
        z = np.empty(rows)
        per = np.empty(rows, np.int64)
        b = np.empty(rows)
        self._threads(rows, lambda lo, hi, seed: K.screen_rows(self.srcs[lo:hi], self.c, MAXP, mean, sd, bmean, bsd,
                                                               z[lo:hi], per[lo:hi], b[lo:hi]))
        nnull = max(NULL_PER_ROW * rows, SAMPLE)  # enough to resolve luck below 1 even for small runs
        nz, nb = np.empty(nnull), np.empty(nnull)
        self._threads(nnull, lambda lo, hi, seed: K.screen_null(self.c, hi - lo, seed, MAXP, mean, sd, bmean, bsd,
                                                                nz[lo:hi], nb[lo:hi]))
        nz.sort()
        nb.sort()
        scale = rows / nnull

        def luck(null, v):
            return (len(null) - np.searchsorted(null, v, side="left")) * scale

        # K4 as carved, with nothing moved
        cnt, big, raw = np.zeros(26 * (MAXP + 1), np.int64), np.zeros(676, np.int64), np.zeros(MAXP + 1, np.int64)
        d0 = K.screen_raw(self.c, MAXP, cnt, big, raw)
        z0, m0, b0 = K.screen_score(raw, d0, MAXP, mean, sd, bmean, bsd)
        lines = [f"Statistics screen: {rows:,} arrangements undone (letters moved last), "
                 f"against {nnull:,} random reorderings of the same letters.",
                 "Expected by luck = how many arrangements would score this well if the text in between were random.",
                 "",
                 f"K4 as carved: period signal z = {z0:.2f} (period {m0}), "
                 f"{(len(nz) - np.searchsorted(nz, z0)) / len(nz):.0%} of random reorderings do as well; "
                 f"pair signal z = {b0:.2f}, {(len(nb) - np.searchsorted(nb, b0)) / len(nb):.0%} do as well.", ""]
        sts = setups(self.text, self.cribs)
        for label, score, null in (("Period signal (a repeating key underneath)", z, nz),
                                   ("Pair signal (a simple substitution of English underneath)", b, nb)):
            top = np.argsort(-score)[:TOP * 3]
            seen, picked = set(), []
            for r in top:
                y = L.to_text(self.c[self.srcs[r].astype(np.int64)])
                if y not in seen:
                    seen.add(y)
                    picked.append((int(r), y))
                if len(picked) == TOP:
                    break
            lines.append(f"{label}: best {TOP}")
            for r, y in picked:
                exp = luck(null, score[r])
                cr = self._cribs(sts, r, int(per[r]) if null is nz else None)
                extra = f", period {per[r]}" if null is nz else ""
                lines += [f"  z = {score[r]:.2f}{extra}, expected by luck {exp:.2g}: {self.name(r)}",
                          f"      in between: {y}", f"      cribs: {cr}"]
            r0 = picked[0][0]
            key = "period" if null is nz else "pair"
            self.best[key] = (float(score[r0]), float(luck(null, score[r0])), self.name(r0))
            self.progress[f"statistics screen, {key} signal"] = (
                f"best z = {score[r0]:.2f}, expected by luck {luck(null, score[r0]):.2g} ({self.name(r0)})")
            lines.append("")
        strong = sum(1 for k in self.best.values() if k[1] < 1)
        lines.insert(3, f"Signals unlikely to be luck: {strong}")
        self.lines = lines
        return self

    def _cribs(self, sts, row, period):
        """Best crib score for this arrangement with a repeating key applied before the move, at the
        screen's period if given, and at any period."""
        src = self.srcs[row].astype(np.int64)
        out = []
        for st in sts:
            best = score_src(st, src)[0]  # order 0: key, then move letters
            anyp = int(best.max())
            part = f"{st.aname}: {anyp}/24 at any key length"
            if period and period <= LONGEST:
                f = int(best[:, period].argmax())
                part += f", {max(0, int(best[f, period]))}/24 at length {period} ({FAMS[f]})"
            out.append(part)
        return "; ".join(out)

    def report(self):
        return "\n".join(self.lines)


def screen(text, cribs, words=None, workers=None, log=None):
    from .mixed import build_table

    srcs, labels = build_table(words or L.keywords() + L.keywords_extra(), len(L.letters(text)))

    def name(row):
        w, kind = labels[row // 2]
        how = "written in columns, read in rows" if row % 2 else "written in rows, read off by columns"
        return f"{kind} columnar keyed by {w} ({len(w)} columns, {how})"

    return Screen(text, cribs, srcs, name, workers, log).run()
