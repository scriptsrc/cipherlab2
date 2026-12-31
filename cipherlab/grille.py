"""Turning grilles combined with a repeating key.

A turning grille is a square mask with a quarter of its cells cut out. Turned four times, its holes show every cell of the
grid once. Alone it only moves letters, which K4's clues rule out (they need three E's and K4 has two), so a repeating key
is added, before or after the move. A 10x10 grille has 4^25 hole patterns, too many to try. The clues do the work instead:

- A half turn sends cell c to the opposite cell. So the k-th hole of a turn from the top fixes the k-th hole from the
  bottom two turns later, and walking the top half of the grid meets every known letter, most of them early.
- Patterns are built cell by cell and dropped as soon as two known letters need different letters in one place of the key.
- When the ciphertext went through the holes and the message is read along the grid's rows, a known letter depends only on
  how many holes each turn showed before its cell. Cells between known letters are then counted first and placed afterwards.

Every pattern that fits the known letters is found. The most English ones are kept. With keys longer than about 13 letters,
wrong patterns start to fit K4's clues by luck."""
import itertools
import math
from dataclasses import dataclass

import numpy as np
from numba import njit

from . import cribs as X, hunt as H, lang as L

SIDE = 10
SHORTEST, LONGEST = 1, 16  # key lengths the search accepts
KEEP = 10  # patterns kept from each block of patterns, before the final reading
PATHS = 2000  # ways through the known letters completed for each block (by rows); more are reported as not searched
WORK = 3 * 10 ** 8  # steps spent completing one such way before giving up on it, also reported
jit = njit(cache=True, nogil=True)

_pairs = (10.0 ** L.QUAD["en"].astype(np.float64)).reshape(26, 26, 26, 26).sum((2, 3))
_pairs /= _pairs.sum()
_ones = _pairs.sum(1)
LETTER = np.log(_ones * 26)  # log odds of English against random, one letter
PAIR = np.log(np.maximum(_pairs, 1e-6) / np.outer(_ones, _ones))  # and what its neighbour adds
QUADS = L.QUAD["en"].astype(np.float64)


@dataclass(frozen=True)
class Setting:
    """How the grille and key are used. All are 0 or 1."""
    clockwise: int
    columns: int  # the grid is written or read down its columns, not along its rows
    spare_first: int  # the spare cells are the first of the grid, not the last
    through: int  # 0: the message goes through the holes; 1: the ciphertext does, and the message is read off the grid
    after: int  # the key was applied after the move (it repeats along the ciphertext), not before
    kryptos: int  # the KRYPTOS alphabet, not the ordinary one
    beaufort: int  # Beaufort, not Vigenere

    def describe(self):
        return (f"{'ciphertext' if self.through else 'message'} through the holes, turned "
                f"{'clockwise' if self.clockwise else 'anticlockwise'}, grid by {'columns' if self.columns else 'rows'}, "
                f"spare cells {'first' if self.spare_first else 'last'}, key {'after' if self.after else 'before'} the move, "
                f"{'KRYPTOS' if self.kryptos else 'ordinary'} alphabet, {'Beaufort' if self.beaufort else 'Vigenere'}")


SETTINGS = [Setting(*v) for v in itertools.product((0, 1), repeat=7)]


# ---- the grille itself ------------------------------------------------------------


def orbits(side, clockwise):
    """For each cell: its orbit (the four cells one hole visits) and how many turns after the orbit's first cell it shows."""
    orbit, lag, n = np.full(side * side, -1, np.int64), np.zeros(side * side, np.int64), 0
    for c in range(side * side):
        if orbit[c] >= 0:
            continue
        x = c
        for j in range(4):
            orbit[x], lag[x] = n, j if clockwise else -j % 4
            r, k = divmod(x, side)
            x = k * side + side - 1 - r  # a quarter turn clockwise
        n += 1
    return orbit, lag


def grid_places(side, n, columns=0, spare_first=0):
    """For each cell, its place in the grid's order, or -1 for a spare cell."""
    cells = [(r, k) for r in range(side) for k in range(side)] if not columns else \
            [(r, k) for k in range(side) for r in range(side)]
    order = [r * side + k for r, k in cells]
    out = np.full(side * side, -1, np.int64)
    out[order[side * side - n:] if spare_first else order[:n]] = np.arange(n)
    return out


def hole_order(turns, side, clockwise, grid):
    """Grid places in the order the holes show them. turns[o]: the turn in which orbit o's first cell shows."""
    orbit, lag = orbits(side, clockwise)
    shows = (np.asarray(turns)[orbit] + lag) % 4
    return np.array([grid[c] for t in range(4) for c in range(side * side) if shows[c] == t and grid[c] >= 0], np.int64)


def encrypt(plain, turns, key, s, side=SIDE):
    """Encrypt plain (letters A-Z) with a grille and key; s is a Setting."""
    st = H.Setup(plain, (), "KRYPTOS" if s.kryptos else "")
    k = [st.pos[x] for x in L.letters(key)]
    out = np.empty(st.n, np.int64)
    for hole, place in enumerate(hole_order(turns, side, s.clockwise, grid_places(side, st.n, s.columns, s.spare_first))):
        p, c = (place, hole) if s.through else (hole, place)
        v = k[(c if s.after else p) % len(k)]
        out[c] = (v - st.ca[p]) % 26 if s.beaufort else (st.ca[p] + v) % 26
    return st.letters(out)


# ---- compiled search ----------------------------------------------------------------
# c: ciphertext, crib: known plaintext or -1, both as places in the alphabet. h[o]: orbit o's turn.


@jit
def _key(c, p, beaufort):
    return (c + p) % 26 if beaufort else (c - p) % 26


@jit
def _spares(h, orbit, lag, grid):
    """First hole number and number of holes of each turn, leaving out spare cells."""
    size, off = np.full(4, len(grid) // 4), np.zeros(4, np.int64)
    for x in range(len(grid)):
        if grid[x] < 0:
            size[(h[orbit[x]] + lag[x]) % 4] -= 1
    for t in range(1, 4):
        off[t] = off[t - 1] + size[t - 1]
    return off, size


@jit
def _pairs_of(h, orbit, lag, grid, through, out):
    """out[i] = (message place, ciphertext place) in hole order."""
    hole = 0
    for t in range(4):
        for x in range(len(grid)):
            if (h[orbit[x]] + lag[x]) % 4 == t and grid[x] >= 0:
                if through:
                    out[hole, 0], out[hole, 1] = grid[x], hole
                else:
                    out[hole, 0], out[hole, 1] = hole, grid[x]
                hole += 1


@jit
def _odds(pq, c, crib, key, after, beaufort, alpha, one, two, text):
    """Log odds of English of the letters the known part of the key decrypts."""
    m, s = len(key), 0.0
    for i in range(len(pq)):
        p, q = pq[i]
        k = key[(q if after else p) % m]
        text[p] = -1 if k < 0 else alpha[(k - c[q]) % 26 if beaufort else (c[q] - k) % 26]
    for i in range(len(pq)):
        if text[i] >= 0:
            if crib[i] < 0:
                s += one[text[i]]
            if i and text[i - 1] >= 0 and (crib[i] < 0 or crib[i - 1] < 0):
                s += two[text[i - 1], text[i]]
    return s


@jit
def _walk(turns, lead, orbit, lag, grid, through, after, m, beaufort, c, crib, alpha, one, two, keep):
    """Every pattern that has the lead orbits at the given turns and fits the known letters.
    Returns their number and the most English: scores and h."""
    cells, half, n = len(grid), len(grid) // 2, len(c)
    found, worst = 0, 0
    best, kept = np.full(keep, -1e9), np.zeros((keep, cells // 4), np.int64)
    h, fixed = np.full(cells // 4, -1), np.zeros(cells // 4, np.bool_)
    for i in range(len(lead)):
        h[lead[i]] = turns[i]
        fixed[lead[i]] = True
    off, size = _spares(h, orbit, lag, grid)
    key, users = np.full(m, -1), np.zeros(m, np.int64)
    shown, top, bottom = np.zeros(4, np.int64), np.zeros(4, np.int64), np.zeros(4, np.int64)  # holes; spare ones among them
    free = np.zeros(half, np.bool_)  # the first cell of an orbit that is still open: four choices
    for x in range(half):
        free[x] = not fixed[orbit[x]]
        for y in range(x):
            free[x] = free[x] and orbit[y] != orbit[x]
    tried, turn, slots = np.zeros(half + 1, np.int64), np.zeros(half + 1, np.int64), np.full((half + 1, 2), -1)
    pq, text = np.empty((n, 2), np.int64), np.empty(n, np.int64)
    x = 0
    while x >= 0:
        back = tried[x] > 0
        if x == half:
            found += 1
            _pairs_of(h, orbit, lag, grid, through, pq)
            s = _odds(pq, c, crib, key, after, beaufort, alpha, one, two, text)
            if s > best[worst]:
                best[worst] = s
                kept[worst] = h
                worst = best.argmin()
            x -= 1
            back = True
        if back:  # take back the last choice here
            t = turn[x]
            shown[t] -= 1
            top[t] -= grid[x] < 0
            bottom[(t + 2) % 4] -= grid[cells - 1 - x] < 0
            for e in range(2):
                if slots[x, e] >= 0:
                    users[slots[x, e]] -= 1
                    if users[slots[x, e]] == 0:
                        key[slots[x, e]] = -1
        ok = False
        while tried[x] < (4 if free[x] else 1) and not ok:
            t = tried[x] if free[x] else (h[orbit[x]] + lag[x]) % 4
            tried[x] += 1
            slots[x] = -1
            ok = True
            for e in range(2):  # this cell, and the opposite one, which shows two turns later
                y = cells - 1 - x if e else x
                if grid[y] < 0:
                    continue
                u = (t + 2) % 4
                hole = off[u] + size[u] - 1 - (shown[t] - bottom[u]) if e else off[t] + shown[t] - top[t]
                p, q = (grid[y], hole) if through else (hole, grid[y])
                if crib[p] < 0:
                    continue
                slot, k = (q if after else p) % m, _key(c[q], crib[p], beaufort)
                if key[slot] >= 0 and key[slot] != k:
                    ok = False
                    break
                key[slot] = k
                users[slot] += 1
                slots[x, e] = slot
            if not ok and slots[x, 0] >= 0:
                users[slots[x, 0]] -= 1
                if users[slots[x, 0]] == 0:
                    key[slots[x, 0]] = -1
        if ok:
            if free[x]:
                h[orbit[x]] = (t - lag[x]) % 4
            turn[x] = t
            shown[t] += 1
            top[t] += grid[x] < 0
            bottom[(t + 2) % 4] += grid[cells - 1 - x] < 0
            x += 1
            tried[x] = 0
        else:
            tried[x] = 0
            x -= 1
    return found, best, kept


@jit
def _count(turns, lead, steps, table, sizes, orbit, lag, grid, after, m, beaufort, c, crib, store):
    """Ciphertext through the holes: every way through the known letters, counting the cells between them.
    A step is (first cell, cells, whether it is one cell to place). Returns the number of ways and the first `store`."""
    cells, depth, n = len(grid), len(steps), len(c)
    found, ways = 0, np.full((store, depth), -1)
    h, hold = np.full(cells // 4, -1), np.zeros(cells // 4, np.int64)
    for i in range(len(lead)):
        h[lead[i]] = turns[i]
        hold[lead[i]] = 1
    off, size = _spares(h, orbit, lag, grid)
    key, users = np.full(m, -1), np.zeros(m, np.int64)
    shown, top, bottom = np.zeros(4, np.int64), np.zeros(4, np.int64), np.zeros(4, np.int64)
    pick, slots = np.full(depth + 1, -1), np.full((depth + 1, 2), -1)
    d = 0
    while d >= 0:
        if d == depth:
            if found < store:
                ways[found] = pick[:depth]
            found += 1
            d -= 1
            continue
        x, length, single = steps[d]
        if pick[d] >= 0:  # take back the last choice here
            if single:
                t = pick[d]
                shown[t] -= 1
                hold[orbit[x]] -= 1
                if hold[orbit[x]] == 0:
                    h[orbit[x]] = -1
                top[t] -= grid[x] < 0
                bottom[(t + 2) % 4] -= grid[cells - 1 - x] < 0
                for e in range(2):
                    if slots[d, e] >= 0:
                        users[slots[d, e]] -= 1
                        if users[slots[d, e]] == 0:
                            key[slots[d, e]] = -1
            else:
                shown -= table[length, pick[d]]
        pick[d] += 1
        go = False
        if not single:
            if pick[d] < sizes[length]:
                shown += table[length, pick[d]]
                go = True
        while single and pick[d] < 4 and not go:
            t = pick[d]
            slots[d] = -1
            ok = h[orbit[x]] < 0 or (h[orbit[x]] + lag[x]) % 4 == t
            for e in range(2):
                y = cells - 1 - x if e else x
                if not ok or grid[y] < 0 or crib[grid[y]] < 0:
                    continue
                u = (t + 2) % 4
                q = off[u] + size[u] - 1 - (shown[t] - bottom[u]) if e else off[t] + shown[t] - top[t]
                if q < 0 or q >= n:
                    ok = False
                    continue
                p = grid[y]
                slot, k = (q if after else p) % m, _key(c[q], crib[p], beaufort)
                if key[slot] >= 0 and key[slot] != k:
                    ok = False
                    continue
                key[slot] = k
                users[slot] += 1
                slots[d, e] = slot
            if ok:
                go = True
                h[orbit[x]] = (t - lag[x]) % 4
                hold[orbit[x]] += 1
                shown[t] += 1
                top[t] += grid[x] < 0
                bottom[(t + 2) % 4] += grid[cells - 1 - x] < 0
            else:
                if slots[d, 0] >= 0:
                    users[slots[d, 0]] -= 1
                    if users[slots[d, 0]] == 0:
                        key[slots[d, 0]] = -1
                pick[d] += 1
        if go:
            d += 1
            pick[d] = -1
        else:
            pick[d] = -1
            d -= 1
    return found, ways


@jit
def _place(way, turns, lead, steps, table, orbit, lag, grid, after, m, beaufort, c, crib, alpha, one, two, keep, cap):
    """Every pattern behind one way through the known letters. Returns as _walk does, and whether it finished."""
    cells, half, n = len(grid), len(grid) // 2, len(c)
    found, worst, work = 0, 0, 0
    best, kept = np.full(keep, -1e9), np.zeros((keep, cells // 4), np.int64)
    h, fixed = np.full(cells // 4, -1), np.zeros(cells // 4, np.bool_)
    for i in range(len(lead)):
        h[lead[i]] = turns[i]
        fixed[lead[i]] = True
    limit, exact, total = np.full((half + 1, 4), half), np.zeros(half + 1, np.bool_), np.zeros(4, np.int64)
    for d in range(len(steps)):  # how many holes each turn may have shown after each cell
        x, length, single = steps[d]
        if single:
            h[orbit[x]] = (way[d] - lag[x]) % 4
            fixed[orbit[x]] = True
            total[way[d]] += 1
        else:
            total += table[length, way[d]]
        limit[x + 1:x + length + 1] = total
        exact[x + length] = True
    free = np.zeros(half, np.bool_)
    for x in range(half):
        free[x] = not fixed[orbit[x]]
        for y in range(x):
            free[x] = free[x] and orbit[y] != orbit[x]
    key, keyed = np.full(m, -1), False
    shown, tried, turn = np.zeros(4, np.int64), np.zeros(half + 1, np.int64), np.zeros(half + 1, np.int64)
    pq, text = np.empty((n, 2), np.int64), np.empty(n, np.int64)
    x = 0
    while x >= 0 and work < cap:
        work += 1
        if x == half:
            _pairs_of(h, orbit, lag, grid, 1, pq)
            if not keyed:
                for i in range(n):
                    p, q = pq[i]
                    if crib[p] >= 0:
                        key[(q if after else p) % m] = _key(c[q], crib[p], beaufort)
                keyed = True
            found += 1
            s = _odds(pq, c, crib, key, after, beaufort, alpha, one, two, text)
            if s > best[worst]:
                best[worst] = s
                kept[worst] = h
                worst = best.argmin()
            x -= 1
            shown[turn[x]] -= 1
            continue
        go = False
        while tried[x] < (4 if free[x] else 1) and not go:
            t = tried[x] if free[x] else (h[orbit[x]] + lag[x]) % 4
            tried[x] += 1
            shown[t] += 1
            go = True
            for u in range(4):
                if shown[u] > limit[x + 1, u] or (exact[x + 1] and shown[u] != limit[x + 1, u]):
                    go = False
            if not go:
                shown[t] -= 1
        if go:
            if free[x]:
                h[orbit[x]] = (t - lag[x]) % 4
            turn[x] = t
            x += 1
            tried[x] = 0
        else:
            x -= 1
            if x >= 0:
                shown[turn[x]] -= 1
    return found, best, kept, work < cap


@jit
def _read(pq, c, crib, after, m, beaufort, alpha, quads):
    """The text of one pattern, with key letters no known letter settles chosen to read best."""
    n, best = len(pq), -99.0
    key, text, out = np.full(m, -1), np.zeros(n, np.int64), np.zeros(n, np.int64)
    for i in range(n):
        p, q = pq[i]
        if crib[p] >= 0:
            key[(q if after else p) % m] = _key(c[q], crib[p], beaufort)
    open_ = np.flatnonzero(key < 0)
    best_key = key.copy()
    np.random.seed(1)
    for _ in range(8 if len(open_) else 1):
        for s in open_:
            key[s] = np.random.randint(26)
        now, before = -99.0, -100.0
        while now > before + 1e-9:
            before = now
            for j in range(max(1, len(open_))):
                pick = key[open_[j]] if len(open_) else 0
                for v in range(26 if len(open_) else 1):
                    if len(open_):
                        key[open_[j]] = v
                    for i in range(n):
                        p, q = pq[i]
                        k = key[(q if after else p) % m]
                        text[p] = alpha[(k - c[q]) % 26 if beaufort else (c[q] - k) % 26]
                    score = 0.0
                    for i in range(n - 3):
                        score += quads[text[i] * 17576 + text[i + 1] * 676 + text[i + 2] * 26 + text[i + 3]]
                    score /= n - 3
                    if score > now:
                        now, pick = score, v
                    if score > best:
                        best = score
                        out[:] = text
                        best_key[:] = key
                if len(open_):
                    key[open_[j]] = pick
    return best, out, best_key


# ---- one setting and key length --------------------------------------------------------


class Grille:
    """The search for one ciphertext, Setting and key length. Its patterns are split into blocks, numbered from 0."""

    def __init__(self, text, cribs, setting, period, side=SIDE):
        if side % 2 or not side * side - 8 <= len(text) <= side * side:
            raise ValueError(f"a {side}x{side} turning grille needs a text of {side * side - 8} to {side * side} letters")
        self.s, self.m, self.side = setting, period, side
        self.st = H.Setup(text, cribs, "KRYPTOS" if setting.kryptos else "")
        self.crib = np.full(self.st.n, -1, np.int64)
        self.crib[self.st.cp] = self.st.cv
        self.orbit, self.lag = orbits(side, setting.clockwise)
        self.grid = grid_places(side, self.st.n, setting.columns, setting.spare_first)
        self.by_count = setting.through and not setting.columns
        lead = list(dict.fromkeys(self.orbit[self.grid < 0].tolist()))  # spare cells first: they fix each turn's size
        for o in range(side * side // 4):  # orbits are numbered in the order the walk meets them
            if not self.by_count and len(lead) < min(6, side * side // 4) and o not in lead:
                lead.append(o)
        self.lead = np.array(lead, np.int64)
        self.blocks = 4 ** len(lead)
        if self.by_count:
            self._steps()

    def _steps(self):
        half, last = self.side ** 2 // 2, self.side ** 2 - 1
        single = [any(self.grid[y] < 0 or self.crib[self.grid[y]] >= 0 for y in (x, last - x)) for x in range(half)]
        steps, x = [], 0
        for one, run in itertools.groupby(single):
            run = len(list(run))
            steps += [(y, 1, 1) for y in range(x, x + run)] if one else [(x, run, 0)]
            x += run
        while steps and not steps[-1][2]:
            steps.pop()  # nothing left to check after the last known letter
        self.steps = np.array(steps, np.int64).reshape(-1, 3)
        most = max((s[1] for s in steps), default=1)
        ways = [[(a, b, d, n - a - b - d) for a in range(n + 1) for b in range(n + 1 - a) for d in range(n + 1 - a - b)]
                for n in range(most + 1)]
        self.sizes = np.array([len(w) for w in ways], np.int64)
        self.table = np.zeros((most + 1, len(ways[-1]), 4), np.int64)
        for n, w in enumerate(ways):
            self.table[n, :len(w)] = w

    def block(self, number, keep=KEEP):
        """(patterns that fit, [(log odds, h)], ways not fully searched) for one block."""
        turns = np.array([number >> (2 * i) & 3 for i in range(len(self.lead))], np.int64)
        a = (self.orbit, self.lag, self.grid)
        b = (self.s.after, self.m, self.s.beaufort, self.st.ca, self.crib)
        e = (self.st.alpha, LETTER, PAIR)
        if not self.by_count:
            found, best, kept = _walk(turns, self.lead, *a, self.s.through, *b, *e, keep)
            return int(found), [(float(s), h) for s, h in zip(best, kept) if s > -1e8], 0
        n, ways = _count(turns, self.lead, self.steps, self.table, self.sizes, *a, *b, PATHS)
        found, top, missed = 0, [], max(0, int(n) - PATHS)
        for way in ways[:min(int(n), PATHS)]:
            f, best, kept, finished = _place(way, turns, self.lead, self.steps, self.table, *a, *b, *e, keep, WORK)
            found, missed = found + int(f), missed + (not finished)
            top = sorted(top + [(float(s), h) for s, h in zip(best, kept) if s > -1e8], key=lambda x: -x[0])[:keep]
        return found, top, missed

    def read(self, h):
        """(English score, text, key) of a pattern."""
        pq = np.empty((self.st.n, 2), np.int64)
        _pairs_of(h, self.orbit, self.lag, self.grid, self.s.through, pq)
        score, text, key = _read(pq, self.st.ca, self.crib, self.s.after, self.m, self.s.beaufort, self.st.alpha, QUADS)
        return float(score), L.to_text(text), self.st.letters(key)

    def shared(self, h):
        """Known letters that had to agree with another: what makes a fit meaningful."""
        pq = np.empty((self.st.n, 2), np.int64)
        _pairs_of(h, self.orbit, self.lag, self.grid, self.s.through, pq)
        return len(self.st.cp) - len({(q if self.s.after else p) % self.m for p, q in pq.tolist() if self.crib[p] >= 0})

    def findings(self, top, most=3):
        """The most English patterns as Findings, none with the same text twice."""
        out = {}
        for _, h in sorted(top, key=lambda x: -x[0])[:60]:
            score, text, key = self.read(h)
            if text not in out:
                turns = "".join(str(t) for t in h)
                out[text] = (score, H.Finding(
                    "turning grille + key", f"{self.s.describe()}, key {key}, turns {turns}", len(self.st.cp), len(self.st.cp),
                    self.shared(h), float(len(SETTINGS)) * 4.0 ** (self.side ** 2 // 4), text,
                    {"period": self.m, "key": key, "turns": turns}, L.fit(L.letters(text), "en")))
        return [f for _, f in sorted(out.values(), key=lambda x: -x[0])[:most]]


# ---- parts, for the cluster ----------------------------------------------------------------


def slices(period):
    """Parts one setting is split into: long keys are dropped later, so they take longer."""
    return 1 if period < 9 else 4 if period < 11 else 16 if period < 13 else 64


def parts(shortest, longest):
    """Part names, period|setting|slice|slices, shortest keys first."""
    return [f"{m}|{i}|{k}|{slices(m)}" for m in range(shortest, longest + 1) for i in range(len(SETTINGS))
            for k in range(slices(m))]


def run_part(text, cribs, part, ticks=None):
    """Search one part. Returns (patterns that fit, ways not fully searched, findings). ticks[0]: share done, in 1000ths."""
    m, i, k, of = (int(x) for x in part.split("|"))
    g = Grille(text, cribs, SETTINGS[i], m)
    # Neighbouring blocks take very different times, so each slice takes every `of`-th one.
    mine = range(k, g.blocks, of)
    found, missed, top = 0, 0, []
    for done, number in enumerate(mine, 1):
        f, best, miss = g.block(number)
        found, missed, top = found + f, missed + miss, sorted(top + best, key=lambda x: -x[0])[:60]
        if ticks is not None:
            ticks[0], ticks[1] = 1000 * done // len(mine), len(g.st.cp) if found else 0
    return found, missed, g.findings(top)


def check(text, cribs):
    """Raise ValueError unless a 10x10 grille can be tried on this text."""
    if not SIDE * SIDE - 6 <= len(text) <= SIDE * SIDE:
        raise ValueError(f"the turning grille search needs {SIDE * SIDE - 6} to {SIDE * SIDE} letters, not {len(text)}")
    if not X.letters_at(cribs):
        raise ValueError("the turning grille search needs known letters")


def patterns():
    return math.pow(4, SIDE * SIDE // 4)