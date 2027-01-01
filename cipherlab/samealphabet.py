"""K1 and K2's method with any scrambled alphabet, plus a keyword columnar transposition.

K1 and K2 use one scrambled alphabet (KRYPTOS) on both sides with a repeating key. Here the alphabet can
be any of the 26! and need not come from a word. With place(x) a letter's place in it, Vigenere means
place(c) - place(p) = key and Beaufort place(c) + place(p) = key, so two known letters under the same key
letter give an equation between places alone. For each arrangement, key length and direction:
  1. solve the equations mod 2 and mod 13; drop the setting if they force two letters into one place;
  2. otherwise list every alphabet that fits, in a letter order chosen to keep the list's tree small;
  3. score each on the letters it settles, and fill in the rest of the best 200 to read like English.
Sliding or multiplying every place changes nothing, so the first letter listed sits at 0 and the second,
unless the equations place it, at 1, 2 or 13.

Many alphabets fit by luck, so a match means nothing by itself: judge it by how its text reads."""
import functools
import threading

import numpy as np
from numba import njit

from . import cribs as X, hunt as H, lang as L, mixed as MX

SPACE = "same alphabet, keyword columns"
SHORTEST, LONGEST = 1, 12
LONGEST_TEXT = 127  # positions are kept as int8
KEEP = 200  # alphabets filled in and read for each setting
TRIES = 4  # random starts when filling one in
SIGNS = ("Vigenère", "Beaufort")
jit = njit(cache=True, nogil=True)


# ---- English, as log-odds against random letters -------------------------------------


def _tables():
    quad = L.QUAD["en"].astype(np.float64)
    e, ten = np.exp(quad), 10.0 ** quad
    p = (e if abs(e.sum() - 1) < abs(ten.sum() - 1) else ten).reshape(26, 26, 26, 26)
    pairs = p.sum((2, 3))
    pairs /= pairs.sum()
    one = pairs.sum(1)
    rare = np.sort(one)
    # a letter outside the clues is one of the 26 - n rarest, more or less: what such a letter is worth
    lonely = np.array([np.log(max(rare[:26 - n].sum(), 1e-3) / ((26 - n) / 26)) if n < 26 else 0.0 for n in range(27)])
    return quad, np.log(one * 26), np.log(np.maximum(pairs, 1e-6) / np.outer(one, one)), lonely


QUAD, ONE, PAIR, LONELY = _tables()


@jit
def _score(t, quad):
    s = 0.0
    for i in range(len(t) - 3):
        s += quad[t[i] * 17576 + t[i + 1] * 676 + t[i + 2] * 26 + t[i + 3]]
    return s / (len(t) - 3)


# ---- the equations ---------------------------------------------------------------------


@jit
def _equations(slot, y, cp, pl, m, sign):
    """Rows over the 26 letters whose places must sum to 0."""
    first, rows, n = np.full(m, -1, np.int64), np.zeros((len(cp), 26), np.int64), 0
    for e in range(len(cp)):
        s = slot[cp[e]]
        if first[s] < 0:
            first[s] = e
            continue
        f = first[s]
        rows[n, y[cp[e]]] += 1
        rows[n, pl[e]] -= sign
        rows[n, y[cp[f]]] -= 1
        rows[n, pl[f]] += sign
        n += 1
    return rows[:n].copy()


@jit
def _reduce(rows, order, P):
    """Each equation solved mod P for its latest letter in `order`: (the row solving each letter or -1, rows)."""
    A = np.empty((len(rows), len(order)), np.int64)
    for r in range(len(rows)):
        for t in range(len(order)):
            A[r, t] = rows[r, order[t]] % P
    lead, used = np.full(len(order), -1, np.int64), np.zeros(len(rows), np.bool_)
    for t in range(len(order) - 1, -1, -1):
        for r in range(len(rows)):
            if used[r] or not A[r, t]:
                continue
            inverse = 1
            while inverse * A[r, t] % P != 1:
                inverse += 1
            A[r] = A[r] * inverse % P
            used[r], lead[t] = True, r
            for q in range(len(rows)):
                if q != r and not used[q] and A[q, t]:
                    A[q] = (A[q] - A[q, t] * A[r]) % P
            break
    return lead, A


@jit
def _clash(rows, letters):
    """True when two letters are forced into the same place, so no alphabet fits."""
    n = len(letters)
    same = np.ones((n, n), np.bool_)
    for P in (2, 13):
        lead, A = _reduce(rows, letters, P)
        form = np.zeros((n, n), np.int64)  # each letter's place in terms of the free letters
        for x in range(n):
            form[x, x] = 1
            for t in range(n - 1, -1, -1):
                if lead[t] >= 0 and form[x, t]:
                    w = form[x, t]
                    for u in range(t + 1):
                        form[x, u] = (form[x, u] - w * A[lead[t], u]) % P
        for a in range(n):
            for b in range(a):
                for u in range(n):
                    if form[a, u] != form[b, u]:
                        same[a, b] = False
                        break
    for a in range(n):
        for b in range(a):
            if same[a, b]:
                return True
    return False


@jit
def _cost(rows, order):
    """Steps needed to list every alphabet, placing the letters in this order."""
    a, _ = _reduce(rows, order, 13)
    b, _ = _reduce(rows, order, 2)
    n, total = 1.0, 0.0
    for t in range(len(order)):
        ways = (13 if a[t] < 0 else 1) * (2 if b[t] < 0 else 1)
        if t == 0:
            ways = 1
        elif t == 1 and ways == 26:
            ways = 3
        n *= ways * (1 - t / 26)
        total += n
    return total


@jit
def _order(rows, letters, tries, seed):
    """An order of the letters that keeps the tree small, by annealing: (order, its cost)."""
    np.random.seed(seed)
    top, keep = 1e99, letters.copy()
    for _ in range(4):
        o = np.random.permutation(letters)
        c = _cost(rows, o)
        for s in range(tries):
            i, j, old = np.random.randint(len(o)), np.random.randint(len(o)), o.copy()
            if s % 2:
                o[i], o[j] = o[j], o[i]
            else:
                x = o[i]
                if i < j:
                    o[i:j] = old[i + 1:j + 1]
                else:
                    o[j + 1:i + 1] = old[j:i]
                o[j] = x
            d = _cost(rows, o)
            if d <= c or np.random.random() < np.exp((np.log(c) - np.log(d)) / (0.6 * (1 - s / tries) + 1e-3)):
                c = d
            else:
                o = old
            if c < top:
                top, keep = c, o.copy()
    return keep, top


@jit
def _choices(t, val, l13, A13, l2, A2, out):
    """The places letter t can take, given those before it. Returns how many were written to out."""
    a = b = -1
    if l13[t] >= 0:
        s = 0
        for u in range(t):
            s += A13[l13[t], u] * val[u]
        a = -s % 13
    if l2[t] >= 0:
        s = 0
        for u in range(t):
            s += A2[l2[t], u] * val[u]
        b = s % 2
    if t == 0:
        out[0] = 0
        return 1
    if t == 1 and a < 0 and b < 0:
        out[0], out[1], out[2] = 1, 2, 13
        return 3
    n = 0
    for v in range(a if a >= 0 else 0, 26, 13 if a >= 0 else 1):
        if b < 0 or v % 2 == b:
            out[n] = v
            n += 1
    return n


# ---- listing and reading the alphabets of one setting --------------------------------


@jit
def _keys(pos, y, slot, cp, pl, m, sign):
    key = np.full(m, -1, np.int64)
    for e in range(len(cp)):
        key[slot[cp[e]]] = (pos[y[cp[e]]] - sign * pos[pl[e]]) % 26
    return key


@jit
def _plain(pos, inv, key, y, slot, sign, out):
    for i in range(len(y)):
        out[i] = inv[(sign * (pos[y[i]] - key[slot[i]])) % 26]


@jit
def _list(y, slot, cp, pl, m, sign, rows, order, keep, lonely, one, pair):
    """Every alphabet that fits: (how many, scores of the best `keep`, their letters' places, -1 where not settled)."""
    n_letters, N = len(order), len(y)
    l13, A13 = _reduce(rows, order, 13)
    l2, A2 = _reduce(rows, order, 2)
    best, places = np.full(keep, -1e9), np.full((keep, 26), -1, np.int8)
    crib = np.full(N, -1, np.int64)
    for e in range(len(cp)):
        crib[cp[e]] = pl[e]
    got, todo = crib.copy(), np.flatnonzero(crib < 0)
    options = np.empty((n_letters + 1, 26), np.int64)
    n, at = np.zeros(n_letters + 1, np.int64), np.zeros(n_letters + 1, np.int64)
    val, inv, pos = np.zeros(26, np.int64), np.full(26, -1, np.int64), np.full(26, -1, np.int64)
    worst = count = t = 0
    n[0] = _choices(0, val, l13, A13, l2, A2, options[0])
    while True:
        if t == n_letters:
            count += 1
            for u in range(n_letters):
                pos[order[u]] = val[u]
            key = _keys(pos, y, slot, cp, pl, m, sign)
            s = 0.0
            for i in todo:
                p, k, x = pos[y[i]], key[slot[i]], -1
                if k >= 0 and p >= 0:
                    x = inv[(sign * (p - k)) % 26]
                    s += one[x] if x >= 0 else lonely
                got[i] = x
            for i in range(1, N):
                if got[i] >= 0 and got[i - 1] >= 0 and (crib[i] < 0 or crib[i - 1] < 0):
                    s += pair[got[i - 1], got[i]]
            if s > best[worst]:
                best[worst] = s
                for u in range(26):
                    places[worst, u] = pos[u]
                worst = best.argmin()
            t -= 1
            inv[val[t]] = -1
            continue
        placed = False
        while at[t] < n[t]:
            v = options[t, at[t]]
            at[t] += 1
            if inv[v] < 0:
                placed = True
                break
        if placed:
            val[t], inv[v] = v, order[t]
            t += 1
            if t < n_letters:
                n[t], at[t] = _choices(t, val, l13, A13, l2, A2, options[t]), 0
        else:
            t -= 1
            if t < 0:
                return count, best, places
            inv[val[t]] = -1


@jit
def _fill(places, y, slot, cp, pl, m, sign, tries, quad):
    """One listed alphabet with its unsettled letters and key letters chosen to read best: (score, places, key)."""
    pos, inv, text = places.astype(np.int64), np.full(26, -1, np.int64), np.empty(len(y), np.int64)
    for x in range(26):
        if pos[x] >= 0:
            inv[pos[x]] = x
    free, room = np.flatnonzero(pos < 0), np.flatnonzero(inv < 0)
    key = _keys(pos, y, slot, cp, pl, m, sign)
    open_keys = np.flatnonzero(key < 0)
    top, top_pos, top_key = -99.0, pos.copy(), key.copy()
    for _ in range(tries):
        g, cur = np.random.permutation(room), -99.0
        for u in range(len(free)):
            pos[free[u]], inv[g[u]] = g[u], free[u]
        for u in open_keys:
            key[u] = np.random.randint(26)
        while True:
            before = cur
            for u in open_keys:
                arg, high = 0, -99.0
                for x in range(26):
                    key[u] = x
                    _plain(pos, inv, key, y, slot, sign, text)
                    s = _score(text, quad)
                    if s > high:
                        high, arg = s, x
                key[u] = arg
            _plain(pos, inv, key, y, slot, sign, text)
            cur = _score(text, quad)
            for a in range(len(free)):
                for b in range(a):
                    p, q = free[a], free[b]
                    pos[p], pos[q] = pos[q], pos[p]
                    inv[pos[p]], inv[pos[q]] = p, q
                    _plain(pos, inv, key, y, slot, sign, text)
                    s = _score(text, quad)
                    if s > cur:
                        cur = s
                    else:
                        pos[p], pos[q] = pos[q], pos[p]
                        inv[pos[p]], inv[pos[q]] = p, q
            if cur <= before + 1e-9:
                break
        if cur > top:
            top, top_pos, top_key = cur, pos.copy(), key.copy()
    return top, top_pos, top_key


@jit
def _scan(table, C, cp, pl, m, limit, keep, tries, one, pair, lonely, quad, ticks):
    """Every arrangement in the table with a key of m letters. Returns (counts, score, setting, places, key) where
    counts = settings the clues leave, settings with an alphabet, alphabets listed, settings too big to list."""
    counts, N = np.zeros(4, np.int64), len(C)
    top, where, top_pos, top_key = -99.0, np.zeros(3, np.int64), np.zeros(26, np.int64), np.zeros(m, np.int64)
    y, slot = np.empty(N, np.int64), np.empty(N, np.int64)
    for a in range(len(table)):
        for after in range(2):  # the key goes on before (0) or after (1) the letters move
            for i in range(N):
                y[i] = C[table[a, i]]
                slot[i] = (table[a, i] if after else i) % m
            used = np.zeros(26, np.bool_)
            for e in range(len(cp)):
                used[y[cp[e]]] = used[pl[e]] = True
            letters = np.flatnonzero(used)
            for b in range(2):
                sign = 1 - 2 * b
                rows = _equations(slot, y, cp, pl, m, sign)
                if _clash(rows, letters):
                    continue
                counts[0] += 1
                order, cost = _order(rows, letters, 150, a)
                if cost > 2e5:  # worth a longer look for a smaller tree
                    o, c = _order(rows, letters, 600, a + 1)
                    if c < cost:
                        order, cost = o, c
                if cost > limit:
                    counts[3] += 1
                    continue
                n, best, places = _list(y, slot, cp, pl, m, sign, rows, order, keep, lonely[len(letters)], one, pair)
                counts[1] += n > 0
                counts[2] += n
                np.random.seed(a)
                for j in range(keep):
                    if best[j] > -1e8:
                        s, pos, key = _fill(places[j], y, slot, cp, pl, m, sign, tries, quad)
                        if s > top:
                            top, top_pos, top_key = s, pos, key
                            where[0], where[1], where[2] = a, after, b
        ticks[0] = 1000 * (a + 1) // len(table)
    return counts, top, where, top_pos, top_key


# ---- the search, in parts ---------------------------------------------------------------


_building = threading.Lock()


@functools.lru_cache(1)
def _table(n):
    return MX.build_table(L.keywords() + L.keywords_extra(), n)


def table(n):
    """(rows, labels) of every keyword arrangement of n letters, as mixed.build_table. Takes a minute or two the first time."""
    with _building:  # one worker thread builds it, the others wait for it
        return _table(n)


def slices(period):
    """How many parts one key length is split into: a few minutes each."""
    return 16 if period < 7 else 64 if period < 10 else 512 if period == 10 else 2048 if period == 11 else 8192


def limit(period):
    """Steps allowed for one setting. 1e8 is about half a minute; longer keys leave too many big ones to allow more."""
    return 1e9 if period <= 10 else 1e8


def parts(shortest, longest):
    return [f"{m}|{k}|{slices(m)}" for m in range(shortest, longest + 1) for k in range(slices(m))]


def check(text, cribs):
    """Raise ValueError unless the search can run on this text."""
    if not 20 <= len(text) <= LONGEST_TEXT:
        raise ValueError(f"the same-alphabet search needs 20 to {LONGEST_TEXT} letters, not {len(text)}")
    if len(X.letters_at(cribs)) < 2:
        raise ValueError("the same-alphabet search needs at least 2 known letters")


def encrypt(plain, alphabet, key, src, after=False, beaufort=False):
    """Encrypt as this search assumes. src: where each plaintext letter goes; key: letters of the scrambled alphabet."""
    alpha = L.letters(alphabet).astype(np.int64)
    pos, p, src = np.argsort(alpha), L.letters(plain).astype(np.int64), np.asarray(src, np.int64)
    k = pos[L.letters(key)][(src if after else np.arange(len(p))) % len(key)]
    out = np.empty(len(p), np.int64)
    out[src] = alpha[((-1 if beaufort else 1) * pos[p] + k) % 26]
    return L.to_text(out)


def run_part(text, cribs, part, ticks=None, arrangements=None):
    """One part: (counts as in _scan, the best-reading match as a Finding or None)."""
    m, k, of = map(int, part.split("|"))
    rows, labels = arrangements or table(len(text))
    known = X.letters_at(cribs)
    cp, pl = np.array(list(known), np.int64), np.array(list(known.values()), np.int64)
    C = L.letters(text).astype(np.int64)
    counts, score, (a, after, b), pos, key = _scan(
        np.ascontiguousarray(rows[k::of]), C, cp, pl, m, limit(m), KEEP, TRIES, ONE, PAIR, LONELY, QUAD,
        np.zeros(2, np.int64) if ticks is None else ticks)
    if score <= -99:
        return counts.tolist(), None
    row = k + int(a) * of
    alphabet = np.argsort(pos)
    out, src = np.empty(len(C), np.int64), rows[row].astype(np.int64)
    _plain(pos, alphabet, key, C[src], (src if after else np.arange(len(C))) % m, 1 - 2 * b, out)
    name = MX._keyword_name(labels[row // 2], row % 2 == 1)
    alphabet, key = L.to_text(alphabet), L.to_text(alphabet[key])
    return counts.tolist(), H.Finding(
        SPACE, f"{SIGNS[b]} key {key}, alphabet {alphabet} on both sides, {H.ORDERS[after]}, {name}", len(cp), len(cp),
        text=L.to_text(out), fit=L.fit(out, "en"),
        params={"row": row, "after": int(after), "beaufort": int(b), "alphabet": alphabet, "key": key})
