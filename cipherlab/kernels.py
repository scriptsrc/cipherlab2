"""The hot loops, compiled to machine code by numba.

nogil=True means ordinary Python threads run these on separate cores.
"""
import numpy as np
from numba import njit

fast = njit(cache=True, nogil=True, fastmath=True)


@fast
def score(a, q):
    n = len(a)
    if n < 4:
        return -9.0
    ix = a[0] * 676 + a[1] * 26 + a[2]
    t = 0.0
    for i in range(3, n):
        ix = (ix % 17576) * 26 + a[i]
        t += q[ix]
    return t / (n - 3)


@fast
def seed(s):
    np.random.seed(s)


@fast
def climb_substitution(c, key, q, perturb):
    """Swap pairs of key letters while that improves the score. Mutates key.

    A swap only changes the letters where its two symbols occur, so only the four-letter windows
    that touch those places are rescored: about 8 per occurrence, not the whole text."""
    for _ in range(perturb):
        i, j = np.random.randint(26), np.random.randint(26)
        key[i], key[j] = key[j], key[i]
    n = len(c)
    p = np.empty(n, np.int64)
    for i in range(n):
        p[i] = key[c[i]]
    if n < 4:
        return score(p, q)
    # Where each symbol occurs, grouped by symbol.
    starts = np.zeros(27, np.int64)
    for k in range(n):
        starts[c[k] + 1] += 1
    for s in range(26):
        starts[s + 1] += starts[s]
    at = np.empty(n, np.int64)
    fill = starts[:26].copy()
    for k in range(n):
        at[fill[c[k]]] = k
        fill[c[k]] += 1
    wins = np.empty(4 * n, np.int64)  # the windows a swap touches
    stamp = np.zeros(n, np.int64)  # which swap last listed each window
    ws = np.empty(n, np.float64)  # each window's score
    trial = np.empty(4 * n, np.float64)
    total = 0.0
    for w in range(n - 3):
        ws[w] = q[((p[w] * 26 + p[w + 1]) * 26 + p[w + 2]) * 26 + p[w + 3]]
        total += ws[w]
    windows = n - 3
    best = total / windows
    tick = 0
    improved = True
    while improved:
        improved = False
        for i in range(25):
            for j in range(i + 1, 26):
                if starts[i] == starts[i + 1] and starts[j] == starts[j + 1]:
                    continue  # neither symbol occurs: the swap changes nothing
                tick += 1
                nw = 0
                for s in (i, j):
                    for e in range(starts[s], starts[s + 1]):
                        x = at[e]
                        for w in range(max(0, x - 3), min(x, windows - 1) + 1):
                            if stamp[w] != tick:
                                stamp[w] = tick
                                wins[nw] = w
                                nw += 1
                key[i], key[j] = key[j], key[i]
                for s in (i, j):
                    for e in range(starts[s], starts[s + 1]):
                        p[at[e]] = key[s]
                delta = 0.0
                for e in range(nw):
                    w = wins[e]
                    trial[e] = q[((p[w] * 26 + p[w + 1]) * 26 + p[w + 2]) * 26 + p[w + 3]]
                    delta += trial[e] - ws[w]
                s2 = (total + delta) / windows
                if s2 > best + 1e-6:
                    best, improved = s2, True
                    total += delta
                    for e in range(nw):
                        ws[wins[e]] = trial[e]
                else:
                    key[i], key[j] = key[j], key[i]
                    for s in (i, j):
                        for e in range(starts[s], starts[s + 1]):
                            p[at[e]] = key[s]
    return score(p, q)


@fast
def _shift(c, key, sign, alpha, p):
    m = len(key)
    for i in range(len(c)):
        p[i] = alpha[(sign * (c[i] - key[i % m])) % 26]


@fast
def climb_shifts(c, key, sign, alpha, q, perturb):
    """Try all 26 shifts at each key position until nothing improves.

    c and key are positions within `alpha`. sign=1 Vigenere, -1 Beaufort."""
    m = len(key)
    for _ in range(perturb):
        key[np.random.randint(m)] = np.random.randint(26)
    p = np.empty(len(c), np.int64)
    _shift(c, key, sign, alpha, p)
    best = score(p, q)
    improved = True
    while improved:
        improved = False
        for i in range(m):
            keep = key[i]
            for k in range(26):
                key[i] = k
                _shift(c, key, sign, alpha, p)
                s = score(p, q)
                if s > best + 1e-6:
                    best, keep, improved = s, k, True
            key[i] = keep
    return best


@fast
def try_words(c, flat, starts, sign, alpha, q, out):
    """Score every candidate keyword of a dictionary attack."""
    p = np.empty(len(c), np.int64)
    for w in range(len(starts) - 1):
        _shift(c, flat[starts[w] : starts[w + 1]], sign, alpha, p)
        out[w] = score(p, q)


@fast
def uncolumn(c, order, p):
    n, k = len(c), len(order)
    pos = 0
    for r in range(k):
        i = order[r]
        while i < n:
            p[i] = c[pos]
            pos += 1
            i += k


@fast
def anneal_columns(c, order, q, steps, t0):
    """Simulated annealing over column orders. Mutates order to the best found."""
    k = len(order)
    p = np.empty(len(c), np.int64)
    cur = order.copy()
    uncolumn(c, cur, p)
    s = best = score(p, q)
    trial = cur.copy()
    for step in range(steps):
        t = t0 * (1 - step / steps) + 1e-4
        trial[:] = cur
        kind = np.random.randint(3)
        i, j = np.random.randint(k), np.random.randint(k)
        if kind == 0:
            trial[i], trial[j] = trial[j], trial[i]
        elif kind == 1:  # move one column elsewhere
            v = trial[i]
            if i < j:
                for x in range(i, j):
                    trial[x] = trial[x + 1]
            else:
                for x in range(i, j, -1):
                    trial[x] = trial[x - 1]
            trial[j] = v
        else:  # relabel: rotate which column comes first
            for x in range(k):
                trial[x] = (cur[x] + 1 + i) % k
        uncolumn(c, trial, p)
        s2 = score(p, q)
        if s2 > s or np.random.random() < np.exp((s2 - s) / t):
            cur[:] = trial
            s = s2
            if s > best:
                best = s
                order[:] = cur
    return best


@fast
def _balance(counts, n, expected):
    """How far the letter counts stray from the language (0 = identical)."""
    d = 0.0
    for i in range(26):
        d += abs(counts[i] / n - expected[i])
    return d


@fast
def anneal_homophonic(c, m, key, q, expected, steps, t0, weight):
    """Several symbols may share a letter. Repoint one symbol at a time.

    Only the four-letter windows touching that symbol are rescored, which is
    what makes millions of tries affordable. The balance penalty stops the
    search from spelling everything with a few very common letters."""
    n = len(c)
    windows = n - 3
    # For each symbol, the windows it appears in.
    size = np.zeros(m + 1, np.int64)
    last = np.full(m, -1, np.int64)
    for w in range(windows):
        for o in range(4):
            s = c[w + o]
            if last[s] != w:
                last[s] = w
                size[s + 1] += 1
    start = np.cumsum(size)
    fill = start[:-1].copy()
    touch = np.empty(start[-1], np.int64)
    last[:] = -1
    for w in range(windows):
        for o in range(4):
            s = c[w + o]
            if last[s] != w:
                last[s] = w
                touch[fill[s]] = w
                fill[s] += 1
    uses = np.zeros(m, np.int64)
    counts = np.zeros(26, np.int64)
    p = np.empty(n, np.int64)
    for i in range(n):
        uses[c[i]] += 1
        p[i] = key[c[i]]
        counts[p[i]] += 1
    value = np.empty(windows)
    total = 0.0
    for w in range(windows):
        value[w] = q[((p[w] * 26 + p[w + 1]) * 26 + p[w + 2]) * 26 + p[w + 3]]
        total += value[w]
    cum = np.cumsum(expected)
    bal = _balance(counts, n, expected)
    cur = total / windows - weight * bal
    best, best_key, k = cur, key.copy(), key.copy()
    for step in range(steps):
        t = t0 * (1 - step / steps) + 1e-5
        s = np.random.randint(m)
        old = k[s]
        new = min(25, np.searchsorted(cum, np.random.random()))
        if new == old:
            continue
        k[s] = new
        delta = 0.0
        for x in range(start[s], start[s + 1]):
            w = touch[x]
            delta += q[((k[c[w]] * 26 + k[c[w + 1]]) * 26 + k[c[w + 2]]) * 26 + k[c[w + 3]]] - value[w]
        counts[old] -= uses[s]
        counts[new] += uses[s]
        bal = _balance(counts, n, expected)
        s2 = (total + delta) / windows - weight * bal
        if s2 > cur or np.random.random() < np.exp((s2 - cur) / t):
            cur = s2
            total += delta
            for x in range(start[s], start[s + 1]):
                w = touch[x]
                value[w] = q[((k[c[w]] * 26 + k[c[w + 1]]) * 26 + k[c[w + 2]]) * 26 + k[c[w + 3]]]
            if cur > best:
                best = cur
                best_key[:] = k
        else:
            k[s] = old
            counts[old] += uses[s]
            counts[new] -= uses[s]
    key[:] = best_key
    return best


ROW = np.array([i // 5 for i in range(25)])
COL = np.array([i % 5 for i in range(25)])
LEFT = np.array([i - 1 if i % 5 else i + 4 for i in range(25)])
UP = np.array([(i + 20) % 25 for i in range(25)])


@fast
def unplayfair(c, sq, pos, p):
    """Decrypt pairs with a 5x5 square (letters row by row)."""
    for i in range(25):
        pos[sq[i]] = i
    for i in range(0, len(c) - 1, 2):
        a, b = pos[c[i]], pos[c[i + 1]]
        if a == b:  # strict Playfair never does this, but real operators did
            x, y = a, b
        elif ROW[a] == ROW[b]:
            x, y = LEFT[a], LEFT[b]
        elif COL[a] == COL[b]:
            x, y = UP[a], UP[b]
        else:
            x, y = a - COL[a] + COL[b], b - COL[b] + COL[a]
        p[i], p[i + 1] = sq[x], sq[y]


@fast
def try_squares(c, squares, q, out):
    """Score every key square of a dictionary attack."""
    p, pos = np.empty(len(c), np.int64), np.zeros(26, np.int64)
    for w in range(len(squares)):
        unplayfair(c, squares[w], pos, p)
        out[w] = score(p, q)


@fast
def anneal_playfair(c, sq, q, steps, t0):
    """Shuffle the square: mostly swap two letters, sometimes whole rows,
    columns or a mirror image. Mutates sq to the best found."""
    p, pos = np.empty(len(c), np.int64), np.zeros(26, np.int64)
    cur, trial = sq.copy(), sq.copy()
    unplayfair(c, cur, pos, p)
    s = best = score(p, q)
    for step in range(steps):
        t = t0 * (1 - step / steps) + 1e-5
        trial[:] = cur
        kind = np.random.randint(50)
        i, j = np.random.randint(5), np.random.randint(5)
        if kind == 0:
            for x in range(5):
                trial[i * 5 + x], trial[j * 5 + x] = cur[j * 5 + x], cur[i * 5 + x]
        elif kind == 1:
            for x in range(5):
                trial[x * 5 + i], trial[x * 5 + j] = cur[x * 5 + j], cur[x * 5 + i]
        elif kind == 2:
            for x in range(25):
                trial[x] = cur[24 - x]
        elif kind == 3:
            for x in range(25):
                trial[x] = cur[x // 5 * 5 + 4 - x % 5]
        elif kind == 4:
            for x in range(25):
                trial[x] = cur[x % 5 * 5 + x // 5]
        else:
            a, b = np.random.randint(25), np.random.randint(25)
            trial[a], trial[b] = cur[b], cur[a]
        unplayfair(c, trial, pos, p)
        s2 = score(p, q)
        if s2 > s or np.random.random() < np.exp((s2 - s) / t):
            cur[:] = trial
            s = s2
            if s > best:
                best = s
                sq[:] = cur
    return best


@fast
def turn_grid(x, w, clockwise, out):
    """Write x in rows of w letters, turn the page a quarter, read the rows."""
    n, t = len(x), 0
    for k in range(w):
        col = k if clockwise else w - 1 - k
        if col >= n:
            continue
        if clockwise:
            for i in range((n - 1 - col) // w * w + col, -1, -w):
                out[t] = x[i]
                t += 1
        else:
            for i in range(col, n, w):
                out[t] = x[i]
                t += 1


@fast
def try_turns(c, q, widest):
    """Every way of turning the text once or twice. Returns the score and
    (width, clockwise) for each turn; a second width of 0 means one turn."""
    n = len(c)
    y, z = np.empty(n, np.int64), np.empty(n, np.int64)
    best, found = -99.0, (0, 0, 0, 0)
    for w1 in range(2, widest + 1):
        for d1 in range(2):
            turn_grid(c, w1, d1 == 1, y)
            s = score(y, q)
            if s > best:
                best, found = s, (w1, d1, 0, 0)
            for w2 in range(2, widest + 1):
                for d2 in range(2):
                    turn_grid(y, w2, d2 == 1, z)
                    s = score(z, q)
                    if s > best + 1e-9:
                        best, found = s, (w1, d1, w2, d2)
    return best, found


@fast
def crib_words(cp, cc, cv, flat, starts, mode, hits, offset):
    """For each keyword, at its best starting offset, count crib letters it gets right.

    cp: crib positions; cc, cv: cipher and plain letters there, as alphabet positions.
    mode 0 Vigenère (p = c - k), 1 Beaufort (p = k - c), 2 variant Beaufort (p = c + k).
    Only crib positions are decrypted, so millions of keys cost very little."""
    for w in range(len(starts) - 1):
        a, m = starts[w], starts[w + 1] - starts[w]
        top, at = -1, 0
        for o in range(m):
            h = 0
            for i in range(len(cp)):
                k = flat[a + (cp[i] + o) % m]
                if mode == 0:
                    p = (cc[i] - k) % 26
                elif mode == 1:
                    p = (k - cc[i]) % 26
                else:
                    p = (cc[i] + k) % 26
                if p == cv[i]:
                    h += 1
            if h > top:
                top, at = h, o
        hits[w], offset[w] = top, at


# ---- Exact tests against known plaintext -------------------------------------
# Families: 0 Vigenère (k = c - p), 1 Beaufort (k = c + p), 2 variant Beaufort (k = p - c).


@fast
def need_key(c, p, fam):
    if fam == 0:
        return (c - p) % 26
    if fam == 1:
        return (c + p) % 26
    return (p - c) % 26


@fast
def best_slots(slots, keys, m, counts, top):
    """Each key slot takes its commonest required letter. Returns (crib letters
    that can be right, crib letters sharing a slot with another)."""
    for s in range(m):
        top[s] = 0
        for k in range(26):
            counts[s, k] = 0
    for i in range(len(slots)):
        s = slots[i]
        counts[s, keys[i]] += 1
        if counts[s, keys[i]] > top[s]:
            top[s] = counts[s, keys[i]]
    hits, used = 0, 0
    for s in range(m):
        if top[s] > 0:
            hits += top[s]
            used += 1
    return hits, len(slots) - used


@fast
def periodic_after_moving(dest, ca, cp, cv, longest, least, slots, keys, counts, top, best):
    """For one transposition (dest[i]: where crib letter i lands in the ciphertext),
    the best crib score of a repeating key, for each family, period and order.

    order 0: key applied before moving letters (slot = plaintext position mod m);
    order 1: key applied after (slot = ciphertext position mod m).
    best[order, fam, m] gets the hits; -1 where too few letters share a slot to test."""
    n = len(cp)
    for order in range(2):
        for fam in range(3):
            for i in range(n):
                keys[i] = need_key(ca[dest[i]], cv[i], fam)
            for m in range(1, longest + 1):
                for i in range(n):
                    slots[i] = (cp[i] if order == 0 else dest[i]) % m
                h, shared = best_slots(slots, keys, m, counts, top)
                best[order, fam, m] = h if shared >= least else -1


@fast
def _columnar_dest(order, n, cp, start, dest, inv):
    """Where each crib letter lands. inv=False: written in rows, read off by columns in
    `order` (the usual columnar). inv=True: the reverse, written in columns, read in rows."""
    w = len(order)
    full, extra = n // w, n % w
    t = 0
    for r in range(w):
        col = order[r]
        start[col] = t
        t += full + (1 if col < extra else 0)
    for i in range(len(cp)):
        if not inv:
            dest[i] = start[cp[i] % w] + cp[i] // w
        else:
            p = cp[i]
            for col in range(w):
                size = full + (1 if col < extra else 0)
                if start[col] <= p < start[col] + size:
                    dest[i] = (p - start[col]) * w + col
                    break


@fast
def columnar_sweep(w, first, n, ca, cp, cv, longest, least, keep, found, nfound, inv, ticks):
    """Every column order of width w that reads column `first` first, scored exactly
    against the cribs. Rows of found: hits, order, fam, m, then the column order.
    ticks[0] counts orders tried, for other threads to read as progress, and
    ticks[1] is the best so far. Returns the best hits seen."""
    rest = np.empty(w - 1, np.int64)
    t = 0
    for x in range(w):
        if x != first:
            rest[t] = x
            t += 1
    order = np.empty(w, np.int64)
    order[0] = first
    k = w - 1
    c = np.zeros(max(k, 1), np.int64)
    start, dest = np.empty(w, np.int64), np.empty(len(cp), np.int64)
    slots, keys = np.empty(len(cp), np.int64), np.empty(len(cp), np.int64)
    counts, top = np.zeros((longest + 1, 26), np.int64), np.zeros(longest + 1, np.int64)
    best = np.full((2, 3, longest + 1), -1, np.int64)
    overall = 0
    i = 0
    done = False
    while not done:
        for x in range(k):
            order[x + 1] = rest[x]
        _columnar_dest(order, n, cp, start, dest, inv)
        periodic_after_moving(dest, ca, cp, cv, longest, least, slots, keys, counts, top, best)
        for o in range(2):
            for f in range(3):
                for m in range(1, longest + 1):
                    h = best[o, f, m]
                    if h > overall:
                        overall = h
                    if h >= keep and nfound[0] < len(found):
                        row = found[nfound[0]]
                        row[0], row[1], row[2], row[3] = h, o, f, m
                        for x in range(w):
                            row[4 + x] = order[x]
                        nfound[0] += 1
        ticks[0] += 1
        ticks[1] = overall
        # Heap's algorithm: next arrangement of `rest`
        while True:
            if i >= k:
                done = True
                break
            if c[i] < i:
                if i % 2 == 0:
                    rest[0], rest[i] = rest[i], rest[0]
                else:
                    rest[c[i]], rest[i] = rest[i], rest[c[i]]
                c[i] += 1
                i = 0
                break
            c[i] = 0
            i += 1
    return overall


@fast
def anneal_columnar_cribs(w, n, ca, cp, cv, o, f, m, steps, order, inv):
    """Search column orders of width w for one (order, family, period), maximising
    crib letters a repeating key can get right. Mutates order to the best found."""
    start, dest = np.empty(w, np.int64), np.empty(len(cp), np.int64)
    slots, keys = np.empty(len(cp), np.int64), np.empty(len(cp), np.int64)
    counts, top = np.zeros((m + 1, 26), np.int64), np.zeros(m + 1, np.int64)

    def value(ordr):
        _columnar_dest(ordr, n, cp, start, dest, inv)
        for i in range(len(cp)):
            keys[i] = need_key(ca[dest[i]], cv[i], f)
            slots[i] = (cp[i] if o == 0 else dest[i]) % m
        return best_slots(slots, keys, m, counts, top)[0]

    cur = order.copy()
    s = best = value(cur)
    trial = cur.copy()
    for step in range(steps):
        t = 1.2 * (1 - step / steps) + 0.05
        trial[:] = cur
        i, j = np.random.randint(w), np.random.randint(w)
        if np.random.randint(2) == 0:
            trial[i], trial[j] = trial[j], trial[i]
        else:  # move a column
            v = trial[i]
            if i < j:
                for x in range(i, j):
                    trial[x] = trial[x + 1]
            else:
                for x in range(i, j, -1):
                    trial[x] = trial[x - 1]
            trial[j] = v
        s2 = value(trial)
        if s2 >= s or np.random.random() < np.exp((s2 - s) / t):
            cur[:] = trial
            s = s2
            if s > best:
                best = s
                order[:] = cur
    return best


@fast
def autokey_best(ca, cp, cv, n, length, fam, plain_feed):
    """Best crib score of an autokey with a primer of this length.

    The key continues with the plaintext (plain_feed) or the ciphertext. Either
    way, letter i depends only on the primer letter at i mod length, so each
    class is solved on its own by trying all 26 primer letters. Exact.
    Returns the hits and fills nothing else; see autokey_primer for the primer."""
    want = np.full(n, -1, np.int64)
    for i in range(len(cp)):
        want[cp[i]] = cv[i]
    hits = 0
    for j in range(length):
        top = 0
        for g in range(26):
            h, prev = 0, g  # key letter for the first position of this class
            i = j
            while i < n:
                k = prev
                c = ca[i]
                if fam == 0:
                    p = (c - k) % 26
                elif fam == 1:
                    p = (k - c) % 26
                else:
                    p = (c + k) % 26
                if want[i] == p:
                    h += 1
                prev = p if plain_feed else c
                i += length
            if h > top:
                top = h
        hits += top
    return hits


@fast
def quag_best(ptab, ctab, pairs, cpos, cplain, ccipher, periods, fam, out_hits, out_period):
    """Quagmire: a plain alphabet and a cipher alphabet (rows of ptab and ctab: letter -> position),
    with a repeating key. For each (plain row, cipher row) pair, the key letters the cribs imply,
    and at the best key length the most crib letters one key fits.
    fam 0: k = C(c) - P(p) (Vigenère; variant Beaufort is the same test); 1: k = C(c) + P(p) (Beaufort).
    Ties go to the shorter key, where agreement means more."""
    n = len(cpos)
    k = np.empty(n, np.int64)
    counts = np.zeros(27 * 26, np.int64)
    slotmax = np.zeros(27, np.int64)
    for j in range(len(pairs)):
        pr, cr = ptab[pairs[j, 0]], ctab[pairs[j, 1]]
        for i in range(n):
            if fam == 0:
                k[i] = (cr[ccipher[i]] - pr[cplain[i]]) % 26
            else:
                k[i] = (cr[ccipher[i]] + pr[cplain[i]]) % 26
        top, at = -1, 0
        for pi in range(len(periods)):
            m = periods[pi]
            h = 0
            for i in range(n):
                s = cpos[i] % m
                idx = s * 26 + k[i]
                counts[idx] += 1
                if counts[idx] > slotmax[s]:
                    slotmax[s] = counts[idx]
                    h += 1
            for i in range(n):
                s = cpos[i] % m
                counts[s * 26 + k[i]] = 0
                slotmax[s] = 0
            if h > top:
                top, at = h, m
        out_hits[j], out_period[j] = top, at


@fast
def double_batch(mid, second, ca, cp, cv, longest, least, out_hits, out_code):
    """Double transposition: crib letter i goes to intermediate position mid[i] after the first
    transposition, then to second[b, mid[i]] after the b-th second one. For each b, the best crib
    score of a repeating key (any family, order, testable period), and where it was found
    (code = order * 3 * (longest + 1) + fam * (longest + 1) + m)."""
    n = len(cp)
    dest = np.empty(n, np.int64)
    slots = np.empty(n, np.int64)
    keys = np.empty(n, np.int64)
    counts = np.zeros((longest + 1, 26), np.int64)
    top = np.zeros(longest + 1, np.int64)
    best = np.empty((2, 3, longest + 1), np.int64)
    for b in range(second.shape[0]):
        for i in range(n):
            dest[i] = second[b, mid[i]]
        best[:] = -1
        periodic_after_moving(dest, ca, cp, cv, longest, least, slots, keys, counts, top, best)
        h, code = -1, 0
        for o in range(2):
            for f in range(3):
                for m in range(1, longest + 1):
                    if best[o, f, m] > h:
                        h, code = best[o, f, m], o * 3 * (longest + 1) + f * (longest + 1) + m
        out_hits[b], out_code[b] = h, code


@fast
def recurrence_scan(kv, cpos, s, a, b, M, lo, hi, out):
    """Keys that grow from a seed of s numbers: k[i] = (k[i-a] + k[i-b]) mod M, b <= s.
    Tries seeds lo..hi-1 (as base-M numbers) against the key values kv the cribs need at cpos.
    out: [best hits, seed of the best, full matches, seed of the first full match]."""
    n = 0
    for j in range(len(cpos)):
        if cpos[j] + 1 > n:
            n = cpos[j] + 1
    seq = np.empty(max(n, s), np.int64)
    best, bseed, full, fseed = -1, 0, 0, -1
    for idx in range(lo, hi):
        x = idx
        for i in range(s):
            seq[i] = x % M
            x //= M
        for i in range(s, n):
            seq[i] = (seq[i - a] + seq[i - b]) % M
        h = 0
        for j in range(len(cpos)):
            if seq[cpos[j]] == kv[j]:
                h += 1
        if h > best:
            best, bseed = h, idx
        if h == len(cpos):
            full += 1
            if fseed < 0:
                fseed = idx
    out[0], out[1], out[2], out[3] = best, bseed, full, fseed


# ---- Chaocipher: both alphabets are permuted after every letter ------------------------


@fast
def chao_decrypt(left0, right0, c, upto, out):
    """Decrypt c[:upto] with starting alphabets left0 (cipher) and right0 (plain), each
    position -> letter. Byrne's rule as Rubin published it (2010)."""
    L = left0.copy()
    R = right0.copy()
    tmp = np.empty(26, np.int64)
    for t in range(upto):
        i = 0
        while L[i] != c[t]:
            i += 1
        out[t] = R[i]
        for k in range(26):
            tmp[k] = L[(i + k) % 26]
        L[0] = tmp[0]
        for k in range(1, 13):
            L[k] = tmp[k + 1]
        L[13] = tmp[1]
        for k in range(14, 26):
            L[k] = tmp[k]
        for k in range(26):
            tmp[k] = R[(i + 1 + k) % 26]
        R[0] = tmp[0]
        R[1] = tmp[1]
        for k in range(2, 13):
            R[k] = tmp[k + 1]
        R[13] = tmp[2]
        for k in range(14, 26):
            R[k] = tmp[k]


@fast
def chao_pairs(alphas, pairs, c, cpos, cplain, out_hits):
    """Crib hits for each (left row, right row) pair of starting alphabets."""
    upto = 0
    for j in range(len(cpos)):
        if cpos[j] + 1 > upto:
            upto = cpos[j] + 1
    p = np.empty(upto, np.int64)
    for b in range(len(pairs)):
        chao_decrypt(alphas[pairs[b, 0]], alphas[pairs[b, 1]], c, upto, p)
        h = 0
        for j in range(len(cpos)):
            if p[cpos[j]] == cplain[j]:
                h += 1
        out_hits[b] = h


@fast
def chao_anneal(c, cpos, cplain, q, left, right, steps, t0, weight):
    """Simulated annealing over both starting alphabets (swaps), maximising
    weight * crib hits + English quadgram score. Returns (best value, best hits);
    left and right hold the best alphabets on return."""
    n = len(c)
    p = np.empty(n, np.int64)
    chao_decrypt(left, right, c, n, p)
    h = 0
    for j in range(len(cpos)):
        if p[cpos[j]] == cplain[j]:
            h += 1
    cur = weight * h + score(p, q)
    best, bh = cur, h
    bl, br = left.copy(), right.copy()
    for s in range(steps):
        t = t0 * (1.0 - s / steps) + 1e-9
        side = np.random.randint(2)
        a = np.random.randint(26)
        b = np.random.randint(26)
        if a == b:
            continue
        arr = left if side == 0 else right
        arr[a], arr[b] = arr[b], arr[a]
        chao_decrypt(left, right, c, n, p)
        h = 0
        for j in range(len(cpos)):
            if p[cpos[j]] == cplain[j]:
                h += 1
        v = weight * h + score(p, q)
        if v >= cur or np.random.random() < np.exp((v - cur) / t):
            cur = v
            if v > best:
                best, bh = v, h
                bl[:] = left
                br[:] = right
        else:
            arr[a], arr[b] = arr[b], arr[a]
    left[:] = bl
    right[:] = br
    return best, bh


@fast
def tq_batch(srcs, cp, ca_rows, cv_rows, longest, least, out_hits, out_code):
    """A transposition with a Quagmire. srcs[a] is arrangement a (plaintext i -> position).
    ca_rows[q]: the ciphertext as positions in alphabet pair q's cipher alphabet; cv_rows[q]: the
    crib letters as positions in its plain alphabet. For each (a, q), the best crib score over
    order, family and testable key length (code = order * 3 * (longest + 1) + fam * (longest + 1) + m)."""
    n = len(cp)
    dest = np.empty(n, np.int64)
    slots = np.empty(n, np.int64)
    keys = np.empty(n, np.int64)
    counts = np.zeros((longest + 1, 26), np.int64)
    top = np.zeros(longest + 1, np.int64)
    best = np.empty((2, 3, longest + 1), np.int64)
    for a in range(srcs.shape[0]):
        for i in range(n):
            dest[i] = srcs[a, cp[i]]
        for q in range(ca_rows.shape[0]):
            best[:] = -1
            periodic_after_moving(dest, ca_rows[q], cp, cv_rows[q], longest, least, slots, keys, counts, top, best)
            h, code = -1, 0
            for o in range(2):
                for f in range(3):
                    for m in range(1, longest + 1):
                        if best[o, f, m] > h:
                            h, code = best[o, f, m], o * 3 * (longest + 1) + f * (longest + 1) + m
            out_hits[a, q], out_code[a, q] = h, code


@fast
def _plain_of(c, k, fam):
    if fam == 0:
        return (c - k) % 26
    if fam == 1:
        return (k - c) % 26
    return (c + k) % 26


@fast
def autokey_tables(c, longest):
    """For autokey applied after moving letters, the moved text Y at position j, for each family and
    primer length m. Plaintext feeding the key: Y[j] = A[f, m, j] + S[f, m, j] * primer[j % m].
    Ciphertext feeding the key: Y[j] = Z[f, m, j] for j >= m (the primer covers j < m)."""
    N = len(c)
    A = np.zeros((3, longest + 1, N), np.int64)
    S = np.ones((3, longest + 1, N), np.int64)
    Z = np.full((3, longest + 1, N), -1, np.int64)
    for f in range(3):
        for m in range(1, longest + 1):
            for j in range(m, N):
                Z[f, m, j] = _plain_of(c[j], c[j - m], f)
                if f == 0:  # Y[j] = C[j] - Y[j-m]
                    A[f, m, j] = (c[j] - A[f, m, j - m]) % 26
                    S[f, m, j] = -S[f, m, j - m]
                elif f == 1:  # Y[j] = Y[j-m] - C[j]
                    A[f, m, j] = (A[f, m, j - m] - c[j]) % 26
                    S[f, m, j] = S[f, m, j - m]
                else:  # Y[j] = C[j] + Y[j-m]
                    A[f, m, j] = (c[j] + A[f, m, j - m]) % 26
                    S[f, m, j] = S[f, m, j - m]
    return A, S, Z


@fast
def autokey_score(src, c, cp, cv, crib_at, A, S, Z, o, feed, f, m, slots, keys, counts, top):
    """One arrangement and one autokey model: (crib letters that fit, crib letters actually tested).
    o 0: autokey first, then move letters; o 1: move letters, then autokey. feed 1: plaintext feeds
    the key; 0: ciphertext does. Letters the primer covers are free and count as fitting."""
    n = len(cp)
    if o == 1 and feed == 1:
        for i in range(n):
            j = src[cp[i]]
            slots[i] = j % m
            keys[i] = (S[f, m, j] * (cv[i] - A[f, m, j])) % 26
        return best_slots(slots, keys, m, counts, top)
    hits, tested = 0, 0
    for i in range(n):
        p = cp[i]
        if o == 1:  # feed == 0
            j = src[p]
            if j < m:
                hits += 1
            else:
                tested += 1
                hits += Z[f, m, j] == cv[i]
        elif feed == 0:
            if p < m:
                hits += 1
            else:
                tested += 1
                hits += _plain_of(c[src[p]], c[src[p - m]], f) == cv[i]
        else:
            if p < m or crib_at[p - m] < 0:
                hits += 1
            else:
                tested += 1
                hits += _plain_of(c[src[p]], cv[crib_at[p - m]], f) == cv[i]
    return hits, tested


@fast
def ta_batch(srcs, c, cp, cv, crib_at, A, S, Z, longest, least, out_hits, out_code):
    """A transposition with autokey, every order, feed, family and primer length up to longest.
    out_hits[a]: the best crib score where at least `least` crib letters are tested;
    code = ((o * 2 + feed) * 3 + f) * (longest + 1) + m."""
    n = len(cp)
    slots = np.empty(n, np.int64)
    keys = np.empty(n, np.int64)
    counts = np.zeros((longest + 1, 26), np.int64)
    top = np.zeros(longest + 1, np.int64)
    src = np.empty(srcs.shape[1], np.int64)
    for a in range(srcs.shape[0]):
        for x in range(srcs.shape[1]):
            src[x] = srcs[a, x]
        h, code = -1, 0
        for o in range(2):
            for feed in range(2):
                for f in range(3):
                    for m in range(1, longest + 1):
                        hits, tested = autokey_score(src, c, cp, cv, crib_at, A, S, Z, o, feed, f, m, slots, keys,
                                                     counts, top)
                        if tested >= least and hits > h:
                            h, code = hits, ((o * 2 + feed) * 3 + f) * (longest + 1) + m
        out_hits[a], out_code[a] = h, code


@fast
def screen_raw(y, maxp, cnt, big, raw):
    """Position statistics of one text y (letters 0-25). raw[m] for m = 2..maxp: same-letter pairs
    within the columns of period m (every m-th letter). Returns the same-letter-pair count of
    adjacent bigrams (how often letter pairs repeat)."""
    N = len(y)
    for m in range(2, maxp + 1):
        for x in range(m * 26):
            cnt[x] = 0
        tot = 0
        for j in range(N):
            k = (j % m) * 26 + y[j]
            tot += cnt[k]
            cnt[k] += 1
        raw[m] = tot
    d = 0
    for j in range(N - 1):
        b = y[j] * 26 + y[j + 1]
        d += big[b]
        big[b] += 1
    for j in range(N - 1):
        big[y[j] * 26 + y[j + 1]] = 0
    return d


@fast
def screen_sample(c, count, seed, maxp, out_raw, out_d):
    """The statistics of `count` random reorderings of c, for the null distribution."""
    np.random.seed(seed)
    N = len(c)
    y = c.copy()
    cnt = np.zeros(26 * (maxp + 1), np.int64)
    big = np.zeros(676, np.int64)
    raw = np.zeros(maxp + 1, np.int64)
    for r in range(count):
        for i in range(N - 1, 0, -1):
            j = np.random.randint(0, i + 1)
            y[i], y[j] = y[j], y[i]
        out_d[r] = screen_raw(y, maxp, cnt, big, raw)
        for m in range(maxp + 1):
            out_raw[r, m] = raw[m]


@fast
def screen_score(raw, d, maxp, mean, sd, bmean, bsd):
    """(strongest period z, its period, bigram z) from raw statistics."""
    zbest, mbest = -1e9, 0
    for m in range(2, maxp + 1):
        z = (raw[m] - mean[m]) / sd[m]
        if z > zbest:
            zbest, mbest = z, m
    return zbest, mbest, (d - bmean) / bsd


@fast
def screen_rows(srcs, c, maxp, mean, sd, bmean, bsd, out_z, out_m, out_b):
    """For each arrangement, undo it (y[i] = c[src[i]]) and score the text in between."""
    N = len(c)
    y = np.empty(N, np.int64)
    cnt = np.zeros(26 * (maxp + 1), np.int64)
    big = np.zeros(676, np.int64)
    raw = np.zeros(maxp + 1, np.int64)
    for a in range(srcs.shape[0]):
        for i in range(N):
            y[i] = c[srcs[a, i]]
        d = screen_raw(y, maxp, cnt, big, raw)
        out_z[a], out_m[a], out_b[a] = screen_score(raw, d, maxp, mean, sd, bmean, bsd)


@fast
def screen_null(c, count, seed, maxp, mean, sd, bmean, bsd, out_z, out_b):
    """The two scores for `count` random reorderings of c."""
    np.random.seed(seed)
    N = len(c)
    y = c.copy()
    cnt = np.zeros(26 * (maxp + 1), np.int64)
    big = np.zeros(676, np.int64)
    raw = np.zeros(maxp + 1, np.int64)
    for r in range(count):
        for i in range(N - 1, 0, -1):
            j = np.random.randint(0, i + 1)
            y[i], y[j] = y[j], y[i]
        d = screen_raw(y, maxp, cnt, big, raw)
        z, m, b = screen_score(raw, d, maxp, mean, sd, bmean, bsd)
        out_z[r], out_b[r] = z, b


# Delastelle's ciphers: Four-square, Two-square, Bifid and Trifid. Each key is one array:
# kind 0-2 hold two 5x5 squares (50 letters), kind 3 one square, kind 4 a 27-cell cube.
FOUR, TWO_UP, TWO_SIDE, BIFID, TRIFID = 0, 1, 2, 3, 4
PLAIN25 = np.array([i for i in range(26) if i != 9])


@fast
def undelastelle(c, key, kind, period, pos, p):
    """Decrypt c into p. Returns how many decrypted symbols are not letters (Trifid's 27th)."""
    n = len(c)
    if kind <= TWO_SIDE:
        for i in range(25):
            pos[key[i]] = i
            pos[26 + key[25 + i]] = i
        for i in range(0, n - 1, 2):
            x, y = pos[c[i]], pos[26 + c[i + 1]]  # first letter in square A, second in B
            r1, c2, r2, c1 = x // 5, x % 5, y // 5, y % 5
            if kind == FOUR:
                p[i], p[i + 1] = PLAIN25[r1 * 5 + c1], PLAIN25[r2 * 5 + c2]
            elif kind == TWO_UP:
                p[i], p[i + 1] = key[r1 * 5 + c1], key[25 + r2 * 5 + c2]
            else:
                p[i], p[i + 1] = key[25 + r1 * 5 + c1], key[r2 * 5 + c2]
        return 0
    size = 25 if kind == BIFID else 27
    dims = 2 if kind == BIFID else 3
    for i in range(size):
        pos[key[i]] = i
    step = period if period > 0 else n
    flat = np.empty(dims * step, np.int64)
    bad = 0
    for start in range(0, n, step):
        m = min(step, n - start)
        for j in range(m):
            k = pos[c[start + j]]
            if dims == 2:
                flat[2 * j], flat[2 * j + 1] = k // 5, k % 5
            else:
                flat[3 * j], flat[3 * j + 1], flat[3 * j + 2] = k // 9, k // 3 % 3, k % 3
        for j in range(m):
            if dims == 2:
                v = key[flat[j] * 5 + flat[m + j]]
            else:
                v = key[flat[j] * 9 + flat[m + j] * 3 + flat[2 * m + j]]
            if v > 25:
                v, bad = 23, bad + 1  # score the 27th symbol as X, and charge for it
            p[start + j] = v
    return bad


@fast
def score_delastelle(c, key, kind, period, pos, p, q):
    bad = undelastelle(c, key, kind, period, pos, p)
    return score(p, q) - 3.0 * bad / max(len(c), 1)


@fast
def try_delastelle(c, keys, kind, period, q, out):
    """Score every key of a dictionary attack."""
    p, pos = np.empty(len(c), np.int64), np.zeros(52, np.int64)
    for w in range(len(keys)):
        out[w] = score_delastelle(c, keys[w], kind, period, pos, p, q)


@fast
def anneal_delastelle(c, key, kind, period, q, steps, t0):
    """Swap two cells of one square (or the cube), now and then a whole row or column.
    Mutates key to the best found."""
    p, pos = np.empty(len(c), np.int64), np.zeros(52, np.int64)
    cur, trial = key.copy(), key.copy()
    s = best = score_delastelle(c, cur, kind, period, pos, p, q)
    size = 27 if kind == TRIFID else 25
    halves = 2 if kind <= TWO_SIDE else 1
    for step in range(steps):
        t = t0 * (1 - step / steps) + 1e-5
        trial[:] = cur
        o = size * np.random.randint(halves)
        kind_of_move = np.random.randint(40)
        if kind_of_move < 2 and size == 25:
            i, j = np.random.randint(5), np.random.randint(5)
            for x in range(5):
                if kind_of_move == 0:
                    a, b = o + i * 5 + x, o + j * 5 + x
                else:
                    a, b = o + x * 5 + i, o + x * 5 + j
                trial[a], trial[b] = cur[b], cur[a]
        else:
            a, b = o + np.random.randint(size), o + np.random.randint(size)
            trial[a], trial[b] = cur[b], cur[a]
        s2 = score_delastelle(c, trial, kind, period, pos, p, q)
        if s2 > s or np.random.random() < np.exp((s2 - s) / t):
            cur[:] = trial
            s = s2
            if s > best:
                best = s
                key[:] = cur
    return best


@fast
def pair_ic(c, order, size, p, cnt):
    """Undo a columnar transposition, then the index of coincidence of the letter pairs
    (ADFGVX: each pair is one cell of the square)."""
    uncolumn(c, order, p)
    cnt[:] = 0
    m = len(c) // 2
    for i in range(m):
        cnt[p[2 * i] * size + p[2 * i + 1]] += 1
    t = 0
    for v in cnt:
        t += v * (v - 1)
    return t / max(m * (m - 1), 1)


@fast
def anneal_pairs(c, order, size, steps, t0):
    """Simulated annealing over column orders, by the letter pairs' index of coincidence.
    Mutates order to the best found."""
    k = len(order)
    p, cnt = np.empty(len(c), np.int64), np.zeros(size * size, np.int64)
    cur = order.copy()
    trial = cur.copy()
    s = best = pair_ic(c, cur, size, p, cnt)
    for step in range(steps):
        t = t0 * (1 - step / steps) + 1e-6
        trial[:] = cur
        i, j = np.random.randint(k), np.random.randint(k)
        if np.random.randint(3) == 0 and i != j:  # move one column elsewhere
            v = trial[i]
            if i < j:
                for x in range(i, j):
                    trial[x] = trial[x + 1]
            else:
                for x in range(i, j, -1):
                    trial[x] = trial[x - 1]
            trial[j] = v
        else:
            trial[i], trial[j] = trial[j], trial[i]
        s2 = pair_ic(c, trial, size, p, cnt)
        if s2 > s or np.random.random() < np.exp((s2 - s) / t):
            cur[:] = trial
            s = s2
            if s > best:
                best = s
                order[:] = cur
    return best


@fast
def slot_counts(srcs, cp, longest):
    """How many crib letters share a key slot with an earlier one, for every arrangement and key
    length, with a key applied after moving letters. The extra last row is for a key applied before."""
    rows, n = srcs.shape[0], len(cp)
    count = np.zeros((rows + 1, longest + 1), np.uint8)
    for a in range(rows + 1):
        for m in range(1, longest + 1):
            seen = 0
            for i in range(n):
                bit = 1 << ((cp[i] if a == rows else srcs[a, cp[i]]) % m)
                if seen & bit:
                    count[a, m] += 1
                seen |= bit
    return count


@fast
def slot_index(srcs, cp, c, count, order, m, least):
    """The first three pairs of crib letters that must agree under a key of length m, for each
    arrangement where m needs testing: enough letters share slots, and no multiple of m is tested
    (a key that fits at m fits at every multiple).

    Returns (first, rest, rows). first = (i * n + j) * 676 + x * 26 + y: crib letters i and j share a
    slot, and stand over ciphertext letters x and y. rest holds the next two pairs as
    ((i * n + j), (x * 26 + y)); where there is no such pair it repeats one that always agrees."""
    rows, n, longest = srcs.shape[0], len(cp), count.shape[1] - 1
    first = np.empty(rows, np.int32)
    rest = np.empty((rows, 4), np.uint16)
    which = np.empty(rows, np.int32)
    last = np.empty(m, np.int64)
    got = 0
    for a in range(rows):
        r = rows if order == 0 else a
        if count[r, m] < least:
            continue
        multiple = False
        for k in range(2 * m, longest + 1, m):
            if count[r, k] >= least:
                multiple = True
        if multiple:
            continue
        last[:] = -1
        first[got] = 0
        rest[got, :] = 0
        k = 0
        for j in range(n):
            s = (cp[j] if order == 0 else srcs[a, cp[j]]) % m
            i = last[s]
            last[s] = j
            if i >= 0 and k < 3:
                ij = i * n + j
                xy = c[srcs[a, cp[i]]] * 26 + c[srcs[a, cp[j]]]
                if k == 0:
                    first[got] = ij * 676 + xy
                else:
                    rest[got, 2 * k - 2], rest[got, 2 * k - 1] = ij, xy
                k += 1
        which[got] = a
        got += 1
    return first[:got], rest[:got], which[:got]


@fast
def _agrees(keys, slots_of, m, last):
    """Whether crib letters that share a slot of a key of length m all need the same key letter."""
    last[:m] = -1
    for i in range(len(keys)):
        s = slots_of[i] % m
        if last[s] >= 0 and last[s] != keys[i]:
            return False
        last[s] = keys[i]
    return True


@fast
def index_full(srcs, cp, c, count, order, m, least, groups, starts, rest, which, cpos, cv, out, found):
    """Every full match among the arrangements in one slot_index, for each pair of alphabets.

    groups: the distinct values of first; entries starts[g]:starts[g + 1] have groups[g].
    cpos[q]: position of each letter in pair q's cipher alphabet; cv[q]: the crib letters' positions
    in its plain alphabet. Adds (q, arrangement, order, family, key length) to out and returns the
    new count, which may be more than out holds. Variant Beaufort is left out: with a mixed alphabet
    it is Vigenere with the key negated."""
    n, Q = len(cp), cpos.shape[0]
    cd = np.empty((Q, 676), np.uint8)  # difference between two cipher letters
    pd = np.empty((Q, 2, n * n), np.uint8)  # the difference two crib letters need: Vigenere, Beaufort
    for q in range(Q):
        for x in range(26):
            for y in range(26):
                cd[q, x * 26 + y] = (cpos[q, x] - cpos[q, y]) % 26
        for i in range(n):
            for j in range(n):
                pd[q, 0, i * n + j] = (cv[q, i] - cv[q, j]) % 26
                pd[q, 1, i * n + j] = (cv[q, j] - cv[q, i]) % 26
    keys, slots, last = np.empty(n, np.int64), np.empty(n, np.int64), np.empty(m, np.int64)
    for g in range(len(groups)):
        ij, xy = groups[g] // 676, groups[g] % 676
        for q in range(Q):
            d = cd[q, xy]
            for fam in range(2):
                if d != pd[q, fam, ij]:
                    continue
                for e in range(starts[g], starts[g + 1]):
                    if cd[q, rest[e, 1]] != pd[q, fam, rest[e, 0]] or cd[q, rest[e, 3]] != pd[q, fam, rest[e, 2]]:
                        continue
                    a = which[e]
                    for i in range(n):
                        at = srcs[a, cp[i]]
                        keys[i] = need_key(cpos[q, c[at]], cv[q, i], fam)
                        slots[i] = cp[i] if order == 0 else at
                    if not _agrees(keys, slots, m, last):
                        continue
                    r = srcs.shape[0] if order == 0 else a
                    for k in range(1, m + 1):  # shorter keys that repeat to give this one
                        if m % k == 0 and count[r, k] >= least and _agrees(keys, slots, k, last):
                            if found < len(out):
                                out[found, 0], out[found, 1], out[found, 2], out[found, 3], out[found, 4] = q, a, order, fam, k
                            found += 1
    return found
