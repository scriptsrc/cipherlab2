"""Ciphers that write each letter as its row and column in a square: the Nihilist cipher and
ADFGVX. Once the numbers or letter pairs are lined up, each square cell stands for one letter,
so what is left is a simple substitution."""
import itertools, math, zlib

import numpy as np

from . import kernels as K, lang as L


def nihilist_numbers(raw):
    """The numbers of a Nihilist ciphertext, or None. Each is a sum of two numbers 11-55
    whose digits are 1-5, so both digits of the sum are 2-10: 22 to 110, never ending in 1."""
    parts = raw.split()
    if len(parts) < 20 or not all(p.isdigit() and 2 <= len(p) <= 3 for p in parts):
        return None
    x = np.array([int(p) for p in parts], np.int64)
    if x.min() < 22 or x.max() > 110 or (x % 10 == 1).any():
        return None
    return x


def _split(x):
    col = np.where(x % 10 == 0, 10, x % 10)
    return (x - col) // 10, col


def nihilist_period(x, longest=20):
    """The shortest key length that explains every number: within each key position the
    rows and columns can only span 1 to 5, so each spans at most 4. None if none does."""
    rows, cols = _split(x)
    for m in range(1, min(longest, len(x) // 5) + 1):
        if all(np.ptp(rows[i::m]) <= 4 and np.ptp(cols[i::m]) <= 4 for i in range(m)):
            return m
    return None


def _key_options(x, m):
    """For each key position, the key cells (row, column) that keep every plain cell in the square."""
    rows, cols = _split(x)
    out = []
    for i in range(m):
        r, c = rows[i::m], cols[i::m]
        rs = [k for k in range(1, 6) if r.min() - k >= 1 and r.max() - k <= 5]
        cs = [k for k in range(1, 6) if c.min() - k >= 1 and c.max() - k <= 5]
        out.append([(a, b) for a in rs for b in cs])
    return out


def ic(a, size):
    cnt = np.bincount(a, minlength=size)
    n = len(a)
    return float((cnt * (cnt - 1)).sum() / max(n * (n - 1), 1))


def solve_cells(cells, lang, stop, tries=60):
    """Each cell number stands for one letter: solve it as a simple substitution.
    Cell numbers must be below 26. Returns (score, key: cell -> letter)."""
    q, by_lang = L.QUAD[lang], np.argsort(-L.UNI[lang])
    start = np.empty(26, np.int64)
    start[np.argsort(-np.bincount(cells, minlength=26), kind="stable")] = by_lang
    best, key, hits = -99.0, start, 0
    for i in range(tries):
        if stop.is_set():
            break
        k = (start if i % 3 == 0 else key).copy()
        s = K.climb_substitution(cells, k, q, 0 if i == 0 else 4 + i % 9)
        if s > best + 1e-4:
            best, key, hits = s, k.copy(), 0
        elif s > best - 1e-4:
            hits += 1
            if hits >= 8:
                break
    return best, key


def _judge(r, solver, cipher, key_text, lang, arr, keybits, how):
    from .solvers import _cand

    found = _cand(r, solver, cipher, key_text, lang, arr, keybits, how, keep_layout=False)
    found.confidence = min(found.confidence, max(0, min(1, (L.word_score(arr, lang)[0] + 1.4) / 0.3)))
    return found


def _square_text(key, cells, size, labels):
    """The square as far as the text shows it: cells never used are dots."""
    used = set(int(c) for c in cells)
    grid = ["".join(L.to_text([key[i]]) if i in used else "·" for i in range(r * size, r * size + size)) for r in range(size)]
    head = "     " + "   " + " ".join(labels)
    return "\n" + head + "\n" + "\n".join(f"     {labels[i]}  " + " ".join(row) for i, row in enumerate(grid))


def nihilist(r, lang, hints, stop):
    x = r.numbers
    if x is None:
        return
    m = nihilist_period(x)
    if m is None:
        return
    options = _key_options(x, m)
    rows, cols = _split(x)
    combos = list(itertools.islice(itertools.product(*options), 4096))

    def cells_for(combo):
        kr = np.array([a for a, _ in combo], np.int64)[np.arange(len(x)) % m]
        kc = np.array([b for _, b in combo], np.int64)[np.arange(len(x)) % m]
        return ((rows - kr - 1) * 5 + cols - kc - 1).astype(np.int64)

    # A wrong key cell shifts its column's letters to other cells, which mixes alphabets
    # and lowers the index of coincidence. Solve the likeliest few.
    ranked = sorted(combos, key=lambda c: -ic(cells_for(c), 25))[:4]
    best = -math.inf
    for combo in ranked:
        cells = cells_for(combo)
        s, key = solve_cells(cells, lang, stop)
        if s <= best:
            continue
        best = s
        used = set(int(c) for c in cells)
        word = "".join(L.to_text([key[(a - 1) * 5 + b - 1]]) if (a - 1) * 5 + b - 1 in used else "?" for a, b in combo)
        numbers = " ".join(f"{a}{b}" for a, b in combo)
        yield _judge(r, "nihilist", f"Nihilist, {m}-letter key", f"{word} (numbers {numbers})" +
                     _square_text(key, cells, 5, "12345"), lang, key[cells], 88.4 + 4.7 * m,
                     f"Every number is a letter's row and column plus the key's. Within each of the {m} key positions the "
                     "rows and columns vary by at most 4, which gives the key length, and their smallest and largest values "
                     "pin down the key's own row and column. Taking the key away leaves each letter as a cell of the "
                     "square: a simple substitution, solved like the others.")
        if stop.is_set():
            return


ADFGVX = "ADFGVX"


def adfgvx_shape(raw):
    """True if the text is only the letters A D F G V X (or A D F G X), in whole pairs."""
    s = "".join(raw.split()).upper()
    return len(s) >= 40 and len(s) % 2 == 0 and set(s) <= set(ADFGVX) and len(set(s)) >= 4


def adfgvx_letters(r):
    """The ciphertext as 0-5 (A D F G V X), or None if it isn't one."""
    if not adfgvx_shape(r.raw):
        return None
    return np.array([ADFGVX.index(ch) for ch in L.to_text(r.arr)], np.int64)


def _cells(c, order, size):
    p = np.empty(len(c), np.int64)
    K.uncolumn(c, order, p)
    return p[0::2] * size + p[1::2]


def _relabel(cells):
    """Number the cells commonest first, so a substitution key of 26 fits. ADFGVX has 36
    cells; any past the 26th (digits, mostly) share the last number. Returns (numbers, cells by rank)."""
    names, inv, cnt = np.unique(cells, return_inverse=True, return_counts=True)
    rank = np.empty(len(names), np.int64)
    rank[np.argsort(-cnt, kind="stable")] = np.arange(len(names))
    return np.minimum(rank[inv], 25).astype(np.int64), names[np.argsort(-cnt, kind="stable")]


def _widths(c, size, q, rng, stop, widest=20):
    """For each width, the column order whose letter pairs repeat most. The right order makes
    the pairs into one alphabet's letters, so their index of coincidence jumps to the language's."""
    found = []
    for k in range(2, min(widest, len(c) // 4) + 1):
        if stop.is_set():
            break
        best, top = -1.0, None
        for _ in range(4):
            order = rng.permutation(k).astype(np.int64)
            s = K.anneal_pairs(c, order, size, 20_000, 0.002)
            if s > best:
                best, top = s, order.copy()
        found.append((best, k, top))
    return found


def _pair_orders(order, limit=720):
    """With an even width, each letter's two halves sit in neighbouring columns, so the
    pairs' statistics can't tell which pair of columns came first. Try every order of the pairs."""
    k = len(order)
    if k % 2:
        return [order]
    out = []
    for perm in itertools.islice(itertools.permutations(range(k // 2)), limit):
        out.append(np.array([2 * perm[j // 2] + j % 2 for j in order], np.int64))
    return out


def adfgvx(r, lang, hints, stop):
    c = adfgvx_letters(r)
    if c is None:
        return
    size = 6 if 4 in c else 5  # ADFGX has no V
    heads = ADFGVX if size == 6 else "ADFGX"
    if size == 5:
        c = np.array([heads.index(ADFGVX[v]) for v in c], np.int64)
    q, rng = L.QUAD[lang], np.random.default_rng(zlib.crc32(lang.encode()))
    widths = _widths(c, size, q, rng, stop)
    if not widths:
        return
    top_ic = max(s for s, _, _ in widths)
    # Multiples of the right width also line the pairs up, so take the narrowest that does about as well.
    shortlist = [w for w in widths if w[0] >= top_ic - 0.004][:3]
    best = -math.inf
    for s, k, order in shortlist:
        tried = []
        for o in _pair_orders(order):
            if stop.is_set():
                return
            cells, _ = _relabel(_cells(c, o, size))
            tried.append((solve_cells(cells, lang, stop, tries=3)[0], o))
        v, o = max(tried, key=lambda t: t[0])
        raw_cells = _cells(c, o, size)
        cells, names = _relabel(raw_cells)
        v, key = solve_cells(cells, lang, stop)
        if v <= best:
            continue
        best = v
        full = np.zeros(size * size, np.int64)
        full[names] = key[np.minimum(np.arange(len(names)), 25)]
        read = "-".join(str(int(x) + 1) for x in o)
        how = (f"Tried every number of columns up to 20, shuffling the column order until the letter pairs repeated most "
               f"(index of coincidence {s:.3f}; a language gives about 0.07). {k} columns did best"
               + (", and every order of their pairs was tried" if k % 2 == 0 else "") +
               ". Each pair is then one cell of the square, so the rest is a simple substitution."
               + (" With an even number of columns, the square's rows and columns can't be told apart, so it may be "
                  "shown flipped corner to corner." if k % 2 == 0 else ""))
        yield _judge(r, "adfgvx", ("ADFGVX" if size == 6 else "ADFGX") + f", {k} columns", f"read order {read}" +
                     _square_text(full, raw_cells, size, heads), lang, key[cells],
                     math.log2(math.factorial(k)) + 88.4, how)


SOLVERS = {"nihilist": nihilist, "adfgvx": adfgvx}
TITLES = {"nihilist": "Nihilist substitution", "adfgvx": "ADFGVX"}
