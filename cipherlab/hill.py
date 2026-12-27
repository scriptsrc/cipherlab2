"""Hill ciphers: blocks of n letters multiplied by an n x n matrix, mod 26, tested exactly.

Wherever a whole block of plaintext is known, each row of the matrix must turn that block
into the matching cipher letter. Each row is found on its own by trying all 26^n rows, so
every 2x2, 3x3 and 4x4 matrix is covered at once, in seconds. Blocks may start at any
offset (in case the first block isn't at letter 1), letters may be numbered in the ordinary
or KRYPTOS order, and the matrix may act either way (C = K P to encipher, or P = K C).

A wrong model passes each extra block-row check with chance about 1 in 26, so a full
match means something only when the cribs hold more whole blocks than the block size.
"""
import itertools

import numpy as np

from . import ciphers as C, cribs as X, lang as L
from .hunt import Finding

SPACE = "Hill"
SIZES = (2, 3, 4)
ALPHABETS = ("", "KRYPTOS")
WAYS = ("enciphering C = K P", "deciphering P = K C")


def blocks(known, n, offset, length):
    """Starts of blocks whose every letter is known."""
    return [s for s in range(offset, length - n + 1, n) if all(p in known for p in range(s, s + n))]


def rows(n):
    return np.array(list(itertools.product(range(26), repeat=n)), np.int64)


def _det(m):
    """Exact integer determinant, by cofactors (matrices here are at most 4x4)."""
    if len(m) == 1:
        return int(m[0][0])
    return sum((-1) ** j * int(m[0][j]) * _det([row[:j] + row[j + 1:] for row in m[1:]]) for j in range(len(m)))


def inverse(m):
    """Inverse of an integer matrix mod 26 (adjugate over determinant), or None."""
    m = [[int(x) % 26 for x in row] for row in np.asarray(m)]
    n, d = len(m), _det(m) % 26
    if np.gcd(d, 26) != 1:
        return None
    if n == 1:
        return np.array([[pow(d, -1, 26)]], np.int64)
    d_inv = pow(d, -1, 26)
    adj = [[(-1) ** (i + j) * _det([r[:i] + r[i + 1:] for k, r in enumerate(m) if k != j]) for j in range(n)]
           for i in range(n)]
    return (np.array(adj, np.int64) * d_inv) % 26


def search(text, cribs, sizes=SIZES):
    c_letters = L.letters(text).astype(np.int64)
    n_text = len(c_letters)
    known = X.letters_at(cribs)
    out = []
    for n in sizes:
        cand = rows(n)
        for alphabet in ALPHABETS:
            s = C.keyed_alphabet(alphabet)
            pos = np.array([s.index(chr(65 + i)) for i in range(26)], np.int64)
            ca = pos[c_letters]
            pa = {p: int(pos[v]) for p, v in known.items()}
            for offset in range(n):
                starts = blocks(known, n, offset, n_text)
                b = len(starts)
                if b <= n:
                    continue
                P = np.array([[pa[s0 + i] for i in range(n)] for s0 in starts], np.int64)
                Cb = np.array([[ca[s0 + i] for i in range(n)] for s0 in starts], np.int64)
                tried = float(len(sizes) * len(ALPHABETS) * n * len(WAYS))
                for way, (src, dst) in enumerate(((P, Cb), (Cb, P))):
                    # for output row j: which candidate rows map every source block to dst[:, j]
                    prod = (cand @ src.T) % 26  # candidates x blocks
                    good = [np.nonzero((prod == dst[:, j]).all(1))[0] for j in range(n)]
                    hits = sum(int((prod == dst[:, j]).sum(1).max()) for j in range(n))
                    total = n * b
                    model = (f"{n}x{n} matrix, {WAYS[way]}, blocks from letter {offset + 1}, "
                             f"{alphabet or 'ordinary'} alphabet ({b} known blocks)")
                    f = Finding(SPACE, model, hits, total, n * (b - n), tried,
                                params={"size": n, "way": way, "offset": offset, "alphabet": alphabet})
                    if f.full:
                        f.text, f.params["matrix"] = _decrypt(ca, n, offset, way, [cand[g] for g in good], s)
                        if f.text is None:
                            f.text = "(no invertible matrix fits, so this can't decipher)"
                    out.append(f)
    return out


def _decrypt(ca, n, offset, way, options, s):
    """Pick one invertible matrix from the fitting rows (the first found) and decipher."""
    for combo in itertools.islice(itertools.product(*options), 2000):
        k = np.array(combo, np.int64)
        dec = inverse(k) if way == 0 else k  # way 0: C = K P, so P = K^-1 C
        if dec is None or (way == 1 and inverse(k) is None):
            continue
        out = ca.copy()
        for s0 in range(offset, len(ca) - n + 1, n):
            out[s0:s0 + n] = (dec @ ca[s0:s0 + n]) % 26
        return "".join(s[x] for x in out), k.tolist()
    return None, None


def report(text, cribs):
    found = search(text, cribs)
    strong = sorted((f for f in found if f.full and f.chance < 1), key=lambda f: f.chance)
    luck = [f for f in found if f.full and f.chance >= 1]
    lines = [f"{SPACE} search: every {', '.join(f'{n}x{n}' for n in SIZES)} matrix, both alphabets, both directions, "
             "every block offset.", "", f"Full matches unlikely to be luck: {len(strong)}"]
    for f in strong:
        lines += ["  " + f.line(), "      " + f.text]
    lines += [f"Full matches explained by luck: {len(luck)}", "",
              "Each setting: block-row checks passed (a wrong model passes each about 1 time in 26):"]
    lines += ["  " + f.line() for f in sorted(found, key=lambda f: -f.hits / f.known)]
    skipped = [n for n in SIZES if not any(f.params["size"] == n for f in found)]
    if skipped:
        lines.append(f"Untestable: {', '.join(f'{n}x{n}' for n in skipped)} (the cribs hold too few whole blocks).")
    return "\n".join(lines)
