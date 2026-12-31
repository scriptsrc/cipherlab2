"""Encryption, used by the practice samples and the tests."""
import numpy as np
from .lang import fold, letters, to_text


def substitute(text, key):
    """Letterwise substitution that keeps spaces and punctuation."""
    return "".join(key[ord(c) - 65] if "A" <= c <= "Z" else c for c in fold(text))


def caesar(text, shift):
    return substitute(text, [chr((i + shift) % 26 + 65) for i in range(26)])


def affine(text, a, b):
    return substitute(text, [chr((a * i + b) % 26 + 65) for i in range(26)])


def keyed_alphabet(word):
    return "".join(dict.fromkeys([c for c in fold(word) if "A" <= c <= "Z"] + [chr(65 + i) for i in range(26)]))


def vigenere(text, key, alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZ", beaufort=False, decrypt=False):
    """Beaufort undoes itself, so decrypt only matters for Vigenère."""
    out, i = [], 0
    for c in fold(text):
        if "A" <= c <= "Z":
            k, p = alphabet.index(key[i % len(key)]), alphabet.index(c)
            c = alphabet[(k - p if beaufort else p - k if decrypt else p + k) % 26]
            i += 1
        out.append(c)
    return "".join(out)


def key_order(word):
    """Columns in the order they are read off: ZEBRA -> [4, 2, 1, 3, 0]."""
    return sorted(range(len(word)), key=lambda i: (word[i], i))


def columnar(text, word):
    s = to_text(letters(text))
    return "".join(s[c :: len(word)] for c in key_order(word))


def rail_indices(n, rails, offset=0):
    period = max(1, 2 * rails - 2)
    row = [min((i + offset) % period, period - (i + offset) % period) for i in range(n)]
    return np.array(sorted(range(n), key=lambda i: (row[i], i)), np.int64)


def rail_fence(text, rails, offset=0):
    a = letters(text)
    return to_text(a[rail_indices(len(a), rails, offset)])


def homophonic(text, table, seed=0):
    """Each letter becomes one of its several symbols, picked at random."""
    rng = np.random.default_rng(seed)
    return " ".join(str(rng.choice(table[c])) for c in to_text(letters(text)))


def number_table(uni, size=52, seed=0):
    """Two-digit numbers shared out so common letters get more of them."""
    numbers = [f"{i:02d}" for i in np.random.default_rng(seed).permutation(np.arange(1, 100))[:size]]
    share = np.ones(26, int)
    while share.sum() < size:
        share[np.argmax(uni / share)] += 1
    it = iter(numbers)
    return {chr(65 + i): [next(it) for _ in range(n)] for i, n in enumerate(share)}


# The Zodiac's symbols: 24 stand-ins in the style of his hand-drawn ones. The real 340,
# solved in 2020, was a homophonic substitution plus a diagonal transposition; Cipherlab
# simplifies it by hiding each letter among pairs of these symbols instead of single ones.
ZODIAC24 = "0123456789!?()#@%&*+=/:,"


def zodiac_table(uni, size=52, seed=0):
    """Symbol pairs shared out so common letters get more of them, each pair to one letter."""
    pairs = [ZODIAC24[i] + ZODIAC24[j] for i in range(24) for j in range(24)]
    symbols = [str(p) for p in np.random.default_rng(seed).permutation(np.array(pairs))[:size]]
    share = np.ones(26, int)
    while share.sum() < size:
        share[np.argmax(uni / share)] += 1
    it = iter(symbols)
    return {chr(65 + i): [next(it) for _ in range(n)] for i, n in enumerate(share)}


def diagonal_indices(n, width):
    """Cells of a row-by-row grid, in the order read off along its diagonals."""
    return np.array(sorted(range(n), key=lambda i: (i // width + i % width, i // width)), np.int64)


def z340(text, table, width, seed=0):
    """The Zodiac's second cipher, simplified: the real 340 was a homophonic substitution
    plus a diagonal transposition, solved in 2020. Here each letter becomes one of several
    symbol pairs instead of single symbols, and the pairs are read off in one plain
    diagonal reading of a `width`-column grid."""
    rng = np.random.default_rng(seed)
    syms = [str(rng.choice(table[c])) for c in to_text(letters(text))]
    order = diagonal_indices(len(syms), width)
    return "".join(syms[i] for i in order)


def unz340(cipher, table, width):
    """Undo z340: the diagonals first, then each symbol pair back to its letter."""
    back = {sym: c for c, syms in table.items() for sym in syms}
    n = len(cipher) // 2
    order = diagonal_indices(n, width)
    s = [""] * n
    for j, i in enumerate(order):
        s[i] = cipher[2 * j : 2 * j + 2]
    return "".join(back[sym] for sym in s)


def z340_shape(raw):
    """True when raw looks like z340: pairs of the Zodiac's 24 stand-in symbols,
    long enough for the diagonals to be read back and attacked.

    Times, dates and percentages are written with the same digits and a few of the
    marks, so they reach the character set too; but a table of them uses far fewer
    symbols than a real 340, which at this length uses nearly all 24."""
    items = [c for c in raw if not c.isspace()]
    return (len(items) >= 120 and len(items) % 2 == 0
            and set(items) <= set(ZODIAC24) and len(set(items)) >= 16)


def playfair_square(word):
    """25 letters, row by row. I and J share a cell."""
    return keyed_alphabet(fold(word).replace("J", "I")).replace("J", "")


def playfair(text, word, decrypt=False):
    sq, s = playfair_square(word), to_text(letters(text)).replace("J", "I")
    if not decrypt:  # split doubled letters with X and pad to an even length
        out = ""
        for c in s:
            if len(out) % 2 and out[-1] == c:
                out += "Q" if c == "X" else "X"
            out += c
        s = out + ("X" if out[-1:] != "X" else "Q") * (len(out) % 2)
    d, res = -1 if decrypt else 1, []
    for a, b in zip(s[::2], s[1::2]):
        (r1, c1), (r2, c2) = divmod(sq.index(a), 5), divmod(sq.index(b), 5)
        if a == b:
            pass  # a doubled pair can only be an operator's shortcut: leave it as it is
        elif r1 == r2:
            c1, c2 = (c1 + d) % 5, (c2 + d) % 5
        elif c1 == c2:
            r1, r2 = (r1 + d) % 5, (r2 + d) % 5
        else:
            c1, c2 = c2, c1
        res += [sq[r1 * 5 + c1], sq[r2 * 5 + c2]]
    return "".join(res)


def xor(data: bytes, key: bytes) -> bytes:
    return bytes(b ^ key[i % len(key)] for i, b in enumerate(data))


# Squares and cubes. A square is 25 letters written row by row (I and J share a cell
# unless the square leaves out another letter); a cube is 27 symbols, layer by layer.
ALPHA25 = "ABCDEFGHIKLMNOPQRSTUVWXYZ"


def _pairs(text, square, pad="X"):
    """Letters that fit the square, padded to whole pairs."""
    s = "".join(c if c in square else "I" if c == "J" else "" for c in to_text(letters(text)))
    return s + pad * (len(s) % 2)


def four_square(text, upper_right, lower_left, decrypt=False, plain=ALPHA25):
    """Delastelle's four squares: plain letters are found in the two plain squares, and the
    cipher letters sit at the other corners of their rectangle, in the two keyed squares."""
    a, b = (upper_right, lower_left) if decrypt else (plain, plain)
    x, y = (plain, plain) if decrypt else (upper_right, lower_left)
    out = []
    s = _pairs(text, plain if not decrypt else upper_right)
    for p, q in zip(s[::2], s[1::2]):
        (r1, c1), (r2, c2) = divmod(a.index(p), 5), divmod(b.index(q), 5)
        out += [x[r1 * 5 + c2], y[r2 * 5 + c1]]
    return "".join(out)


def two_square(text, first, second, horizontal=False, decrypt=False):
    """Two keyed squares, one above the other (or side by side). The first plain letter is
    found in the first square, the second in the second, and the cipher letters are the
    rectangle's other corners. Upright, a pair in one column is left as it is; side by side,
    a pair in one row is reversed. Both ways round, encrypting twice gives the text back."""
    out = []
    s = _pairs(text, first)
    for p, q in zip(s[::2], s[1::2]):
        if decrypt and horizontal:
            p, q = q, p
        (r1, c1), (r2, c2) = divmod(first.index(p), 5), divmod(second.index(q), 5)
        u, v = first[r1 * 5 + c2], second[r2 * 5 + c1]
        out += [v, u] if horizontal and not decrypt else [u, v]
    return "".join(out)


def bifid(text, square, period=0, decrypt=False):
    """Delastelle's Bifid: each letter becomes a row and a column; within each block of
    `period` letters (0: the whole text) the rows are written out, then the columns, and
    the numbers are read back in pairs."""
    s = "".join(c if c in square else "I" if c == "J" else "" for c in to_text(letters(text)))
    out, step = [], period or max(len(s), 1)
    for i in range(0, len(s), step):
        block = s[i : i + step]
        coords = [divmod(square.index(c), 5) for c in block]
        if decrypt:
            flat = [x for rc in coords for x in rc]
            out += [square[r * 5 + c] for r, c in zip(flat[: len(block)], flat[len(block) :])]
        else:
            flat = [r for r, _ in coords] + [c for _, c in coords]
            out += [square[flat[j] * 5 + flat[j + 1]] for j in range(0, len(flat), 2)]
    return "".join(out)


def trifid_cube(word):
    return keyed_alphabet(word) + "+"


def trifid(text, cube, period=5, decrypt=False):
    """Delastelle's Trifid: the same idea in three dimensions. Each symbol is a layer, row
    and column of a 27-cell cube, so ciphertext may contain the 27th symbol, +."""
    s = "".join(c for c in fold(text) if c in cube)
    out, step = [], period or max(len(s), 1)
    for i in range(0, len(s), step):
        block = s[i : i + step]
        coords = [(k // 9, k // 3 % 3, k % 3) for k in map(cube.index, block)]
        if decrypt:
            flat = [x for t in coords for x in t]
            n = len(block)
            out += [cube[flat[j] * 9 + flat[n + j] * 3 + flat[2 * n + j]] for j in range(n)]
        else:
            flat = [t[d] for d in range(3) for t in coords]
            out += [cube[flat[j] * 9 + flat[j + 1] * 3 + flat[j + 2]] for j in range(0, len(flat), 3)]
    return "".join(out)


def nihilist(text, square, key):
    """The Russian Nihilists' cipher (1880s): each letter becomes its row and column in a
    5x5 square, as a two-digit number, and the key's numbers are added in ordinary sums."""
    num = lambda c: (square.index(c) // 5 + 1) * 10 + square.index(c) % 5 + 1
    s = "".join(c if c in square else "I" if c == "J" else "" for c in to_text(letters(text)))
    k = [num(c if c in square else "I") for c in to_text(letters(key))]
    return " ".join(str(num(c) + k[i % len(k)]) for i, c in enumerate(s))


def unnihilist(numbers, square, key):
    num = lambda c: (square.index(c) // 5 + 1) * 10 + square.index(c) % 5 + 1
    k = [num(c if c in square else "I") for c in to_text(letters(key))]
    out = []
    for i, x in enumerate(int(t) for t in numbers.split()):
        v = x - k[i % len(k)]
        out.append(square[(v // 10 - 1) * 5 + v % 10 - 1])
    return "".join(out)


def adfgvx_square(word):
    """36 cells: the keyword's letters, each of A-J followed by its digit (A1 ... J0), then the rest."""
    out = []
    for c in keyed_alphabet(word):
        out.append(c)
        if c <= "J":
            out.append("1234567890"["ABCDEFGHIJ".index(c)])
    return "".join(out)


def adfgvx(text, square, word, decrypt=False):
    """The German army's field cipher of 1918: each symbol becomes two of A D F G V X (row
    and column of a 6x6 square, or A D F G X and 5x5), then a columnar transposition."""
    heads = "ADFGVX" if len(square) == 36 else "ADFGX"
    size = len(heads)
    order = key_order(fold(word))
    if not decrypt:
        s = "".join(c for c in fold(text) if c in square or (c == "J" and size == 5))
        s = s.replace("J", "I") if size == 5 else s
        pairs = "".join(heads[square.index(c) // size] + heads[square.index(c) % size] for c in s)
        return "".join(pairs[c :: len(word)] for c in order)
    s = "".join(c for c in fold(text) if c in heads)
    n, w = len(s), len(word)
    lengths = [len(range(c, n, w)) for c in range(w)]
    grid, at = [None] * w, 0
    for c in order:
        grid[c], at = s[at : at + lengths[c]], at + lengths[c]
    pairs = "".join(grid[i % w][i // w] for i in range(n))
    return "".join(square[heads.index(a) * size + heads.index(b)] for a, b in zip(pairs[::2], pairs[1::2]))
