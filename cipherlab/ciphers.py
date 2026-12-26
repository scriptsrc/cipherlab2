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
