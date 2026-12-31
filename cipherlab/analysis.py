"""Look at a ciphertext and say what it might be, and why."""
import math, re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from . import ciphers as C, cribs as X, encodings, lang as L, polybius

RANDOM_IC = 1 / 26


@dataclass
class Suggestion:
    solver: str
    title: str
    weight: float  # 0-1: how strongly the evidence points here
    why: str

    @property
    def strength(self):
        return "strong" if self.weight >= 0.65 else "possible" if self.weight >= 0.3 else "long shot"


@dataclass
class Report:
    raw: str
    text: str  # as the letter solvers see it (symbols mapped to letters)
    arr: np.ndarray
    symbols: dict = field(default_factory=dict)  # symbol -> stand-in letter
    tokens: np.ndarray | None = None  # more than 26 symbols: each position as a symbol number
    numbers: np.ndarray | None = None  # a Nihilist cipher's numbers
    names: list = field(default_factory=list)  # symbol number -> how it is written
    layers: list = field(default_factory=list)
    data: bytes | None = None  # unreadable bytes, for XOR
    freq: np.ndarray = None
    ic: float = 0.0
    periodic: list = field(default_factory=list)  # (period, ic)
    period: int | None = None
    repeats: list = field(default_factory=list)  # (chunk, [positions])
    natural: tuple = ("en", 0.0)  # similarity of the letter counts to a language as they stand
    shifted: tuple = ("en", 0, 0.0)  # language, Caesar shift, similarity
    facts: list = field(default_factory=list)
    suggestions: list = field(default_factory=list)
    cribs: list = field(default_factory=list)  # known plaintext that fits this text
    crib_facts: list = field(default_factory=list)  # what the cribs prove, or why they can't be used


def ic(a):
    n = len(a)
    if n < 2:
        return 0.0
    c = np.bincount(a, minlength=26)
    return float((c * (c - 1)).sum() / (n * (n - 1)))


def cosine(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 0.0


def periodic_ic(a, longest=20):
    """Average IC of every p-th letter. Peaks at the key length of a repeating key."""
    out = []
    for p in range(1, min(longest, len(a) // 6) + 1):
        out.append((p, float(np.mean([ic(a[i::p]) for i in range(p)]))))
    return out


def find_repeats(s, size=3):
    seen = {}
    for i in range(len(s) - size + 1):
        seen.setdefault(s[i : i + size], []).append(i)
    return sorted(((k, v) for k, v in seen.items() if len(v) > 1), key=lambda t: -len(t[1]))


def _best_period(per, n):
    """The shortest period whose IC stands clear of what chance would produce."""
    best, best_z = None, 2.5
    for p, v in per[1:]:
        pairs = p * (n / p) * (n / p - 1) / 2
        z = (v - RANDOM_IC) / math.sqrt(2 * RANDOM_IC * (1 - RANDOM_IC) / 2 / max(pairs, 1))
        if v > max(0.052, per[0][1] + 0.012) and z > best_z and (best is None or p % best or z > best_z * 1.6):
            best, best_z = p, z
    return best


def tokenize(raw):
    """Split into symbols when there are too many kinds for one letter each.

    Returns (symbol numbers, symbol names) with the commonest first, or None."""
    parts = raw.split()
    if len(parts) >= 30 and all(p.isdigit() for p in parts) and len({len(p) for p in parts}) <= 3:
        items = parts
    else:
        items = [c for c in raw if not c.isspace()]
        ascii_letters = [c for c in items if c.isascii() and c.isalpha()]
        # Ordinary writing also has many characters: capitals, punctuation. It is
        # nearly all letters, with capitals only after a space.
        inner = sum(a.isalpha() and b.isalpha() and b.isupper() and a.islower() for a, b in zip(raw, raw[1:]))
        if len(ascii_letters) > 0.8 * len(items) and inner < 0.05 * len(items):
            return None
        if len(ascii_letters) > 0.5 * len(items) and raw.count(" ") > 0.08 * len(raw):
            return None  # words with spaces and symbols: more like code or notes than a cipher
    names = [s for s, _ in Counter(items).most_common()]
    if not 26 < len(names) <= 120 or len(items) < 1.5 * len(names):
        return None
    number = {s: i for i, s in enumerate(names)}
    return np.array([number[s] for s in items], np.int64), names


def analyze(raw: str, only_lang=None, cribs="") -> Report:
    r = _analyze(raw, only_lang)
    if cribs.strip():
        _use_cribs(r, cribs)
    return r


def _use_cribs(r, text):
    try:
        found = X.parse(text)
    except ValueError as e:
        r.crib_facts.append(str(e))
        return
    if r.tokens is not None or r.layers or r.symbols:
        r.crib_facts.append("Known plaintext is only used on texts written in the letters A–Z.")
        return
    problems = X.fits(found, len(r.arr))
    if problems:
        r.crib_facts += problems
        return
    r.cribs, r.crib_facts = found, X.analyse(r.arr, found)
    if X.transposition_shortfall(r.arr, found):
        for s in r.suggestions:
            if s.solver in ("columnar", "rail", "turning"):
                s.weight = min(s.weight, 0.02)
                s.why = "Ruled out: the known plaintext needs letters the ciphertext doesn't have, and a transposition only moves letters."
    r.suggestions.append(Suggestion("cribkey", "Keyword vs known plaintext", 0.7,
        "Tries every dictionary word as a repeating key, from every starting letter, with several alphabets. Only the "
        "known letters are checked, so it works on texts far too short for statistics."))
    r.suggestions.append(Suggestion("cribmodels", "Exact models vs known plaintext", 0.68,
        "Autokey, running keys from the Kryptos texts, Berlin clock keys, and turned grids or rail fences followed by a "
        "repeating key. Each is tested exactly against the known letters, so a model that fails is ruled out."))
    r.suggestions.sort(key=lambda x: -x.weight)


def _analyze(raw: str, only_lang=None) -> Report:
    raw = raw.strip()
    r = Report(raw, L.fold(raw), L.letters(raw))
    # Checked before the encodings: Nihilist numbers can pass for decimal character codes,
    # and ADFGVX letters for Base32.
    numbers = polybius.nihilist_numbers(raw)
    if numbers is not None and polybius.nihilist_period(numbers):
        return _explain_nihilist(r, numbers)
    if polybius.adfgvx_shape(raw):
        return _explain_adfgvx(r)
    if C.z340_shape(raw):
        return _explain_z340(r)
    r.layers = encodings.peel(raw)
    visible = [c for c in raw if not c.isspace()]

    # One layer ending in unreadable bytes may be a mistake: a many-symbol cipher can look like Base64.
    many = tokenize(raw) if not r.layers or len(r.layers) == 1 and encodings.printable(r.layers[0][1]) is None else None
    if many:
        return _explain_tokens(r, *many)

    if r.layers:
        r.data = r.layers[-1][1]
        chain = " → ".join(n for n, _ in r.layers)
        r.facts.append(f"The characters used and their layout match {chain}.")
        plain = encodings.printable(r.data)
        if plain is not None:
            r.suggestions.append(Suggestion("encodings", "Undo the encoding", 0.95,
                f"This is {chain}: a way of writing data down, with no key. Decode it first."))
        else:
            same = max(Counter(r.data[i : i + 16] for i in range(0, len(r.data) - 15, 16)).values(), default=1)
            r.facts.append(f"It decodes to {len(r.data)} bytes that are not readable text, so something else was done to them.")
            r.suggestions.append(Suggestion("xor", "XOR with a short key", 0.7,
                "Unreadable bytes under an encoding are often text XORed with a repeating key."))
            if same > 1:
                r.facts.append("Some 16-byte blocks repeat exactly. A block cipher in ECB mode (e.g. AES) does that: "
                               "it leaks patterns, but this tool cannot recover the text.")
            elif len(r.data) % 16 == 0:
                r.facts.append("The length is a multiple of 16 bytes, which also fits AES. If XOR fails, that may be why.")
        r.freq = np.zeros(26)
        return r

    # Invented alphabets: give each symbol a stand-in letter.
    if visible and len(r.arr) < 0.5 * len(visible):
        kinds = [s for s, _ in Counter(visible).most_common()]
        if 5 <= len(kinds) <= 26:
            r.symbols = {s: chr(65 + i) for i, s in enumerate(kinds)}
            r.text = "".join(r.symbols.get(c, c) for c in raw)
            r.arr = L.letters(r.text)
            r.facts.append(f"It uses {len(kinds)} different symbols rather than letters. That is few enough for each to "
                           "stand for one letter.")
    n = len(r.arr)
    r.freq = np.bincount(r.arr, minlength=26) / max(n, 1)
    if n < 8:
        r.facts.append("There are too few letters here to measure anything.")
        return r

    langs = [only_lang] if only_lang else L.LANGS
    r.ic = ic(r.arr)
    r.periodic = periodic_ic(r.arr)
    r.period = _best_period(r.periodic, n) if r.ic < 0.058 else None
    r.repeats = find_repeats(L.to_text(r.arr))
    r.natural = max(((l, cosine(r.freq, L.UNI[l])) for l in langs), key=lambda t: t[1])
    r.shifted = max(((l, k, cosine(np.roll(r.freq, -k), L.UNI[l])) for l in langs for k in range(1, 26)), key=lambda t: t[2])
    _explain(r, n, langs)
    return r


def _explain_nihilist(r, x):
    m = polybius.nihilist_period(x)
    r.numbers, r.arr, r.text, r.freq = x, np.zeros(0, np.uint8), "", np.zeros(26)
    r.facts += [
        f"It is {len(x)} numbers from {x.min()} to {x.max()}, and none ends in 1. That is what adding two numbers whose "
        "digits are 1 to 5 gives: a letter's row and column in a 5×5 square, plus a key letter's.",
        f"Taking every {ordinal(m)} number, rows and columns each vary by at most 4, as they must under a {m}-letter key." if m > 1
        else "Rows and columns each vary by at most 4 throughout, so the key may be a single letter.",
    ]
    r.suggestions = [Suggestion("nihilist", "Nihilist substitution", 0.97,
        "The Russian Nihilists' cipher of the 1880s: square numbers plus a repeating key, added without carrying over.")]
    return r


def _explain_adfgvx(r):
    s = L.to_text(r.arr)
    heads = "ADFGVX" if "V" in s else "ADFGX"
    n = len(s)
    r.freq = np.bincount(r.arr, minlength=26) / n
    r.ic, r.periodic, r.repeats = ic(r.arr), periodic_ic(r.arr), find_repeats(s)
    r.facts += [
        f"It uses only the letters {' '.join(heads)}. Those are the row and column labels of the German army's "
        f"{len(heads)}×{len(heads)} square of 1918, chosen because they sound different in Morse code.",
        f"Each pair of them stands for one letter, so the {n} letters hide {n // 2} of plaintext. The pairs were then "
        "split up by a columnar transposition.",
    ]
    r.suggestions = [Suggestion("adfgvx", heads, 0.97,
        "Tries every number of columns, putting the columns in the order that makes the letter pairs repeat most, then "
        "solves the square as a simple substitution.")]
    return r


def _explain_tokens(r, tokens, names):
    r.tokens, r.names, r.layers, r.arr, r.text = tokens, names, [], np.zeros(0, np.uint8), ""
    n, m = len(tokens), len(names)
    count = np.bincount(tokens)
    r.freq = count / n
    r.ic = float((count * (count - 1)).sum() / (n * (n - 1)))
    seen = {}
    for i in range(n - 2):
        seen.setdefault(tuple(tokens[i : i + 3]), []).append(i)
    gap = " " if max(map(len, names)) > 1 else ""
    r.repeats = sorted(((gap.join(names[t] for t in k), v) for k, v in seen.items() if len(v) > 1), key=lambda t: -len(t[1]))
    r.facts += [
        f"It uses {m} different symbols. That is more than an alphabet needs, so several symbols probably share a letter.",
        f"The commonest symbol makes up only {r.freq[0]:.1%} of the text. In English, E alone is about 12%. Giving common "
        "letters several symbols hides them from frequency analysis.",
    ]
    if r.repeats:
        r.facts.append(f"{len(r.repeats)} three-symbol chunks repeat. Repeats survive this cipher, and they are what gives it away.")
    else:
        r.facts.append("No three-symbol chunk repeats, so either the text is short or something else was done to it as well.")
    ratio = n / m
    if ratio < 5:
        r.facts.append(f"Each symbol appears only {ratio:.1f} times on average. Below about 5, these are very hard to solve.")
    r.suggestions = [Suggestion("homophonic", "Homophonic substitution", 0.9 if ratio >= 3 else 0.5,
        f"{m} symbols for at most 26 letters over {n} positions. The Zodiac Killer's 1969 cipher worked this way. "
        "The solver starts from random guesses and reassigns one symbol at a time.")]
    return r


def _explain_z340(r):
    """The Zodiac's stand-in symbols taken two at a time: a homophonic layer whose
    pairs were read off the diagonals of a grid, so the order has to be undone too."""
    items = [c for c in r.raw if not c.isspace()]
    pairs = ["".join(items[i : i + 2]) for i in range(0, len(items), 2)]
    names = [s for s, _ in Counter(pairs).most_common()]
    number = {s: i for i, s in enumerate(names)}
    tokens = np.array([number[p] for p in pairs], np.int64)
    r.tokens, r.names, r.layers, r.arr, r.text = tokens, names, [], np.zeros(0, np.uint8), ""
    n, m = len(tokens), len(names)
    count = np.bincount(tokens)
    r.freq = count / n
    r.ic = float((count * (count - 1)).sum() / (n * (n - 1)))
    r.facts += [
        f"Every character is one of the Zodiac's 24 stand-in symbols, taken two at a time: {n} pairs, {m} distinct.",
        "Each pair stands for one letter, and common letters hold more pairs than rare ones: a homophonic layer, "
        "hiding the letter counts the way Practice 9 does.",
        f"The commonest pair, {names[0]}, appears {count[0]} times.",
        "The real 340 was a homophonic substitution plus a diagonal transposition, solved in 2020; Cipherlab's "
        "version simplifies it: the letters hide among symbol pairs instead of single symbols, and the pairs "
        "are read off in one plain diagonal reading. The z340 attack tries every grid width, reads the pairs "
        "back, and attacks the homophonic layer.",
    ]
    r.suggestions.append(Suggestion("z340", "The Zodiac's second cipher", 0.9,
        f"{m} symbol pairs for at most 26 letters over {n} positions, read off the diagonals of an unknown-width "
        "grid. The solver tries each width, undoes the diagonals, and runs the homophonic attack at the width "
        "that beats noise."))
    return r


def ordinal(n):
    return f"{n}" + {2: "nd", 3: "rd"}.get(n, "th")  # key lengths stop at 20


def _playfair_evidence(r, n, as_is, high):
    s = L.to_text(r.arr)
    if n % 2 or as_is > 0.8:
        return  # Playfair always produces whole pairs
    doubles = sum(s[i] == s[i + 1] for i in range(0, n, 2))
    chance, js = r.ic * n / 2, s.count("J")
    if n >= 60 and doubles == 0 and js == 0 and r.ic < 0.075:
        w = 0.97 if chance >= 3 else 0.7
        why = f"Even length, no J, and none of the {n // 2} letter pairs is a double. By chance, about {chance:.0f} would be."
        r.facts.append(why + " That is the fingerprint of the Playfair cipher, which replaces letters two at a time.")
    elif n >= 60 and doubles <= 0.6 * chance and js <= 0.03 * n and high < 0.85:
        w = 0.5
        why = (f"Only {doubles} of the {n // 2} letter pairs {'is a double' if doubles == 1 else 'are doubles'}, where chance would give "
               f"about {chance:.1f}. Playfair avoids doubles, though operators sometimes broke the rules.")
        r.facts.append(why)
    else:
        w, why = 0.07, "The length is even, as Playfair needs, but there are too many doubled pairs or J's, or too little text to tell."
    r.suggestions.append(Suggestion("playfair", "Playfair (letter pairs)", w, why))


def _delastelle_evidence(r, n, moved):
    """Bifid, Trifid, Four-square and Two-square. The squares have 25 cells, so J never
    appears; Trifid's cube has 27, so its ciphertext usually shows the extra symbol, +.
    Each is only offered when the evidence allows it: their attacks take seconds."""
    s = L.to_text(r.arr)
    plus = r.raw.count("+")
    doubles = sum(s[i] == s[i + 1] for i in range(0, n - 1, 2))
    if plus and plus <= 0.1 * n and set(r.raw) - set("+ \n") <= set(L.fold(r.raw)) | set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"):
        why = (f"The text uses + {plus} time{'s' if plus > 1 else ''} among the letters. Trifid needs 27 symbols for its "
               "3×3×3 cube, and + is the usual 27th.")
        r.facts.append(why)
        r.suggestions.append(Suggestion("trifid", "Trifid (3×3×3 cube)", 0.85, why))
    elif n >= 100 and r.ic < 0.05 and not moved and not r.period and doubles:
        r.suggestions.append(Suggestion("trifid", "Trifid (3×3×3 cube)", 0.04,
                                        "Letter use is flat, as Trifid makes it, but there is no + or other 27th symbol, "
                                        "which its ciphertext usually shows."))
    if n < 60 or "J" in s or moved or (n >= 120 and doubles == 0):
        # A J rules out a 25-letter square; language-like counts mean letters were moved, not
        # replaced; and these ciphers make doubled pairs, unlike Playfair (several in 60 pairs).
        return
    r.facts.append(f"There is no J in {n} letters. Ciphers built on a 5×5 square (Playfair, Bifid, Four-square, "
                   "Two-square) have only 25 letters and usually drop J.")
    bifid = 0.05 <= r.ic <= 0.072 and not r.period
    r.suggestions.append(Suggestion("bifid", "Bifid (square and period)", 0.35 if bifid else 0.05,
        "No J, and letter use is still fairly uneven: Bifid mixes each letter with its neighbours in a block, which "
        "flattens the counts less than a repeating key does." if bifid else
        "No J, as Bifid's 25-letter square gives, but letter use doesn't fit it well."))
    if n % 2 or n < 120:
        return  # Four-square and Two-square need whole pairs, and more text than this
    four = 0.04 <= r.ic <= 0.052
    r.suggestions.append(Suggestion("foursquare", "Four-square (letter pairs)", 0.4 if four else 0.05,
        f"Even length, no J and flat letter use, but {doubles} letter pair{' is a double' if doubles == 1 else 's are doubles'}, "
        "which Playfair never makes. Four-square replaces letters two at a time with two keyed squares." if four else
        "Even length and no J, as Four-square gives, but it flattens letter use more than this."))
    two = 0.047 <= r.ic <= 0.062
    r.suggestions.append(Suggestion("twosquare", "Two-square (letter pairs)", 0.35 if two else 0.05,
        "Even length and no J. Two-square replaces letters two at a time, and leaves about one pair in five as it was, "
        "so letter use stays somewhat uneven." if two else "Even length and no J, as Two-square gives, but letter use doesn't fit it well."))


def _explain(r, n, langs):
    S, F = r.suggestions, r.facts
    typical = min(langs, key=lambda l: abs(L.IC[l] - r.ic))
    noise = 0.35 / math.sqrt(n)  # rough spread of the IC at this length
    high = min(1.0, max(0.0, (r.ic - 0.046 + noise / 6) / 0.014))
    level = ("uneven, like a real language" if high > 0.7 else "in between: too short or too mixed to be sure"
             if high > 0.2 else "flat, close to random")
    F.append(f"Index of coincidence {r.ic:.4f}: letter use is {level}. (Random letters give 0.0385, {L.NAMES[typical]} {L.IC[typical]:.4f}.)")
    if n < 60:
        F.append(f"Only {n} letters. Statistics are shaky at this length, so treat everything here as a hint.")

    as_is, (lg, cos) = max(L.fit(r.arr, l) for l in langs), r.natural
    if as_is > 0.8 and not r.symbols:
        F.append("Neighbouring letters already look like ordinary text. This may not be encrypted at all.")
        S.append(Suggestion("plain", "Already readable", 0.98, "The letter sequences look like normal writing. Just add word breaks."))
    natural = cos if not r.symbols else 0
    if natural > 0.88 and as_is <= 0.8:
        F.append(f"The letters themselves are as common as in {L.NAMES[lg]} ({cos:.0%} similar), yet the text is unreadable. "
                 "That suggests letters were moved, not replaced.")
        w = min(0.95, 0.5 + (cos - 0.88) * 5)
        S.append(Suggestion("columnar", "Columnar transposition", w,
                 "Normal letter counts in a scrambled order: the text may be written in rows and read off in columns."))
        S.append(Suggestion("turning", "Turned grid", w - 0.08,
                 "Same evidence again: the text may be written in a grid that is then turned on its side, as in Kryptos K3."))
        S.append(Suggestion("rail", "Rail fence (zigzag)", w - 0.05,
                 "Same evidence as columnar. There are few possible keys, so it is quick to rule out."))
    lg2, k, cos2 = r.shifted
    moved = natural > 0.93
    if cos2 > 0.85 and not r.symbols and not moved and as_is <= 0.8:
        F.append(f"Sliding the alphabet by {k} makes the letter counts {cos2:.0%} similar to {L.NAMES[lg2]}.")
        S.append(Suggestion("caesar", "Caesar / affine shift", min(0.97, 0.6 + (cos2 - 0.85) * 3),
                 f"The frequency chart has the shape of {L.NAMES[lg2]}, just slid along by {k}."))
    elif not r.symbols:
        S.append(Suggestion("caesar", "Caesar / affine shift", 0.35 if high > 0.4 and not moved else 0.1,
                 "The chart does not match a simple slide, but there are only 312 keys, so checking them all is instant."))
    w = high * (0.35 if moved else 0.6 if cos2 > 0.92 and not r.symbols else 0.9)
    S.append(Suggestion("mono", "Simple substitution", max(0.05, w if as_is <= 0.8 else 0.05),
             "A few letters dominate and others are rare, which happens when each letter always becomes the same other letter."
             if high > 0.4 else "Letter use is too even for this to be likely."))

    if not r.symbols:
        low = 1 - high
        if r.period and low > 0.3:
            v = dict(r.periodic)[r.period]
            gaps = [b - a for _, pos in r.repeats for a, b in zip(pos, pos[1:])]
            hit = sum(g % r.period == 0 for g in gaps)
            F.append(f"Taking every {ordinal(r.period)} letter raises the index of coincidence to {v:.3f}. That suggests a repeating key of {r.period} letters, or a multiple of {r.period}.")
            extra = ""
            if gaps and hit / len(gaps) > 2 / r.period:
                extra = f" Repeated chunks agree: {hit} of {len(gaps)} gaps between them divide by {r.period}."
                F.append(extra.strip())
            S.append(Suggestion("vigenere", "Vigenère family (repeating key)", 0.55 + 0.35 * low,
                     f"Overall letter use is flat, but every {ordinal(r.period)} letter is not: each slot in a {r.period}-letter key is its own Caesar shift.{extra}"))
        else:
            S.append(Suggestion("vigenere", "Vigenère family (repeating key)", 0.1 + 0.45 * low,
                     "Letter use is flat, as when several alphabets are mixed, though no key length stands out."
                     if low > 0.5 else "Letter use is too uneven for a repeating key, unless the key is very short."))
        S.append(Suggestion("dictionary", "Vigenère, dictionary attack", 0.05 + (0.6 if n < 120 else 0.35) * low,
                 "Tries about 300,000 real words as the key. Helps when the text is too short for statistics."))
        _playfair_evidence(r, n, as_is, high)
        if as_is <= 0.8:
            _delastelle_evidence(r, n, moved)
    if not any(x.solver == "columnar" for x in S) and as_is <= 0.8 and not r.symbols:
        S.append(Suggestion("columnar", "Columnar transposition", 0.1, "The letter counts do not match a language as they stand."))
        S.append(Suggestion("turning", "Turned grid", 0.07, "The letter counts do not match a language as they stand."))
        S.append(Suggestion("rail", "Rail fence (zigzag)", 0.08, "The letter counts do not match a language as they stand."))
    S.sort(key=lambda x: -x.weight)
