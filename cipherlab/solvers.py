"""Attacks. Each is a generator: solve(report, language, hints, stop) -> Candidates.

They run on threads. The compiled kernels release Python's global lock, so
separate attacks really do use separate cores.
"""
import math, os, threading, time, zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np

from . import cribs as X, encodings, kernels as K, lang as L
from .ciphers import diagonal_indices, key_order, keyed_alphabet, playfair_square, rail_indices, xor

AZ = np.arange(26, dtype=np.int64)
SAMPLE = 600  # letters scored while searching; the full text is decoded at the end


@dataclass
class Candidate:
    solver: str
    cipher: str
    key: str
    lang: str | None
    text: str  # as decrypted, original spacing kept where possible
    pretty: str  # with word breaks added
    fit: float
    confidence: float
    how: str
    caution: str = ""
    keybits: float = 0.0
    cribs: tuple = ()  # (letters right, letters known), when known plaintext was given

    @property
    def verdict(self):
        return "Solved" if self.confidence >= 0.8 else "Promising" if self.confidence >= 0.5 else "Unlikely"


def judge(arr, lang, keybits):
    """How far to trust a decryption: does it read well, and is there enough
    text to rule out reading well by luck?"""
    f, n = L.fit(arr, lang), len(arr)
    pretty, cover = L.segment(arr, lang)
    needed = keybits / 3.2  # Shannon's unicity distance: ~3.2 spare bits per letter
    conf = min(1, max(0, (f - 0.6) / 0.28)) * min(1, max(0, (cover - 0.45) / 0.25))
    caution = ""
    if keybits > 20:  # with this many keys, letter statistics alone can be fooled; words are harder to fake
        conf *= min(1, max(0, (L.word_score(arr[:600], lang)[0] + 1.4) / 0.3))
    if n < needed:
        conf = min(conf, 0.45)
        caution = f"The text has {n} letters. With this many possible keys, about {math.ceil(needed)} are needed before only one answer can make sense."
    elif n < 1.5 * needed:
        conf = min(conf, 0.75)
        caution = "There is barely enough text to be sure of a unique answer."
    return f, conf, pretty, caution


def overlay(template, arr):
    """Put decrypted letters back into the original spacing and punctuation."""
    it = iter(L.to_text(arr))
    return "".join(next(it) if "A" <= c <= "Z" else c for c in template)


def _cand(r, solver, cipher, key, lang, arr, keybits, how, keep_layout=True):
    f, conf, pretty, caution = judge(arr, lang, keybits)
    spaced = keep_layout and (" " in r.text.strip())
    text = overlay(r.text, arr) if keep_layout else L.to_text(arr)
    return Candidate(solver, cipher, key, lang, text, text if spaced else pretty, f, conf, how, caution, keybits)


def plain(r, lang, hints, stop):
    yield _cand(r, "plain", "None: plain text", "-", lang, r.arr, 0, "Nothing was decrypted. Word breaks were added by dictionary.")


def encoding(r, lang, hints, stop):
    if not r.layers:
        return
    text = encodings.printable(r.layers[-1][1])
    if text is None:
        return
    chain = " → ".join(n for n, _ in r.layers)
    arr = L.letters(text)
    f, conf, _, _ = max((judge(arr, l, 0) for l in L.LANGS), key=lambda t: t[1])
    how = f"Decoded {chain}. No key was needed."
    if conf < 0.5:
        how += " The result is readable characters but not yet language, so there is another layer. Choose Next layer to analyse it."
    yield Candidate("encodings", chain, "-", None, text, text, f, conf, how)


def caesar(r, lang, hints, stop):
    n = len(r.arr)
    if not n:
        return
    c, found = r.arr.astype(np.int64), []
    for a in range(1, 26, 2):
        if a == 13:
            continue
        inv = pow(a, -1, 26)
        for b in range(26):
            if (a, b) != (1, 0):
                p = inv * (c - b) % 26
                found.append((K.score(p, L.QUAD[lang]), a, b, p))
    _, a, b, p = max(found, key=lambda t: t[0])
    if a == 1:
        name, key, how = "Caesar shift", f"shift {b}", f"Tried all 25 shifts. Moving each letter back {b} places gives text."
    elif (a, b) == (25, 25):
        name, key, how = "Atbash", "reversed alphabet", "The alphabet is reversed: A↔Z, B↔Y and so on."
    else:
        name, key, how = "Affine", f"a={a}, b={b}", f"Tried all 312 keys. Each letter x became {a}x+{b}, wrapping at 26."
    yield _cand(r, "caesar", name, key, lang, p, math.log2(312), how)


def mono(r, lang, hints, stop):
    if len(r.arr) < 12:
        return
    c = r.arr[:SAMPLE].astype(np.int64)
    q, by_lang = L.QUAD[lang], np.argsort(-L.UNI[lang])
    start = np.empty(26, np.int64)
    start[np.argsort(-r.freq, kind="stable")] = by_lang  # commonest symbol -> commonest letter
    best, key, hits = -99.0, start, 0
    for i in range(250):
        if stop.is_set():
            return
        k = (start if i % 3 == 0 else key).copy()
        s = K.climb_substitution(c, k, q, 0 if i == 0 else 4 + i % 9)
        if s > best + 1e-4:
            best, key, hits = s, k.copy(), 0
            if i % 5 == 0:
                yield _mono(r, lang, key)
        elif s > best - 1e-4:
            hits += 1
            if hits >= 12:
                break
    yield _mono(r, lang, key)


def _mono(r, lang, key):
    used = [i for i in range(26) if r.freq[i] > 0]
    names = {ord(v) - 65: s for s, v in r.symbols.items()} or {i: chr(65 + i) for i in range(26)}
    shown = " ".join(f"{names[i]}={chr(65 + key[i])}" for i in used)
    return _cand(r, "mono", "Simple substitution", shown, lang, key[r.arr], 88.4,
                 "Started from a frequency-based guess, then kept swapping pairs of letters in the key whenever that made "
                 "the four-letter sequences look more like " + L.NAMES[lang] + ".")


def _alphabet(hints):
    word = (hints or {}).get("alphabet", "")
    s = keyed_alphabet(word)
    alpha = np.array([ord(c) - 65 for c in s], np.int64)
    pos = np.argsort(alpha)
    return s, alpha, pos, (f", {s[:7]}… alphabet" if s[:3] != "ABC" else "")


def vigenere(r, lang, hints, stop):
    n = len(r.arr)
    if n < 12:
        return
    _, alpha, pos, note = _alphabet(hints)
    c = pos[r.arr]
    sample, q, uni = c[:SAMPLE], L.QUAD[lang], np.log(L.UNI[lang] + 1e-4)[alpha]
    periods = list(range(2, min(20, n // 5) + 1))
    if r.period in periods:
        periods = [r.period] + [p for p in periods if p != r.period]
    best = -math.inf
    for m in periods:
        for sign, name in ((1, "Vigenère"), (-1, "Beaufort")):
            if stop.is_set():
                return
            key = np.empty(m, np.int64)
            for i in range(m):  # solve each slot as its own Caesar
                col = c[i::m]
                key[i] = max(range(26), key=lambda k: uni[sign * (col - k) % 26].sum())
            top, tk = -99.0, key
            for t in range(6):
                k = (key if t < 2 else tk).copy()
                s = K.climb_shifts(sample, k, sign, alpha, q, 0 if t == 0 else max(1, m // 3))
                if s > top:
                    top, tk = s, k
            value = top * len(sample) * math.log2(10) - 4.7 * m  # longer keys must earn their extra letters
            if (tk == tk[0]).all():
                continue  # one repeated letter is just a Caesar shift
            if value > best + 1e-6:
                best = value
                word = L.to_text(alpha[tk])
                arr = alpha[sign * (c - np.resize(tk, n)) % 26]
                yield _cand(r, "vigenere", name + note, word, lang, arr, 4.7 * m,
                            f"Split the text into {m} groups, one per key letter, solved each as a Caesar shift, then refined the "
                            f"whole key {word} using four-letter sequences.")


def dictionary(r, lang, hints, stop):
    n = len(r.arr)
    if n < 12:
        return
    ws = [w for w in L.keywords() if len(w) <= n // 2]
    raw = np.frombuffer("".join(ws).encode(), np.uint8).astype(np.int64) - 65
    starts = np.concatenate([[0], np.cumsum([len(w) for w in ws])]).astype(np.int64)
    alphas = [_alphabet(hints)] if (hints or {}).get("alphabet") else [_alphabet({}), _alphabet({"alphabet": "KRYPTOS"})]
    best = -99.0
    for _, alpha, pos, note in alphas:
        c, flat = pos[r.arr], pos[raw]
        for sign, name in ((1, "Vigenère"), (-1, "Beaufort")):
            if stop.is_set():
                return
            out = np.empty(len(ws))
            K.try_words(c[:200], flat, starts, sign, alpha, L.QUAD[lang], out)
            w = int(out.argmax())
            if out[w] > best:
                best = out[w]
                arr = alpha[sign * (c - np.resize(flat[starts[w] : starts[w + 1]], n)) % 26]
                yield _cand(r, "dictionary", name + note, ws[w], lang, arr, math.log2(4 * len(ws)),
                            f"Tried {len(ws):,} words as the key. {ws[w]} gave the most natural text.")


def columnar(r, lang, hints, stop):
    n = len(r.arr)
    if n < 16:
        return
    c, q, best = r.arr.astype(np.int64), L.QUAD[lang], -math.inf
    rng = np.random.default_rng(zlib.crc32(lang.encode()))  # repeatable
    sample = c  # every letter matters: cutting the text would move the column breaks
    for k in range(2, min(15, n // 4) + 1):
        for _ in range(2 if k < 6 else 4):
            if stop.is_set():
                return
            order = rng.permutation(k).astype(np.int64)
            steps = 200 * k if k < 6 else 1200 * k
            s = K.anneal_columns(sample, order, q, min(steps, 6_000_000 // n), 0.25)
            value = s * n * math.log2(10) - math.log2(math.factorial(k))
            if value > best + 1e-6:
                best = value
                p = np.empty(n, np.int64)
                K.uncolumn(c, order, p)
                shown = "-".join(str(int(x) + 1) for x in order)
                found = _cand(r, "columnar", f"Columnar, {k} columns", f"read order {shown}", lang, p, math.log2(math.factorial(k)),
                            f"Rebuilt the grid with {k} columns and shuffled their order until neighbouring letters made sense. "
                            f"The columns had been read off in the order {shown}.", keep_layout=False)
                if n < 6 * k:
                    found.confidence = min(found.confidence, 0.45)
                    found.caution = f"{k} columns of only {n // k} or so letters: too short to rule out a lucky arrangement."
                yield found


def turning(r, lang, hints, stop):
    n = len(r.arr)
    if n < 16 or stop.is_set():
        return
    c, widest = r.arr.astype(np.int64), min(n // 2, 200)
    _, (w1, d1, w2, d2) = K.try_turns(c, L.QUAD[lang], widest)
    p, turns = c, []
    for w, d in ((w1, d1), (w2, d2)):
        if w:
            out = np.empty(n, np.int64)
            K.turn_grid(p, w, d == 1, out)
            p = out
            turns.append(f"rows of {w}, turn {'clockwise' if d else 'anticlockwise'}")
    yield _cand(r, "turning", "Turned grid", "; then ".join(turns), lang, p, math.log2(4 * widest * widest),
                f"Wrote the text in rows, turned the page a quarter and read it off again, once or twice, trying every row "
                f"length up to {widest}.", keep_layout=False)


def rail(r, lang, hints, stop):
    n, best = len(r.arr), -99.0
    if n < 8:
        return
    for rails in range(2, min(25, n // 2) + 1):
        for off in range(2 * rails - 2):
            p = np.empty(n, np.int64)
            p[rail_indices(n, rails, off)] = r.arr
            s = K.score(p, L.QUAD[lang])
            if s > best:
                best, top = s, (rails, off, p)
        if stop.is_set():
            return
    rails, off, p = top
    yield _cand(r, "rail", f"Rail fence, {rails} rails", f"{rails} rails" + (f", offset {off}" if off else ""), lang, p,
                math.log2(600), f"Tried every zigzag up to 25 rows. With {rails} rows the letters fall back into order.", keep_layout=False)


def _byte_table(lang):
    """Rough log-likelihood of each byte in ordinary writing."""
    t = np.full(256, -14.0)
    t[32:127] = -8.5
    for i, f in enumerate(L.UNI[lang]):
        t[97 + i], t[65 + i] = math.log(f * 0.78 + 1e-4), math.log(f * 0.03 + 1e-4)
    for ch, f in {" ": 0.17, ",": 0.012, ".": 0.012, "'": 0.004, "\n": 0.003, "-": 0.003}.items():
        t[ord(ch)] = math.log(f)
    return t


def xor_solver(r, lang, hints, stop):
    if not r.data or len(r.data) < 8:
        return
    d, table, best = np.frombuffer(r.data, np.uint8), _byte_table(lang), None
    n = len(d)
    for m in range(1, min(40, n // 6) + 1):
        if stop.is_set():
            return
        key, total = bytearray(), 0.0
        for i in range(m):
            s = table[d[i::m][None, :] ^ np.arange(256, dtype=np.uint8)[:, None]].sum(1)
            key.append(int(s.argmax()))
            total += s.max()
        value = total - 5.5 * m
        if best is None or value > best[0]:
            best = (value, bytes(key))
    key = best[1]
    text = xor(r.data, key).decode("latin-1")
    good = sum(c.isprintable() or c in "\n\r\t" for c in text) / n
    f, conf, _, caution = judge(L.letters(text), lang, 8 * len(key))
    if good < 0.95:
        conf = min(conf, 0.2)
    shown = key.hex(" ") + (f"  ({key.decode()!r})" if key.isascii() and key.decode().isprintable() else "")
    yield Candidate("xor", f"XOR, {len(key)}-byte key", shown, lang, text, text, f, conf,
                    f"Split the bytes into {len(key)} group(s), one per key byte, and tried all 256 values for each, "
                    "looking for spaces and common letters.", caution, 8 * len(key))


WEIGHT, HEAT, STEPS = 1.2, 0.02, 3_000_000


def refine_by_words(r, lang, key, stop):
    """Fix leftover mistakes: reassign one symbol whenever that spells more likely words."""
    c, q, m = r.tokens, L.QUAD[lang], len(r.names)
    key, cur = key.copy(), L.word_score(key[r.tokens], lang)[0]
    for _ in range(6):
        moves = []
        for s in range(m):
            for k in range(26):
                if k != key[s]:
                    trial = key.copy()
                    trial[s] = k
                    moves.append((K.score(trial[c], q), s, k))
        moves.sort(reverse=True)
        changed = False
        for _, s, k in moves[:160]:  # only changes the letter statistics find tolerable
            if stop.is_set():
                return key
            old, key[s] = key[s], k
            v = L.word_score(key[c], lang)[0]
            if v > cur + 1e-9:
                cur, changed = v, True
            else:
                key[s] = old
        if not changed:
            break
    return key


def homophonic(r, lang, hints, stop):
    if r.tokens is None or len(r.tokens) < 12:
        return
    c, m = r.tokens, len(r.names)
    q, uni = L.QUAD[lang], L.UNI[lang]
    rng = np.random.default_rng(zlib.crc32(lang.encode()))

    def attack(text):
        key = rng.integers(0, 26, m)
        return K.anneal_homophonic(text, m, key, q, uni, STEPS, HEAT, WEIGHT), key

    best, top, noise, refined = -99.0, None, -99.0, -99.0
    for i in range(12):
        # With this many symbols, even nonsense can be bent into something wordlike.
        # So attack a shuffled copy too, and only believe what clearly beats it.
        if i < 3:
            if stop.is_set():
                return
            noise = max(noise, attack(rng.permutation(c))[0])
        if stop.is_set():
            return
        s, key = attack(c)
        if s > best:
            best, top = s, key
        if i == 0:
            yield _homophonic(r, lang, top, 0.0, i + 1)
        if i >= 3 and best > refined + 1e-6:
            refined = best
            found = _homophonic(r, lang, refine_by_words(r, lang, top, stop), best - noise, i + 1)
            yield found
            if found.confidence >= 0.95:
                break


def _homophonic(r, lang, key, margin, tries):
    arr = key[r.tokens]
    f, _, pretty, caution = judge(arr, lang, 4.7 * len(r.names))
    wordy = L.word_score(arr, lang)[0]
    # Two separate tests: it beats shuffled noise, and it falls into likely words.
    # Real text in the wrong language passes the first but not the second.
    conf = min(1, max(0, (margin - 0.1) / 0.15)) * min(1, max(0, (wordy + 1.02) / 0.1))
    if caution:
        conf = min(conf, 0.45)
    else:
        rare = int((np.bincount(r.tokens) <= 2).sum())
        if rare:
            caution = ("One symbol appears only once or twice, so its letter is" if rare == 1 else
                       f"{rare} symbols appear only once or twice, so their letters are") + " partly guesswork."
    groups = {}
    for i, k in enumerate(key):
        groups.setdefault(int(k), []).append(r.names[i])
    shown = "  ".join(f"{chr(65 + k)}={' '.join(v)}" for k, v in sorted(groups.items()))
    how = (f"Reassigned one symbol at a time, {STEPS // 1_000_000} million times per attempt, keeping changes that looked more like "
           f"{L.NAMES[lang]}, then corrected the key by checking for real words. ")
    if tries > 1:
        how += ("The same attack on a shuffled copy did far worse, so this is unlikely to be luck." if margin > 0.2 else
                "The same attack on a shuffled copy did nearly as well, so this is probably just luck.")
    return Candidate("homophonic", "Homophonic substitution", shown, lang, L.to_text(arr), pretty, f, conf, how, caution, 4.7 * len(r.names))


_Z340_WIDTHS = {}  # raw text -> grid width, so the language jobs share one search
_Z340_SEARCHES = {}  # raw text -> the lock guarding that text's one search
_MAIN_LOCK = threading.Lock()  # guards both dictionaries


def _z340_undo(tokens, n, width):
    """Token ids in writing order: read back off the diagonals of the grid."""
    p = np.empty(n, np.int64)
    p[diagonal_indices(n, width)] = tokens
    return p


def _z340_attack(p, m, q, steps, seed):
    """One homophonic attack from a frequency-shaped start."""
    counts = np.bincount(p, minlength=m)
    key = np.empty(m, np.int64)
    key[np.argsort(-counts, kind="stable")] = np.resize(np.argsort(-L.UNI["en"]), m)
    K.seed(seed)
    return K.anneal_homophonic(p, m, key, q, L.UNI["en"], steps, HEAT, WEIGHT)


def _z340_width(r, stop):
    """The grid width, found once per text and shared by every language job.

    Every width is read back and given a short attack, eight seeds averaged, so
    noise cannot out-rank the true width by luck of one. The three best then run
    a real attack against a shuffled copy of themselves, and only a width that
    clearly beats its own noise wins.

    The first language job to reach a text does the search; the others wait on
    that text's lock and take the result, so several languages starting together
    pay for the sweep once, not once per language."""
    with _MAIN_LOCK:
        if r.raw in _Z340_WIDTHS:
            return _Z340_WIDTHS[r.raw]
        search = _Z340_SEARCHES.setdefault(r.raw, threading.Lock())
    with search:
        if r.raw in _Z340_WIDTHS:
            return _Z340_WIDTHS[r.raw]
        n, m, q = len(r.tokens), len(r.names), L.QUAD["en"]
        state = np.random.get_state()
        try:
            scores = np.zeros(n - 1)
            for seed in range(100, 108):
                for w in range(1, n):
                    if w % 64 == 0 and stop.is_set():
                        return None
                    scores[w - 1] += _z340_attack(_z340_undo(r.tokens, n, w), m, q, 6_000, seed) / 8
            best, width = 0.1, None
            for w in np.argsort(-scores)[:3] + 1:
                if stop.is_set():
                    return None
                p = _z340_undo(r.tokens, n, int(w))
                real = max(_z340_attack(p, m, q, STEPS, s) for s in (11, 12))
                noise = max(_z340_attack(np.random.default_rng(int(w) * 7).permutation(p), m, q, STEPS, s) for s in (13, 14))
                if real - noise > best:
                    best, width = real - noise, int(w)
        finally:
            np.random.set_state(state)
        with _MAIN_LOCK:
            _Z340_WIDTHS[r.raw] = width
    return width


def z340(r, lang, hints, stop):
    """The Zodiac's second cipher: symbol pairs read off the diagonals of a grid.

    The grid width is unknown, so every width is tried: the pairs are read back
    into grid order, and the width that beats its own shuffled copy is handed to
    the homophonic attack for the answer."""
    if r.tokens is None or len(r.tokens) < 60 or any(len(nm) != 2 for nm in r.names):
        return
    width = _z340_width(r, stop)
    if width is None:
        return
    n = len(r.tokens)
    p = _z340_undo(r.tokens, n, width)
    r2 = replace(r, tokens=p, freq=np.bincount(p, minlength=len(r.names)) / n)
    for c in homophonic(r2, lang, hints, stop):
        yield replace(c, solver="z340", cipher=f"Zodiac Z340, {width}-column grid",
                      how=f"Read the {n} pairs back into a {width}-column grid, undoing the diagonals, then " + c.how)


CELLS = np.array([i for i in range(26) if i != 9], np.int64)  # A-Z without J


def _square(word):
    return np.array([ord(c) - 65 for c in playfair_square(word)], np.int64)


def playfair(r, lang, hints, stop):
    n = len(r.arr) // 2 * 2  # a stray last letter has no partner
    if n < 16:
        return
    c = np.where(r.arr[:n] == 9, 8, r.arr[:n]).astype(np.int64)
    sample, q = c[:300], L.QUAD[lang]

    word = (hints or {}).get("alphabet", "")
    if word.strip():
        yield _playfair(r, lang, c, _square(word), 1, f"Used your keyword, {word.strip().upper()}, to fill the square.")

    ws = [w for w in L.keywords() if len(w) >= 4]
    out = np.empty(len(ws))
    K.try_squares(sample[:200], _word_squares(), q, out)
    w = int(out.argmax())
    found = _playfair(r, lang, c, _square(ws[w]), math.log2(len(ws)),
                      f"Tried {len(ws):,} words as the keyword. {ws[w]} gave the most natural text.")
    yield found
    if found.confidence >= 0.95 or stop.is_set():
        return

    rng, best = np.random.default_rng(zlib.crc32(lang.encode())), -99.0
    # Longer texts guide the search better, so they need far fewer steps.
    tries, steps = (4, 250_000) if n < 90 else (18, 1_000_000) if n < 130 else (12, 200_000) if n < 200 else (10, 120_000)
    for _ in range(tries):
        sq = rng.permutation(CELLS)
        s = K.anneal_playfair(sample, sq, q, steps, 0.05)
        if s > best + 1e-6:
            best = s
            if L.fit(_unplayfair(c, sq), lang) > 0.7:  # close: finish the job with whole words
                sq = _polish_square(c, sq, lang, stop)
            found = _playfair(r, lang, c, sq, math.log2(math.factorial(25)) - math.log2(25),
                              f"Started from a random square and swapped letters, rows and columns, {steps:,} times per attempt, "
                              f"keeping changes that made the text more like {L.NAMES[lang]}. No keyword was needed.")
            yield found
            if found.confidence >= 0.95:
                return
        if stop.is_set():
            return


@lru_cache(None)
def _word_squares():
    return np.array([_square(w) for w in L.keywords() if len(w) >= 4])


def _unplayfair(c, sq):
    """Decrypt, then drop the X's that only separate doubled letters (BALXLOON) or pad the end."""
    p = np.empty(len(c), np.int64)
    K.unplayfair(c, sq, np.zeros(26, np.int64), p)
    filler = [i % 2 == 1 and p[i] == 23 and (i == len(p) - 1 or p[i - 1] == p[i + 1]) for i in range(len(p))]
    return p[~np.array(filler)]


def _polish_square(c, sq, lang, stop):
    """Swap pairs of letters in the square while that spells more likely words."""
    def value(x):
        a = _unplayfair(c[:300], x)
        return L.word_score(a, lang)[0] * len(a)  # total, so dropping letters is not rewarded per letter

    sq, cur, changed = sq.copy(), value(sq), True
    while changed and not stop.is_set():
        changed = False
        for i in range(24):
            for j in range(i + 1, 25):
                sq[i], sq[j] = sq[j], sq[i]
                v = value(sq)
                if v > cur + 1e-9:
                    cur, changed = v, True
                else:
                    sq[i], sq[j] = sq[j], sq[i]
    return sq


def tidy_square(sq):
    """Sliding all rows or all columns round gives an equivalent square. Pick the
    one that ends in the longest alphabetical run, as a keyword square does."""
    g = np.asarray(sq).reshape(5, 5)

    def tail(x):
        f = x.ravel()
        k = 24
        while k > 0 and f[k - 1] < f[k]:
            k -= 1
        return 25 - k

    return max((np.roll(g, (i, j), (0, 1)) for i in range(5) for j in range(5)), key=tail).ravel()


def _playfair(r, lang, c, sq, keybits, how):
    arr = _unplayfair(c, sq)
    f, conf, pretty, caution = judge(arr, lang, keybits)
    if len(c) >= 90:
        # Word likelihood separates best here. Measured: real text -1.05 or better,
        # shuffled text and wrong languages -1.38 or worse, even after polishing.
        conf = min(1, max(0, (L.word_score(arr, lang)[0] + 1.4) / 0.3))
    elif keybits > 60:  # measured on shuffled text: noise this short can look wordlike
        conf = min(conf, 0.45)
        caution = "Under about 90 letters, this attack can turn even nonsense into something wordlike."
    rows = L.to_text(tidy_square(sq))
    shown = "\n" + "\n".join("     " + " ".join(rows[i : i + 5]) for i in range(0, 25, 5))
    return Candidate("playfair", "Playfair", shown, lang, L.to_text(arr), pretty, f, conf, how + " I and J share a cell.", caution, keybits)


def hint_cribs(hints):
    """The cribs in the hints, or none if they are missing or can't be read."""
    try:
        return X.parse((hints or {}).get("cribs", ""))
    except ValueError:
        return []


def chance_best(trials, known, alphabet=26):
    """The most crib letters the best of this many random keys would be expected to get right."""
    p = 1 / alphabet
    for h in range(known, -1, -1):
        tail = sum(math.comb(known, j) * p**j * (1 - p) ** (known - j) for j in range(h, known + 1))
        if trials * tail >= 1:
            return h
    return 0


def luck_count(trials, known, hits, alphabet=26):
    """How many of this many random keys would be expected to get at least this many crib letters right."""
    p = 1 / alphabet
    return trials * sum(math.comb(known, j) * p**j * (1 - p) ** (known - j) for j in range(hits, known + 1))


CRIB_ALPHABETS = ["", "KRYPTOS", "PALIMPSEST", "ABSCISSA"]
MODES = (("Vigenère", 0), ("Beaufort", 1), ("Variant Beaufort", 2))


def cribkey(r, lang, hints, stop):
    """Every dictionary word as a repeating key, at every starting point, judged only by the cribs.

    Statistics need far more than 97 letters to pick out a key; known plaintext
    does not, because a wrong key almost never lands on the right letters."""
    cribs, n = hint_cribs(hints), len(r.arr)
    if not cribs or X.fits(cribs, n) or n < 12:
        return
    known = X.letters_at(cribs)
    user = (hints or {}).get("alphabet", "").strip().upper()
    alphabets = list(dict.fromkeys(CRIB_ALPHABETS + ([user] if user else [])))
    ws = [w for w in L.keywords() + L.keywords_extra() if 3 <= len(w) <= n]
    lengths = np.array([len(w) for w in ws], np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    raw = np.frombuffer("".join(ws).encode(), np.uint8).astype(np.int64) - 65
    trials = int(lengths.sum()) * len(alphabets) * len(MODES)
    chance = chance_best(trials, len(known))
    best = -1
    for word in alphabets:
        s, alpha, pos, note = _alphabet({"alphabet": word})
        cp = np.array(list(known), np.int64)
        cc, cv = pos[r.arr[cp]], pos[np.array(list(known.values()), np.int64)]
        flat = pos[raw]
        for name, mode in MODES:
            if stop.is_set():
                return
            hits, offs = np.empty(len(ws), np.int64), np.empty(len(ws), np.int64)
            K.crib_words(cp, cc, cv, flat, starts, mode, hits, offs)
            w = int(hits.argmax())
            if hits[w] <= best:
                continue
            best = int(hits[w])
            key = np.roll(flat[starts[w] : starts[w + 1]], -int(offs[w]))
            k = np.resize(key, n)
            c = pos[r.arr]
            p = alpha[(c - k) % 26 if mode == 0 else (k - c) % 26 if mode == 1 else (c + k) % 26]
            shown = L.to_text(alpha[key])
            found = _cand(r, "cribkey", name + note, f"{shown} (the word {ws[w]}, from its letter {int(offs[w]) + 1})",
                          lang, p, math.log2(trials),
                          f"Tried {len(ws):,} words as a repeating key, from every starting letter, with {len(alphabets)} "
                          f"alphabets and 3 cipher families: {trials:,} keys. Each was judged only on the {len(known)} known "
                          f"letters. The best gets {best} right; the best of that many random keys would get about {chance}.")
            if luck_count(trials, len(known), best) >= 0.1:
                found.confidence = min(found.confidence, 0.1)
                found.caution = "That is what luck alone would give, so this key is almost certainly wrong."
            yield found


def cribmodels(r, lang, hints, stop):
    """Cipher models that known plaintext can test exactly, in seconds: autokey, running keys
    from the Kryptos texts, the Berlin clock, and transposition with a repeating key."""
    from . import hill, hunt, kryptos, quagmire, themes

    cribs, n = hint_cribs(hints), len(r.arr)
    if not cribs or X.fits(cribs, n) or n < 12:
        return
    text, found, tried = L.to_text(r.arr), [], []
    for name, fn in (("autokey", lambda: hunt.autokey(text, cribs)),
                     ("running keys from the Kryptos texts", lambda: hunt.running_key(text, cribs, kryptos.running_key_texts())),
                     ("Berlin clock keys", lambda: hunt.berlin(text, cribs)),
                     ("turned grids and rail fences with a repeating key", lambda: hunt.named_transpositions(text, cribs)),
                     ("Berlin Wall and Moscow keywords", lambda: themes.search(text, cribs)),
                     ("Quagmire alphabets from every keyword", lambda: quagmire.search(text, cribs)),
                     ("Hill matrices up to 4x4", lambda: hill.search(text, cribs))):
        if stop.is_set():
            return
        res = fn()
        best = max(res, key=lambda f: (f.hits, f.shared), default=None)
        tried.append(f"{name} (best {best.hits}/{best.known})" if best else name)
        found += [f for f in res if f.full and f.text]
    for f in sorted(found, key=lambda f: f.chance)[:5]:
        arr = L.letters(f.text.replace("?", "X"))
        c = _cand(r, "cribmodels", f.space.capitalize(), f.model, lang, arr, math.log2(max(f.tried, 2)),
                  f"Fits every known letter. By luck alone, about {f.chance:.2g} wrong models of this kind would too.",
                  keep_layout=False)
        if f.chance > 0.01:
            c.confidence = min(c.confidence, 0.3)
            c.caution = "Matches like this are expected by luck in a search this size."
        yield c
    if not found:
        yield Candidate("cribmodels", "None of the exact models", "-", lang, text, text, 0.0, 0.0,
                        "Ruled out, because no key fits every known letter: " + "; ".join(tried) + ". "
                        "For longer searches, run python -m cipherlab --hunt.")


SOLVERS = {"cribmodels": cribmodels, "cribkey": cribkey, "homophonic": homophonic, "playfair": playfair, "plain": plain, "encodings": encoding, "caesar": caesar, "mono": mono, "vigenere": vigenere,
           "dictionary": dictionary, "columnar": columnar, "rail": rail, "turning": turning, "xor": xor_solver, "z340": z340}
TITLES = {"cribmodels": "Exact models vs known plaintext", "cribkey": "Keyword vs known plaintext", "turning": "Turned grid", "playfair": "Playfair", "homophonic": "Homophonic substitution", "plain": "Already readable", "encodings": "Undo encodings", "caesar": "Caesar / affine", "mono": "Simple substitution",
          "vigenere": "Vigenère family", "dictionary": "Vigenère dictionary", "columnar": "Columnar transposition",
          "rail": "Rail fence", "xor": "Repeating-key XOR", "z340": "The Zodiac's second cipher"}


def _register():
    from . import delastelle, polybius
    for m in (delastelle, polybius):
        SOLVERS.update(m.SOLVERS)
        TITLES.update(m.TITLES)


_register()


def jobs_for(solvers, only_lang=None):
    out = []
    for s in solvers:
        if s == "encodings":
            langs = ["en"]
        elif s in ("dictionary", "cribkey", "cribmodels"):
            langs = [only_lang or "en"]  # the word list is mostly English
        else:
            langs = [only_lang] if only_lang else L.LANGS
        out += [(s, l) for l in langs]
    return out


# Slow attacks that stop in every other language once one language is solved.
WIN_ONCE = {"homophonic", "playfair", "bifid", "trifid", "foursquare", "twosquare", "nihilist", "adfgvx", "z340"}


class _Halt:
    """Stops an attack when the user says so, or when it is already won in another language."""

    def __init__(self, stop, won, job):
        self.stop, self.won, self.job = stop, won, job

    def is_set(self):
        return self.stop.is_set() or self.won.get(self.job[0], self.job) != self.job


def check_cribs(c, report, cribs):
    """Mark a candidate with how much known plaintext it gets right. Missing
    any of it means the answer is wrong, however well it reads."""
    if not cribs:
        return c
    arr, n = L.letters(c.text), len(report.tokens) if report.tokens is not None else len(report.arr)
    if len(arr) != n or X.fits(cribs, n):
        return c  # letters were added or dropped, so positions no longer line up
    got, known = X.hits(arr, cribs)
    c.cribs = (got, known)
    if got < known:
        c.confidence = min(c.confidence, 0.45 * got / known)
        c.caution = (f"Gets only {got} of the {known} known plaintext letters right. " + c.caution).strip()
    return c


def run(report, jobs, hints=None, on_candidate=None, on_done=None, stop=None, workers=None):
    """Run (solver, language) jobs in parallel. Returns the best candidate per job, best first."""
    stop, best, lock, won = stop or threading.Event(), {}, threading.Lock(), {}
    cribs = hint_cribs(hints)

    def work(job):
        solver, lang = job
        t, err = time.perf_counter(), None
        K.seed(zlib.crc32(f"{solver}{lang}".encode()))
        try:
            for c in SOLVERS[solver](report, lang, hints or {}, _Halt(stop, won, job)):
                c = check_cribs(c, report, cribs)
                with lock:
                    if job not in best or better(c, best[job]):
                        best[job] = c
                    if solver in WIN_ONCE and c.confidence >= 0.95:
                        won.setdefault(solver, job)
                if on_candidate:
                    on_candidate(job, c)
        except Exception as e:
            err = e
        if on_done:
            on_done(job, time.perf_counter() - t, err)
        elif err:
            raise err

    with ThreadPoolExecutor(workers or max(2, (os.cpu_count() or 4) - 1)) as pool:
        list(pool.map(work, jobs))
    return sorted(best.values(), key=rank)


def better(new, old):
    return (round(new.confidence, 2), new.fit) >= (round(old.confidence, 2), old.fit)


def rank(c):
    """Best first. Between equally convincing answers the simpler key wins:
    a complicated cipher can always imitate a simple one."""
    evidence = 7 * c.fit * sum(x.isalpha() for x in c.text) - c.keybits
    known = c.cribs[0] / c.cribs[1] if c.cribs else 0  # matching known plaintext beats reading well
    return (-round(c.confidence, 2), -known, -evidence)
