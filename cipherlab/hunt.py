"""Long searches against known plaintext, for ciphers like Kryptos K4.

Every test here is exact: given a cipher model, it works out the most known
letters that any key of that model could get right. So a model that can't reach
every crib letter is ruled out completely, not just scored badly.

Spaces searched:
- autokey, keyed by the plaintext or the ciphertext, primer of any length
- running key: a long text used as the key, from any starting letter
- Berlin clock: key letters read off the Mengenlehreuhr as time moves on
- transposition and a repeating key together, in either order: every columnar
  order up to a width, turned grids (as K3), rail fences, then a random search
  over wider columnar grids for as long as you like.
"""
import json, math, os, threading, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import cribs as X, kernels as K, lang as L
from .ciphers import keyed_alphabet, rail_indices

FAMS = ("Vigenère", "Beaufort", "variant Beaufort")
ORDERS = ("key, then move letters", "move letters, then key")
ALPHABETS = ("", "KRYPTOS")
LONGEST = 26  # repeating-key periods tried with each transposition
LEAST = 8  # crib letters that must share key slots before a period counts as tested


@dataclass
class Finding:
    space: str
    model: str
    hits: int
    known: int
    shared: int = 0  # crib letters that had to agree with another: what makes a full match meaningful
    tried: float = 0  # models tried in this space
    text: str = ""
    params: dict = field(default_factory=dict)
    fit: float | None = None  # how English the decryption reads: 0 random, 1 typical

    @property
    def full(self):
        return self.hits == self.known

    @property
    def chance(self):
        """Expected number of wrong models in this space that would match this well by luck (full matches only)."""
        return self.tried * 26.0 ** -self.shared if self.full and self.shared else math.inf

    def line(self):
        mark = "FULL MATCH" if self.full else f"{self.hits}/{self.known}"
        odds = f", expected by luck {self.chance:.2g}" if self.full and self.chance < math.inf else ""
        reads = f", reads as English {self.fit:.2f}" if self.fit is not None else ""
        return f"[{mark}] {self.space}: {self.model}{odds}{reads}"


def rank(f):
    """Which of two findings in a space is the better one: more letters right, then more checks, then reading better."""
    return f.hits, f.shared, -math.inf if f.fit is None else f.fit


class Setup:
    """The ciphertext and cribs as positions in one alphabet."""

    def __init__(self, text, cribs, alphabet=""):
        self.alphabet = alphabet
        s = keyed_alphabet(alphabet)
        self.alpha = np.array([ord(ch) - 65 for ch in s], np.int64)
        self.pos = np.argsort(self.alpha)
        self.c = L.letters(text).astype(np.int64)
        self.n = len(self.c)
        self.ca = self.pos[self.c]
        known = X.letters_at(cribs)
        self.cp = np.array(list(known), np.int64)
        self.cv = self.pos[np.array(list(known.values()), np.int64)]
        self.cribs = cribs

    @property
    def aname(self):
        return alphabet_name(self.alphabet)

    def letters(self, idx):
        return L.to_text(self.alpha[np.asarray(idx) % 26])


def alphabet_name(alphabet):
    return f"{alphabet} alphabet" if alphabet else "ordinary alphabet"


def setups(text, cribs):
    return [Setup(text, cribs, a) for a in ALPHABETS]


def _plain(fam, c, k):
    return (c - k) % 26 if fam == 0 else (k - c) % 26 if fam == 1 else (c + k) % 26


# ---- autokey ------------------------------------------------------------------


def autokey(text, cribs, longest=48):
    """Every primer length whose crib letters share enough classes to be tested; each full match, and the best."""
    out = []
    for st in setups(text, cribs):
        lengths = [m for m in range(1, longest + 1) if len(st.cp) - len({p % m for p in st.cp.tolist()}) >= LEAST]
        for feed in (True, False):
            for fam in range(3):
                name = f"{FAMS[fam]} autokey ({'plaintext' if feed else 'ciphertext'} feeds the key), {st.aname}"
                scored = [(int(K.autokey_best(st.ca, st.cp, st.cv, st.n, m, fam, feed)), m) for m in lengths]
                best = max(scored)
                for hits, m in scored:
                    if hits == len(st.cp) or (hits, m) == best:
                        shared = len(st.cp) - len({p % m for p in st.cp.tolist()})
                        f = Finding("autokey", f"{name}, primer length {m}", hits, len(st.cp), shared, float(len(lengths) * 6),
                                    params={"alphabet": st.alphabet, "fam": fam, "plain_feed": feed, "length": m})
                        if f.full:
                            f.text = autokey_text(st, fam, feed, m)
                        out.append(f)
    return out


def autokey_text(st, fam, feed, m):
    """Decrypt with the primer letters that fit the cribs best ('?' where nothing decides)."""
    want = dict(zip(st.cp.tolist(), st.cv.tolist()))
    p = np.full(st.n, -1, np.int64)
    for j in range(m):
        top, pick = -1, None
        for g in range(26):
            prev, h, run = g, 0, []
            for i in range(j, st.n, m):
                x = _plain(fam, st.ca[i], prev)
                h += want.get(i) == x
                run.append(x)
                prev = x if feed else st.ca[i]
            if h > top:
                top, pick, ties = h, run, 1
            elif h == top:
                ties += 1
        if ties == 26 and not feed:
            pick[0] = -1  # with the ciphertext feeding the key, the primer only decides this letter, and nothing decides it
        p[j::m] = pick
    return "".join("?" if x < 0 else ch for x, ch in zip(p, st.letters(p)))


# ---- running key --------------------------------------------------------------


def running_key(text, cribs, texts: dict):
    """Each text as a key, from every starting letter, forwards and backwards."""
    out = []
    for name, body in texts.items():
        t = L.letters(body).astype(np.int64)
        for st in setups(text, cribs):
            if len(t) < st.n:
                continue
            for direction, src in (("forwards", t), ("backwards", t[::-1].copy())):
                k = st.pos[src]
                offs = np.arange(len(k) - st.n + 1)
                for fam in range(3):
                    need = np.array([K.need_key(st.ca[p], v, fam) for p, v in zip(st.cp, st.cv)])
                    hits = (k[offs[:, None] + st.cp[None, :]] == need[None, :]).sum(1)
                    o = int(hits.argmax())
                    f = Finding("running key", f"{name} {direction}, {FAMS[fam]}, {st.aname}, from letter {o + 1}",
                                int(hits[o]), len(st.cp), len(st.cp), float(len(offs)),
                                params={"text": name, "offset": o, "fam": fam, "alphabet": st.alphabet})
                    if f.full:
                        f.text = st.letters(_plain(fam, st.ca, k[o : o + st.n]))
                    out.append(f)
    return out


# ---- dictionary words as repeating keys ----------------------------------------


def dictionary_keys(text, cribs, words=None):
    """Every dictionary word, rare ones included, as a repeating key from each of its letters.

    The key is fixed by the word, so every crib letter has to agree by luck: a full match
    is very unlikely to be chance, and so is a near miss."""
    words = words or [w for w in L.keywords() + L.keywords_extra() if 3 <= len(w) <= len(L.letters(text))]
    lengths = np.array([len(w) for w in words], np.int64)
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    raw = np.frombuffer("".join(words).encode(), np.uint8).astype(np.int64) - 65
    tried = float(lengths.sum() * len(ALPHABETS) * 3)
    out = []
    for st in setups(text, cribs):
        flat = st.pos[raw]
        for fam in range(3):
            hits, offs = np.empty(len(words), np.int64), np.empty(len(words), np.int64)
            K.crib_words(st.cp, st.ca[st.cp], st.cv, flat, starts, fam, hits, offs)
            top = int(hits.max())
            for w in np.nonzero((hits == len(st.cp)) | (hits == top))[0][:20]:
                o, key = int(offs[w]), flat[starts[w] : starts[w + 1]]
                f = Finding("dictionary keys", f"{words[w]} as a repeating key, from its letter {o + 1}, {FAMS[fam]}, "
                                               f"{st.aname}", int(hits[w]), len(st.cp), len(st.cp), tried,
                            params={"key": words[w], "offset": o, "fam": fam, "alphabet": st.alphabet})
                if f.full:
                    f.text = st.letters(_plain(fam, st.ca, np.resize(np.roll(key, -o), st.n)))
                out.append(f)
    return out


# ---- Berlin clock -------------------------------------------------------------


def berlin_lamps(h, m, s):
    """The Mengenlehreuhr: a seconds lamp, then rows of 4 (5 hours), 4 (1 hour), 11 (5 minutes), 4 (1 minute)."""
    return [int(s % 2 == 0)], [1] * (h // 5) + [0] * (4 - h // 5), [1] * (h % 5) + [0] * (4 - h % 5), \
        [1] * (m // 5) + [0] * (11 - m // 5), [1] * (m % 5) + [0] * (4 - m % 5)


def _berlin_values():
    """Numbers the clock shows, for every second of the day."""
    t = np.arange(86400)
    h, m, s = t // 3600, t // 60 % 60, t % 60
    sec, r1, r2, r3, r4 = (s % 2 == 0).astype(int), h // 5, h % 5, m // 5, m % 5
    red3 = r3 // 3  # lamps 3, 6 and 9 of the 5-minute row are red
    return {
        "lamps lit": sec + r1 + r2 + r3 + r4,
        "lamps lit, not counting seconds": r1 + r2 + r3 + r4,
        "red lamps lit": r1 + r2 + red3,
        "yellow lamps lit": sec + r3 - red3 + r4,
        "hour": h,
        "minute": m,
        "hour + minute": h + m,
        "minute of the day": h * 60 + m,
        "hour rows lit": r1 + r2,
        "minute rows lit": r3 + r4,
    }


BERLIN_STEPS = {"1 second": 1, "1 minute": 60, "5 minutes": 300, "15 minutes": 900, "1 hour": 3600}


def berlin(text, cribs):
    """Key letter i = (what the clock shows at start + i steps) + a fixed shift.

    A shift is free, so this only asks whether the needed key letters and the clock
    values differ by the same amount at every crib position."""
    out = []
    vals = _berlin_values()
    for st in setups(text, cribs):
        for fam in range(3):
            need = np.array([K.need_key(st.ca[p], v, fam) for p, v in zip(st.cp, st.cv)])
            for vname, v in vals.items():
                for sname, step in BERLIN_STEPS.items():
                    starts = np.arange(0, 86400, 1 if step == 1 else 60 if step < 3600 else 60)
                    t = (starts[:, None] + st.cp[None, :] * step) % 86400
                    d = (need[None, :] - v[t]) % 26
                    counts = np.stack([(d == x).sum(1) for x in range(26)], 1)
                    best = counts.max(1)
                    i = int(best.argmax())
                    start, shift = int(starts[i]), int(counts[i].argmax())
                    hh, mm, ss = start // 3600, start // 60 % 60, start % 60
                    f = Finding("Berlin clock", f"{vname} every {sname} from {hh:02d}:{mm:02d}:{ss:02d}, shift {shift}, "
                                f"{FAMS[fam]}, {st.aname}", int(best[i]), len(st.cp), len(st.cp) - 1,
                                float(len(starts)), params={"value": vname, "step": step, "start": start, "shift": shift,
                                                                 "fam": fam, "alphabet": st.alphabet})
                    if f.full:
                        k = (v[(start + np.arange(st.n) * step) % 86400] + shift) % 26
                        f.text = st.letters(_plain(fam, st.ca, k))
                    out.append(f)
    return out


# ---- transposition + repeating key ------------------------------------------


def columnar_src(order, n, inv=False):
    """Plaintext letter i comes from intermediate position src[i]."""
    src = np.empty(n, np.int64)
    K.uncolumn(np.arange(n, dtype=np.int64), np.asarray(order, np.int64), src)
    return np.argsort(src) if inv else src


def turning_src(n, w1, d1, w2=0, d2=0):
    a = np.arange(n, dtype=np.int64)
    for w, d in ((w1, d1), (w2, d2)):
        if w:
            out = np.empty(n, np.int64)
            K.turn_grid(a, w, d == 1, out)
            a = out
    return a


def rail_src(n, rails, off):
    src = np.empty(n, np.int64)
    src[rail_indices(n, rails, off)] = np.arange(n)
    return src


def transpositions(n):
    """Named transpositions other than columnar, as (name, src)."""
    out = [("none", np.arange(n)), ("reversed", np.arange(n)[::-1].copy())]
    for w1 in range(2, n // 2 + 1):
        for d1 in range(2):
            out.append((f"turned grid, rows of {w1} {'clockwise' if d1 else 'anticlockwise'}", turning_src(n, w1, d1)))
            for w2 in range(2, n // 2 + 1):
                for d2 in range(2):
                    out.append((f"turned grid, rows of {w1} {'clockwise' if d1 else 'anticlockwise'}, then rows of {w2} "
                                f"{'clockwise' if d2 else 'anticlockwise'}", turning_src(n, w1, d1, w2, d2)))
    for rails in range(2, n // 2):
        for off in range(2 * rails - 2):
            out.append((f"rail fence, {rails} rails, offset {off}", rail_src(n, rails, off)))
    return out


def score_src(st, src, longest=LONGEST, least=LEAST):
    """Best hits for each (order, family, period) after this transposition."""
    m = len(st.cp)
    best = np.full((2, 3, longest + 1), -1, np.int64)
    K.periodic_after_moving(src[st.cp], st.ca, st.cp, st.cv, longest, least, np.empty(m, np.int64), np.empty(m, np.int64),
                            np.zeros((longest + 1, 26), np.int64), np.zeros(longest + 1, np.int64), best)
    return best


def shared_letters(st, src, order, period):
    slots = (st.cp if order == 0 else src[st.cp]) % period
    return len(st.cp) - len(set(slots.tolist()))


def complete(st, src, order, fam, period):
    """Decrypt with the key letters the cribs fix, choosing free key letters by how English the text looks."""
    slots_of = (np.arange(st.n) if order == 0 else src) % period  # key slot used by each plaintext letter
    cipher_at = st.ca[src]  # cipher letter each plaintext letter comes from
    key = np.full(period, -1, np.int64)
    votes = {}
    for p, v in zip(st.cp, st.cv):
        s = int((p if order == 0 else src[p]) % period)
        k = int(K.need_key(cipher_at[p], v, fam))
        votes.setdefault(s, []).append(k)
    for s, ks in votes.items():
        key[s] = max(set(ks), key=ks.count)
    free = [s for s in range(period) if key[s] < 0]
    key[free] = 0
    q = L.QUAD["en"]
    for _ in range(3):
        for s in free:
            scores = []
            for k in range(26):
                key[s] = k
                scores.append(K.score(st.alpha[_plain(fam, cipher_at, key[slots_of])], q))
            key[s] = int(np.argmax(scores))
    return st.letters(_plain(fam, cipher_at, key[slots_of])), st.letters(key)


def named_transpositions(text, cribs):
    out = []
    for st in setups(text, cribs):
        found, best, best_at = [], -1, None
        trans = transpositions(st.n)
        for name, src in trans:
            b = score_src(st, src)
            top = int(b.max())
            if top > best:
                best, best_at = top, (name, src, np.unravel_index(int(b.argmax()), b.shape))
            for o, f, m in zip(*np.nonzero(b == len(st.cp))):
                found.append((name, src, int(o), int(f), int(m)))
        tried = float(len(trans) * 6 * LONGEST)
        for name, src, o, f, m in found:
            text_, key = complete(st, src, o, f, m)
            out.append(Finding("transposition + key", f"{name}; {FAMS[f]} key of length {m} ({key}), {ORDERS[o]}, {st.aname}",
                               len(st.cp), len(st.cp), shared_letters(st, src, o, m), tried, text_,
                               {"transposition": name, "order": o, "fam": f, "period": m, "alphabet": st.alphabet}))
        name, src, (o, f, m) = best_at
        out.append(Finding("transposition + key", f"best: {name}; {FAMS[f]} key of length {m}, {ORDERS[o]}, {st.aname}",
                           best, len(st.cp), shared_letters(st, src, o, m), tried,
                           params={"transposition": name, "order": int(o), "fam": int(f), "period": int(m), "alphabet": st.alphabet}))
    return out


def columnar_exhaustive(st, w, first, inv=False, keep=None, cap=20000, ticks=None):
    """All column orders of width w that start with column `first`. Returns (best hits, full matches).

    ticks, if given, is a 2-element int64 array the search updates as it goes: orders tried, best so far.
    There are (w - 1)! orders in a part."""
    keep = keep or len(st.cp)
    found, nfound = np.zeros((cap, 4 + w), np.int64), np.zeros(1, np.int64)
    ticks = np.zeros(2, np.int64) if ticks is None else ticks
    best = K.columnar_sweep(w, first, st.n, st.ca, st.cp, st.cv, LONGEST, LEAST, keep, found, nfound, inv, ticks)
    return int(best), found[: nfound[0]]


def columnar_finding(st, w, row, tried, inv=False):
    h, o, f, m = (int(x) for x in row[:4])
    order = row[4 : 4 + w]
    src = columnar_src(order, st.n, inv)
    text_, key = complete(st, src, o, f, m)
    shown = "-".join(str(int(x) + 1) for x in order)
    how = f"written in columns {shown}, read in rows" if inv else f"read off in column order {shown}"
    return Finding("transposition + key", f"columnar, {w} columns {how}; {FAMS[f]} key of length {m} ({key}), "
                   f"{ORDERS[o]}, {st.aname}", h, len(st.cp), shared_letters(st, src, o, m), tried, text_,
                   {"columns": [int(x) for x in order], "inverse": inv, "order": o, "fam": f, "period": m, "alphabet": st.alphabet},
                   L.fit(L.letters(text_), "en"))


def polish_columnar(st, w, order, o, f, m, inv, rounds=4):
    """Rearrange columns, keeping every crib letter right, while the decryption reads more like English.

    Past about 15 columns many orders fit the cribs, because columns without a
    crib letter can go anywhere; only the language can choose between them."""
    known = len(st.cp)

    def value(ordr):
        src = columnar_src(ordr, st.n, inv)
        if score_src(st, src)[o, f, m] < known:
            return -9.0
        return L.fit(L.letters(complete(st, src, o, f, m)[0]), "en")

    order = np.array(order, np.int64)
    cur = value(order)
    for _ in range(rounds):
        changed = False
        for i in range(w):
            for j in range(w):
                if i == j:
                    continue
                swap = order.copy()
                swap[i], swap[j] = swap[j], swap[i]
                move = list(order)
                move.insert(j, move.pop(i))
                for trial in (swap, np.array(move, np.int64)):
                    v = value(trial)
                    if v > cur + 1e-9:
                        order, cur, changed = trial, v, True
                        break
        if not changed:
            break
    return order, cur


def part_name(st, w, first, inv):
    """How an every-order part is named in parts-done.txt and on the cluster's queue."""
    return f"{w}|{first}|{st.aname}|{'inverse' if inv else 'standard'}"


def columnar_part(st, w, first, inv=False, ticks=None):
    """One part of the every-order search: (best hits, findings for its full matches)."""
    best, rows = columnar_exhaustive(st, w, first, inv, ticks=ticks)
    tried = float(math.factorial(w) * 12 * LONGEST)
    return best, [columnar_finding(st, w, r, tried, inv) for r in rows]


# ---- the long run -------------------------------------------------------------


class Hunt:
    """Runs every space, quick ones first, then the long columnar searches until time is up.

    Writes findings.jsonl (every full match and each space's best), summary.txt for
    people and status.json for the app's Hunt tab to out_dir. Both are rewritten as it
    goes, and status.json at least every HEARTBEAT seconds, so they can be read at any time."""

    HEARTBEAT = 10

    def __init__(self, text, cribs, out_dir, hours=1.0, workers=None, widest_exhaustive=12, texts=None, log=print,
                 narrowest_exhaustive=2, clock=None, double=False, chaocipher=False, mixed=False):
        """hours=None means no time limit (a cluster job runs until its parts are done)."""
        self.text, self.cribs, self.out = text, cribs, Path(out_dir)
        self.deadline = None if hours is None else time.time() + hours * 3600
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        self.widest, self.texts, self.log = widest_exhaustive, texts or {}, log
        self.narrowest = narrowest_exhaustive
        self.clock = clock  # path to a World Clock city file, or None
        self.chaocipher = chaocipher  # after the quick searches, Chaocipher: keyword alphabets, then a guided search
        self.mixed = mixed  # after the quick searches, keyword transpositions with autokey and Quagmire alphabets
        self.double = double  # after the quick searches, pairs of keyword transpositions instead of every column order
        self.lock = threading.Lock()
        self.best: dict[str, Finding] = {}
        self.full: list[Finding] = []
        self.progress: dict[str, str] = {}
        self.widths: dict[str, dict] = {}  # every-order search, by width and alphabet
        self.running: dict[int, dict] = {}  # every-order parts in progress, with live counters
        self.random: dict | None = None
        self.machines: list | None = None  # computers working on a cluster job, set by the coordinator
        self.phase, self.finished = "quick searches", False
        self.out.mkdir(parents=True, exist_ok=True)
        self.began = time.time()

    def time_left(self):
        return math.inf if self.deadline is None else self.deadline - time.time()

    def record(self, f: Finding, key=None, save=True):
        """save=False when replaying results already written to findings.jsonl."""
        key = key or f.space
        with self.lock:
            if f.full:
                self.full.append(f)
                if save:
                    with open(self.out / "findings.jsonl", "a", encoding="utf-8") as fh:
                        fh.write(json.dumps({**asdict(f), "chance": f.chance, "at": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")
                if f.chance < 0.01:
                    self.log("!!! " + f.line())
            old = self.best.get(key)
            if old is None or rank(f) > rank(old):
                self.best[key] = f
        self.write_summary()

    def write_summary(self):
        with self.lock:
            left = "no time limit" if self.deadline is None else f"{max(0, self.time_left()) / 60:.0f} min left"
            lines = [f"Hunt against {len(X.letters_at(self.cribs))} known letters. Started {time.ctime(self.began)}, "
                     f"{(time.time() - self.began) / 60:.0f} min so far, {left}.", "",
                     "A FULL MATCH means some key of that model fits every known letter. It only means something if"
                     " 'expected by luck' is well below 1.", ""]
            strong = sorted((f for f in self.full if f.chance < 1), key=lambda f: f.chance)
            lines.append(f"Full matches unlikely to be luck: {len(strong)}")
            for f in strong[:50]:
                lines += ["  " + f.line(), "      " + f.text]
            lines += ["", f"Full matches easily explained by luck: {sum(f.chance >= 1 for f in self.full)}", "",
                      "Best in each space:"]
            for k, f in sorted(self.best.items()):
                lines.append(f"  {k}: " + f.line())
            lines += ["", "Progress:"] + [f"  {k}: {v}" for k, v in self.progress.items()]
            (self.out / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            self._write_status(strong)

    def _write_status(self, strong):
        """status.json: the same facts as summary.txt, structured, plus live progress of running parts."""
        now = time.time()
        known = len(X.letters_at(self.cribs))
        running = []
        for r in self.running.values():
            tried, best = (int(x) for x in r["ticks"])
            running.append({"name": r["name"], "width": r["width"], "began": r["began"],
                            "fraction": min(1.0, tried / r["total"]), "best": best,
                            **({"machine": r["machine"]} if r.get("machine") else {})})
        status = {
            "version": 1, "pid": os.getpid(), "began": self.began, "deadline": self.deadline, "updated": now,
            "workers": self.workers, "known": known, "phase": self.phase, "finished": self.finished,
            "strong": [{"line": f.line(), "text": f.text, "chance": f.chance, "fit": f.fit} for f in strong[:50]],
            "luck": sum(f.chance >= 1 for f in self.full),
            "best": [{"space": k, "line": f.line(), "hits": f.hits, "known": f.known, "full": f.full,
                      "chance": None if math.isinf(f.chance) else f.chance} for k, f in sorted(self.best.items())],
            "widths": sorted(self.widths.values(), key=lambda w: (w["width"], w["alphabet"])),
            "running": sorted(running, key=lambda r: r["began"]),
            "random": self.random,
            "notes": {k: v for k, v in self.progress.items() if not k.startswith("columnar")},
            **({"machines": self.machines} if self.machines is not None else {}),
        }
        tmp = self.out / "status.json.tmp"
        tmp.write_text(json.dumps(status, indent=1), encoding="utf-8")
        tmp.replace(self.out / "status.json")  # readers never see a half-written file

    def _heartbeat(self, stop):
        while not stop.wait(self.HEARTBEAT):
            self.write_summary()

    def quick_searches(self):
        """The quick searches, in order, as (name, function returning findings)."""
        return [("autokey", lambda: autokey(self.text, self.cribs)),
                ("running key", lambda: running_key(self.text, self.cribs, self.texts)),
                ("Berlin clock", lambda: berlin(self.text, self.cribs)),
                ("turned grids, rail fences", lambda: named_transpositions(self.text, self.cribs)),
                ("Berlin Wall and Moscow keywords", self._themes),
                ("dictionary keys", lambda: dictionary_keys(self.text, self.cribs)),
                ("Quagmire alphabets", lambda: self._module("quagmire")),
                ("Hill matrices", lambda: self._module("hill")),
                ("progressive, number and seed-grown keys", lambda: self._module("keystreams")),
                ("keyword columnar", lambda: self._module("kwcolumnar")),
                ("turned grids with Quagmire or autokey", self._grid_mixed),
                *((("World Clock", self._world_clock),) if self.clock else ()),
                ("crib checks", self._crib_checks)]

    def fold_quick(self, name, res, seconds, save=True):
        """Record one quick search's findings, wherever it ran."""
        for f in res:
            a = f.params.get("alphabet") or ""
            self.record(f, f"{f.space} ({a if a == 'KRYPTOS' else 'keyword alphabet' if a else 'ordinary'})"
                        if not f.full else None, save=save)
        full = [f for f in res if f.full]
        self.progress[name] = (f"done in {seconds:.0f} s, {len(full)} full matches, "
                               f"{sum(f.chance < 1 for f in full)} unlikely to be luck")
        self.log(f"{name}: done, best {max((f.hits for f in res), default=0)}/{len(X.letters_at(self.cribs))}")

    def quick(self):
        for name, fn in self.quick_searches():
            t = time.time()
            self.progress[name] = "running"
            self.write_summary()
            self.fold_quick(name, fn(), time.time() - t)
        self.write_summary()

    def double_columnar(self):
        """Pairs of keyword transpositions, then a repeating key (see double.py), until the deadline."""
        from .double import Double

        self.phase = "double columnar"
        self.log("Double columnar: building the keyword arrangements (about 2 minutes)")
        d = Double(self.text, self.cribs, self.workers, self.log, self.out / "double-done.txt")
        seen = 0

        def update(d):
            nonlocal seen
            new, seen = d.found[seen:], len(d.found)
            for f in d.found + list(d.best.values()):
                f.tried = d.tried()
            for f in new:
                self.record(f)
            with self.lock:
                self.progress.update(d.progress)
                self.progress["double columnar, luck"] = f"{d.luck:,} full matches luck explains (counted, not kept)"
                for a, f in d.best.items():
                    old = self.best.get(f"double columnar ({a})")
                    if old is None or f.hits >= old.hits:
                        self.best[f"double columnar ({a})"] = f
            self.write_summary()

        d.run(self.deadline, update)
        update(d)

    def chao(self):
        """Chaocipher (see chaocipher.py): every keyword alphabet pair, then a guided search until the deadline."""
        from .chaocipher import Chao

        self.phase = "Chaocipher"
        ch = Chao(self.text, self.cribs, self.workers, self.log, self.out / "chaocipher-done.txt")
        seen = 0
        last = [0.0]
        busy = threading.Lock()  # annealing threads report at once; one update at a time is enough

        def update(ch, force=False):
            if not busy.acquire(blocking=force):
                return
            try:
                _update(ch, force)
            finally:
                busy.release()

        def _update(ch, force):
            nonlocal seen
            if not force and time.time() - last[0] < 2:
                return
            last[0] = time.time()
            with self.lock:
                new, seen = ch.found[seen:], len(ch.found)
                self.progress.update(ch.progress)
                if ch.best:
                    ch.best.tried = ch.tried()
                    self.best["Chaocipher, keyword alphabets"] = ch.best
                if ch.anneal_best:
                    self.best["Chaocipher, guided search"] = ch.anneal_best
            for f in new:
                self.record(f)
            self.write_summary()

        ch.keywords(self.deadline, update)
        update(ch, True)
        if self.time_left() > 0:
            ch.anneal(self.deadline, on_progress=update)
        update(ch, True)

    def mixed_phase(self):
        """Keyword transpositions with autokey, then with Quagmire alphabets keyword by keyword (see mixed.py)."""
        from .mixed import Mixed

        self.phase = "transposition with Quagmire or autokey"
        self.log("Transposition with Quagmire or autokey: building the keyword arrangements (about a minute)")
        mx = Mixed(self.text, self.cribs, self.workers, self.log, self.out / "mixed-done.txt")
        seen = 0
        last = [0.0]
        busy = threading.Lock()  # worker threads report at once; one update at a time is enough

        def update(mx, force=False):
            nonlocal seen
            if not busy.acquire(blocking=force):
                return
            try:
                if not force and time.time() - last[0] < 2:
                    return
                last[0] = time.time()
                with mx.lock:
                    new, seen = mx.found[seen:], len(mx.found)
                    progress = dict(mx.progress)
                    bests = dict(mx.best)
                    luck = mx.luck
                tried = mx.tried()
                for f in new + list(bests.values()):
                    f.tried = tried
                for f in new:
                    self.record(f)
                with self.lock:
                    self.progress.update(progress)
                    self.progress["transposition with Quagmire or autokey, luck"] = (
                        f"{luck:,} more full matches luck explains (counted, not kept)")
                    for k, f in bests.items():
                        self.best[f"transposition with {k}"] = f
                self.write_summary()
            finally:
                busy.release()

        mx.run(self.deadline, update)
        update(mx, True)

    def _module(self, name):
        import importlib

        return importlib.import_module(f".{name}", __package__).search(self.text, self.cribs)

    def _crib_checks(self):
        """The fast searches again with each crib alone, shifted, and one letter left out (see robust.py)."""
        import dataclasses

        from . import robust

        clocks = [self.clock] if self.clock else []
        return [dataclasses.replace(f, space=f"crib check: {group}")
                for group, _, _, res in robust.run(self.text, self.cribs, clocks, log=self.log) for f in res]

    def _grid_mixed(self):
        from . import mixed

        return mixed.grid_search(self.text, self.cribs, workers=self.workers)

    def _themes(self):
        from . import themes

        return themes.search(self.text, self.cribs)

    def _world_clock(self):
        from . import worldclock

        return worldclock.search(self.text, self.cribs, worldclock.load(self.clock))

    def columnar_parts(self):
        """Every part of the every-order search, narrowest first: (setup, width, first column, inverse)."""
        sts = setups(self.text, self.cribs)
        return [(st, w, first, inv) for w in range(self.narrowest, self.widest + 1) for first in range(w)
                for st in sts for inv in (False, True)]

    def ledger(self):
        """Names of the every-order parts finished so far, from parts-done.txt."""
        path = self.out / "parts-done.txt"
        return set(path.read_text(encoding="utf-8").split("\n")) - {""} if path.exists() else set()

    def start_widths(self, finished):
        """Progress counters for each width and alphabet, counting parts an earlier run finished."""
        for w in range(self.narrowest, self.widest + 1):
            for aname in map(alphabet_name, ALPHABETS):
                self.widths[f"columnar {w} ({aname})"] = {
                    "name": f"columnar {w} ({aname})", "width": w, "alphabet": aname,
                    "done": sum(line.startswith(f"{w}|") and f"|{aname}|" in line for line in finished),
                    "total": 2 * w, "best": None, "part_seconds": []}
        for key, wd in self.widths.items():  # parts an earlier run finished, so progress reads n of 2w
            if wd["done"]:
                self.progress[key] = f"{wd['done']}/{wd['total']} parts, finished by an earlier run"

    def fold_part(self, name, best, findings, seconds, save=True):
        """Record one finished every-order part, wherever it ran. save=False replays a result already on disk."""
        w, _, aname, _ = name.split("|")
        w = int(w)
        known = len(X.letters_at(self.cribs))
        for f in findings:
            self.record(f, save=save)
        with self.lock:
            if save:
                with open(self.out / "parts-done.txt", "a", encoding="utf-8") as fh:
                    fh.write(name + "\n")
            key = f"columnar {w} ({aname})"
            wd = self.widths[key]
            wd["done"] += 1
            wd["best"] = max(best, wd["best"] or 0)
            wd["part_seconds"].append(round(seconds, 1))
            self.progress[key] = f"{wd['done']}/{wd['total']} parts, best {wd['best']}/{known}, last part {seconds:.0f} s"
            b = self.best.get(f"columnar exhaustive ({aname})")
            if b is None or best > b.hits:
                self.best[f"columnar exhaustive ({aname})"] = Finding(
                    "transposition + key", f"every columnar order, best found with {w} columns", best, known)
        self.write_summary()

    def exhaustive(self):
        self.phase = "every column order"
        jobs = self.columnar_parts()
        # Finished parts are listed in parts-done.txt, so a run that was interrupted can resume.
        finished = self.ledger()
        before = len(jobs)
        jobs = [j for j in jobs if part_name(*j) not in finished]
        if before > len(jobs):
            self.log(f"Skipping {before - len(jobs)} columnar parts finished by an earlier run (see {self.out / 'parts-done.txt'}).")
        self.start_widths(finished)
        ids = iter(range(1 << 62))

        def run(job):
            st, w, first, inv = job
            if self.time_left() < 0:
                return
            t = time.time()
            me, ticks = next(ids), np.zeros(2, np.int64)
            with self.lock:
                self.running[me] = {"name": f"columnar {w} ({st.aname})", "width": w, "began": t, "ticks": ticks,
                                    "total": math.factorial(w - 1)}
            try:
                best, findings = columnar_part(st, w, first, inv, ticks)
            finally:
                with self.lock:
                    del self.running[me]
            self.fold_part(part_name(*job), best, findings, time.time() - t)

        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(run, jobs))

    def anneal(self, widths=range(13, 25), steps=300_000):
        """Random restarts over wider columnar grids until the deadline, every combination
        of width, direction, alphabet, order, family and period in turn."""
        self.phase = "random search of wider grids"
        sts = setups(self.text, self.cribs)
        combos = [(st, w, inv, o, f, m) for w in widths for st in sts for inv in (False, True) for o in range(2)
                  for f in range(3) for m in range(1, LONGEST + 1)]
        combos = [c for c in combos if c[3] == 1 or shared_letters(c[0], columnar_src(np.arange(c[1]), c[0].n, c[2]), 0, c[5]) >= LEAST]
        nxt, runs = [0], [0]
        self.random = {"runs": 0, "combinations": len(combos), "narrowest": widths.start, "widest": widths.stop - 1}

        def worker(seed):
            K.seed(seed)
            r = np.random.default_rng(seed)
            while self.time_left() > 0:
                with self.lock:
                    st, w, inv, o, f, m = combos[nxt[0] % len(combos)]
                    nxt[0] += 1
                order = r.permutation(w).astype(np.int64)
                h = K.anneal_columnar_cribs(w, st.n, st.ca, st.cp, st.cv, o, f, m, steps, order, inv)
                src = columnar_src(order, st.n, inv)
                sh = shared_letters(st, src, o, m)
                with self.lock:
                    runs[0] += 1
                    self.random["runs"] = runs[0]
                    self.progress["columnar random search"] = (f"{runs[0]:,} runs, each of {len(combos):,} combinations tried "
                                                               f"{runs[0] // len(combos)} times, widths {widths.start}-{widths.stop - 1}")
                if sh < LEAST:
                    continue
                if h == len(st.cp):
                    order, _ = polish_columnar(st, w, order, o, f, m, inv)
                fnd = columnar_finding(st, w, np.array([h, o, f, m, *order], np.int64),
                                       float(math.factorial(w) * 12 * LONGEST), inv)
                self.record(fnd, f"columnar random search ({st.aname})")

        with ThreadPoolExecutor(self.workers) as pool:
            list(pool.map(worker, np.random.default_rng().integers(1 << 30, size=self.workers).tolist()))

    def run(self):
        self.log(f"Writing to {self.out}. Using {self.workers} threads until {time.ctime(self.deadline)}.")
        stop = threading.Event()
        threading.Thread(target=self._heartbeat, args=(stop,), daemon=True).start()
        try:
            self.quick()
            if self.double and self.time_left() > 0:
                self.double_columnar()
            if self.chaocipher and self.time_left() > 0:
                self.chao()
            if self.mixed and self.time_left() > 0:
                self.mixed_phase()
            other = self.double or self.chaocipher or self.mixed
            if not other and self.time_left() > 0:
                self.exhaustive()
            if not other and self.time_left() > 0:
                self.anneal()
        finally:
            stop.set()
            self.phase, self.finished = "finished", True
            self.write_summary()
        self.log(f"Finished. {len(self.full)} full matches, {sum(f.chance < 1 for f in self.full)} unlikely to be luck. "
                 f"See {self.out / 'summary.txt'}.")
        return self


def load_texts(folder):
    """Every .txt file in a folder, for running-key tests."""
    return {p.stem: p.read_text(encoding="utf-8", errors="ignore") for p in sorted(Path(folder).glob("*.txt"))} if folder else {}
