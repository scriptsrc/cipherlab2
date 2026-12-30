"""A keyword transposition combined with a Quagmire or an autokey, tested exactly against the cribs.

Until now every transposition search paired the moving of letters only with a plain repeating
key. Here each keyword arrangement (every word in the keyword lists, standard or Myszkowski,
written in rows or in columns, as in kwcolumnar.py) is combined with:

  * autokey (the key extends itself from the text), with plaintext or ciphertext feeding the
    key, Vigenère, Beaufort or variant Beaufort, primers of 1 to LONGEST letters, applied before
    or after moving the letters, in the ordinary and KRYPTOS alphabets;
  * a Quagmire: a keyword plain alphabet, cipher alphabet or both (Quagmire I, II, III, and IV
    against KRYPTOS), with a repeating key of every testable length, before or after.

For each arrangement, only where the 24 known letters land is needed (all of the text for
autokey before moving letters), so each test costs microseconds. Autokey covers every
arrangement in a few minutes. Quagmire alphabets are far more numerous, so they go keyword by
keyword: the Kryptos and theme words first, then the commonest words, each with all five
ways of using it against every arrangement. Finished keywords are listed in mixed-done.txt.

The same tests run over K3's kind of transposition instead (grid_search): every turned grid (one
or two turns, rows of 2 to n/2, either direction) and rail fence the hunt knows, each also undone
the other way. That is 22,188 arrangements against K4, not 1.77 million, so it is about 80 times
faster.
"""
import os
import threading
import time

import numpy as np

from . import kernels as K, lang as L, themes as T
from . import cribs as X
from .ciphers import keyed_alphabet
from .double import KRYPTOS_WORDS
from .hunt import FAMS, LEAST, LONGEST, ORDERS, Finding, setups  # noqa: F401
from .kwcolumnar import arrangements

SPACE = "transposition with Quagmire or autokey"
GRID_SPACE = "turned grid or rail fence with Quagmire or autokey"
FEEDS = ("ciphertext feeds the key", "plaintext feeds the key")
CHUNK = 4096
KEPT = 50  # full matches luck explains: kept and decrypted up to this many, then only counted


def _alpha_pos(word):
    s = keyed_alphabet(word)
    alpha = np.array([ord(ch) - 65 for ch in s], np.int64)
    return alpha, np.argsort(alpha)


def quagmire_pairs(word):
    """The five ways of using a keyword in a Quagmire: (plain keyword, cipher keyword, label).
    Pairs the plain searches already cover (both sides ordinary, or both KRYPTOS) are left out."""
    w = "".join(ch for ch in word.upper() if "A" <= ch <= "Z")
    out = [(w, "", "Quagmire I"), ("", w, "Quagmire II"), (w, w, "Quagmire III"),
           (w, "KRYPTOS", "Quagmire IV"), ("KRYPTOS", w, "Quagmire IV")]
    return [(p, c, lab) for p, c, lab in out
            if keyed_alphabet(p) != keyed_alphabet(c) or keyed_alphabet(p) not in (keyed_alphabet(""), keyed_alphabet("KRYPTOS"))]


def build_table(words, n):
    """Every distinct keyword arrangement as int8 rows: row 2i is arrangement i written in rows,
    row 2i+1 the same written in columns. Returns (rows, [(word, kind)] per arrangement)."""
    arr = arrangements(words, n)
    t = np.empty((2 * len(arr), n), np.int8)
    labels = []
    for i, (w, kind, src) in enumerate(arr):
        t[2 * i] = src
        t[2 * i + 1] = np.argsort(src)
        labels.append((w, kind))
    return t, labels


def _keyword_name(label, other_way):
    w, kind = label
    how = "written in columns, read in rows" if other_way else "written in rows, read off by columns"
    return f"{kind} columnar keyed by {w} ({len(w)} columns, {how})"


def _grid_name(label, other_way):
    return label + (", undone the other way" if other_way else "")


def grid_table(n):
    """K3's kind of transposition: every turned grid and rail fence in hunt.transpositions, as int8
    rows. Row 2i is arrangement i, row 2i+1 its inverse. Returns (rows, names, describe)."""
    from .hunt import transpositions

    named = transpositions(n)
    t = np.empty((2 * len(named), n), np.int8)
    for i, (_, src) in enumerate(named):
        t[2 * i] = src
        t[2 * i + 1] = np.argsort(src)
    return t, [name for name, _ in named], _grid_name


class Mixed:
    def __init__(self, text, cribs, workers=None, log=print, done_file=None, words=None, alphabet_words=None,
                 table=None, space=SPACE):
        """table, if given, is (rows, labels, describe) as grid_table returns, in place of the keyword
        arrangements; space names the results."""
        self.text, self.cribs, self.log = text, cribs, log
        self.c = L.letters(text).astype(np.int64)
        self.n = len(self.c)
        self.workers = workers or max(1, (os.cpu_count() or 2) - 1)
        known = X.letters_at(cribs)
        self.cp = np.array(list(known), np.int64)
        self.plain = np.array(list(known.values()), np.int64)
        self.done_file = done_file
        self.done = set(done_file.read_text(encoding="utf-8").split("\n")) if done_file and done_file.exists() else set()
        self.space = space
        if table is not None:
            self.srcs, self.labels, self.describe = table
        else:
            self.srcs, self.labels = build_table(words or L.keywords() + L.keywords_extra(), self.n)
            self.describe = _keyword_name
        if alphabet_words is None:
            alphabet_words = list(dict.fromkeys(KRYPTOS_WORDS + list(T.words()) + L.keywords()))
        self.alphabet_words = [w for w in dict.fromkeys(w.upper() for w in alphabet_words) if len(w) >= 3]
        self.found, self.best, self.progress = [], {}, {}
        self.luck = 0
        self.auto_rows = 0
        self.quag_tests = 0
        self.lock = threading.Lock()
        self.screen_report = None

    # ---- bookkeeping ----------------------------------------------------------

    def _mark(self, label):
        self.done.add(label)
        if self.done_file:
            with open(self.done_file, "a", encoding="utf-8") as fh:
                fh.write(label + "\n")

    def tried(self):
        return float(self.auto_rows * 2 * 2 * 3 * LONGEST + self.quag_tests * 2 * 3 * LONGEST)

    def _name(self, row):
        return self.describe(self.labels[row // 2], row % 2 == 1)

    def _keep(self, f, decrypt):
        with self.lock:
            if f.chance >= 1 and sum(1 for x in self.found if x.chance >= 1) >= KEPT:
                self.luck += 1
                return
            f.text = decrypt()
            self.found.append(f)

    def _parallel(self, rows, fn):
        """Run fn(lo, hi) over row ranges on every worker."""
        chunks = [(lo, min(lo + CHUNK, rows)) for lo in range(0, rows, CHUNK)]
        it = iter(chunks)
        take = threading.Lock()

        def work():
            while True:
                with take:
                    nxt = next(it, None)
                if nxt is None:
                    return
                fn(*nxt)

        threads = [threading.Thread(target=work) for _ in range(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    # ---- autokey --------------------------------------------------------------

    def autokey(self, deadline=float("inf"), on_progress=None):
        for st in setups(self.text, self.cribs):
            label = f"autokey|{st.alphabet}"
            if label in self.done or time.time() > deadline:
                self.auto_rows += len(self.srcs) if label in self.done else 0
                continue
            A, S, Z = K.autokey_tables(st.ca, LONGEST)
            crib_at = np.full(self.n, -1, np.int64)
            crib_at[st.cp] = np.arange(len(st.cp))
            rows = len(self.srcs)
            hits = np.empty(rows, np.int64)
            code = np.empty(rows, np.int64)
            done = [0]

            def run(lo, hi):
                K.ta_batch(self.srcs[lo:hi], st.ca, st.cp, st.cv, crib_at, A, S, Z, LONGEST, LEAST,
                           hits[lo:hi], code[lo:hi])
                with self.lock:
                    done[0] += hi - lo
                    self.progress[f"{self.space}: autokey ({st.aname})"] = f"{done[0]:,}/{rows:,} arrangements"
                if on_progress:
                    on_progress(self)

            self._parallel(rows, run)
            self.auto_rows += rows
            b = int(hits.argmax())
            self._autokey_findings(st, b, int(code[b]), hits[b], A, S, Z, crib_at, best=True)
            for r in np.nonzero(hits == len(st.cp))[0]:
                self._autokey_full(st, int(r), A, S, Z, crib_at)
            self._mark(label)
            if on_progress:
                on_progress(self)

    def _decode(self, code):
        m = code % (LONGEST + 1)
        rest = code // (LONGEST + 1)
        return rest // 6, (rest // 3) % 2, rest % 3, m  # order, feed, fam, m

    def _autokey_full(self, st, row, A, S, Z, crib_at):
        """Every autokey model that fits all the cribs for this arrangement."""
        src = self.srcs[row].astype(np.int64)
        n = len(st.cp)
        scratch = (np.empty(n, np.int64), np.empty(n, np.int64), np.zeros((LONGEST + 1, 26), np.int64),
                   np.zeros(LONGEST + 1, np.int64))
        for o in range(2):
            for feed in range(2):
                for f in range(3):
                    for m in range(1, LONGEST + 1):
                        h, tested = K.autokey_score(src, st.ca, st.cp, st.cv, crib_at, A, S, Z, o, feed, f, m, *scratch)
                        if h == n and tested >= LEAST:
                            self._autokey_findings(st, row, ((o * 2 + feed) * 3 + f) * (LONGEST + 1) + m, h, A, S, Z,
                                                   crib_at, tested=tested)

    def _autokey_findings(self, st, row, code, hits, A, S, Z, crib_at, best=False, tested=None):
        o, feed, f, m = self._decode(code)
        src = self.srcs[row].astype(np.int64)
        n = len(st.cp)
        if tested is None:
            scratch = (np.empty(n, np.int64), np.empty(n, np.int64), np.zeros((LONGEST + 1, 26), np.int64),
                       np.zeros(LONGEST + 1, np.int64))
            _, tested = K.autokey_score(src, st.ca, st.cp, st.cv, crib_at, A, S, Z, o, feed, f, m, *scratch)
        what = (f"{self._name(row)}, {FAMS[f]} autokey ({FEEDS[feed]}), primer length {m}, "
                f"{'autokey, then move letters' if o == 0 else 'move letters, then autokey'}, {st.aname}")
        fi = Finding(self.space, ("best autokey: " if best else "") + what, int(hits), n, int(tested), self.tried(),
                     params={"row": row, "order": o, "feed": feed, "fam": f, "period": m, "alphabet": st.alphabet})
        decrypt = lambda: self._autokey_text(st, src, o, feed, f, m, A, S, Z)
        if best:
            fi.text = decrypt()
            with self.lock:
                old = self.best.get(f"autokey ({st.aname})")
                if old is None or fi.hits > old.hits:
                    self.best[f"autokey ({st.aname})"] = fi
        else:
            self._keep(fi, decrypt)

    def _autokey_text(self, st, src, o, feed, f, m, A, S, Z):
        """Decrypt as far as the cribs fix it; ? where a primer letter is unknown."""
        N, c = self.n, st.ca
        P = np.full(N, -1, np.int64)
        known = dict(zip(st.cp.tolist(), st.cv.tolist()))
        if o == 1:  # move letters, then autokey: recover Y (the moved text), then P[i] = Y[src[i]]
            Y = np.full(N, -1, np.int64)
            if feed == 0:
                for j in range(m, N):
                    Y[j] = Z[f, m, j]
                for p, v in known.items():
                    Y[src[p]] = v
            else:
                prim = {}
                for p, v in known.items():
                    j = int(src[p])
                    prim.setdefault(j % m, (S[f, m, j] * (v - A[f, m, j])) % 26)
                for j in range(N):
                    if j % m in prim:
                        Y[j] = (A[f, m, j] + S[f, m, j] * prim[j % m]) % 26
            P = np.where(Y[src] >= 0, Y[src], -1)
        else:  # autokey, then move letters: Y[i] = C[src[i]] is the autokey ciphertext in plaintext order
            Y = c[src]
            if feed == 0:
                for i in range(m, N):
                    P[i] = K._plain_of(Y[i], Y[i - m], f)
                for p, v in known.items():
                    P[p] = v
            else:
                for p, v in known.items():
                    P[p] = v
                for r in range(m):  # one known letter fixes its whole class, forwards and backwards
                    idx = list(range(r, N, m))
                    seed = next((k for k, i in enumerate(idx) if P[i] >= 0), None)
                    if seed is None:
                        continue
                    for k in range(seed + 1, len(idx)):
                        P[idx[k]] = K._plain_of(Y[idx[k]], P[idx[k - 1]], f)
                    for k in range(seed, 0, -1):  # P[i-m] is the key that turned P[i] into Y[i]
                        P[idx[k - 1]] = K.need_key(Y[idx[k]], P[idx[k]], f)
        return "".join("?" if v < 0 else chr(65 + st.alpha[v]) for v in P)

    # ---- Quagmire -------------------------------------------------------------

    def quagmire(self, deadline=float("inf"), on_progress=None):
        rows = len(self.srcs)
        todo = [w for w in self.alphabet_words if f"quagmire|{w}" not in self.done]
        finished = len(self.alphabet_words) - len(todo)
        self.quag_tests += finished * rows * 5
        started, count = time.time(), 0
        for w in todo:
            if time.time() > deadline:
                break
            self._quag_word(w, rows)
            count += 1
            finished += 1
            self._mark(f"quagmire|{w}")
            per = (time.time() - started) / count
            left = len(self.alphabet_words) - finished
            room = max(0.0, deadline - time.time()) / per if per else 0
            when = (f"about {left * per / 3600:.1f} h to finish" if room >= left else
                    f"about {int(room):,} more keywords before the run's time is up")
            with self.lock:
                self.progress[f"{self.space}: Quagmire keywords"] = (
                    f"{finished:,}/{len(self.alphabet_words):,} keywords (now {w}), {per:.0f} s per keyword, {when}")
            if on_progress:
                on_progress(self)

    def _quag_word(self, w, rows):
        pairs = quagmire_pairs(w)
        tabs = []
        for p, c, lab in pairs:
            palpha, ppos = _alpha_pos(p)
            calpha, cpos = _alpha_pos(c)
            tabs.append((p, c, lab, palpha, ppos, calpha, cpos))
        ca_rows = np.array([t[6][self.c] for t in tabs], np.int64)
        cv_rows = np.array([t[4][self.plain] for t in tabs], np.int64)
        hits = np.empty((rows, len(tabs)), np.int64)
        code = np.empty((rows, len(tabs)), np.int64)
        self._parallel(rows, lambda lo, hi: K.tq_batch(self.srcs[lo:hi], self.cp, ca_rows, cv_rows, LONGEST, LEAST,
                                                       hits[lo:hi], code[lo:hi]))
        self.quag_tests += rows * len(tabs)
        n = len(self.cp)
        b = np.unravel_index(int(hits.argmax()), hits.shape)
        self._quag_finding(tabs[b[1]], int(b[0]), int(code[b]), int(hits[b]), ca_rows[b[1]], cv_rows[b[1]], best=True)
        for r, q in zip(*np.nonzero(hits == n)):
            self._quag_full(tabs[q], int(r), ca_rows[q], cv_rows[q])

    def _quag_full(self, tab, row, ca, cv):
        src = self.srcs[row].astype(np.int64)
        n = len(self.cp)
        best = np.full((2, 3, LONGEST + 1), -1, np.int64)
        K.periodic_after_moving(src[self.cp], ca, self.cp, cv, LONGEST, LEAST, np.empty(n, np.int64),
                                np.empty(n, np.int64), np.zeros((LONGEST + 1, 26), np.int64),
                                np.zeros(LONGEST + 1, np.int64), best)
        for o, f, m in zip(*np.nonzero(best == n)):
            if f == 2:  # variant Beaufort under a Quagmire is Vigenère with the key negated
                continue
            self._quag_finding(tab, row, int(o) * 3 * (LONGEST + 1) + int(f) * (LONGEST + 1) + int(m), n, ca, cv)

    def _quag_model(self, tab, row, code, hits, best=False):
        """The Finding for one arrangement, alphabet pair and key shape, not yet decrypted or kept."""
        p, c, lab = tab[:3]
        m = code % (LONGEST + 1)
        f = (code // (LONGEST + 1)) % 3
        o = code // (3 * (LONGEST + 1))
        src = self.srcs[row].astype(np.int64)
        slots = (self.cp if o == 0 else src[self.cp]) % m
        shared = len(self.cp) - len(set(slots.tolist()))
        alph = f"plain {p or 'ordinary'}, cipher {c or 'ordinary'}"
        what = f"{self._name(row)}, {lab} ({alph}), {FAMS[f]} key of length {m}, {ORDERS[o]}"
        return Finding(self.space, ("best Quagmire: " if best else "") + what, hits, len(self.cp), shared, self.tried(),
                       params={"row": row, "plain": p, "cipher": c, "order": o, "fam": f, "period": m})

    def _quag_finding(self, tab, row, code, hits, ca, cv, best=False):
        fi = self._quag_model(tab, row, code, hits, best)
        o, f, m = fi.params["order"], fi.params["fam"], fi.params["period"]
        decrypt = lambda: self._quag_text(self.srcs[row].astype(np.int64), o, f, m, ca, cv, tab[3])
        if best:
            fi.text = decrypt()
            with self.lock:
                old = self.best.get("Quagmire")
                if old is None or fi.hits > old.hits:
                    self.best["Quagmire"] = fi
        else:
            self._keep(fi, decrypt)

    def _quag_text(self, src, o, f, m, ca, cv, palpha):
        """Decrypt with the key letters the cribs fix (commonest per slot); ? for free slots."""
        votes = {}
        for p, v in zip(self.cp.tolist(), cv.tolist()):
            s = (p if o == 0 else int(src[p])) % m
            votes.setdefault(s, {}).setdefault(int(K.need_key(ca[src[p]], v, f)), 0)
            votes[s][int(K.need_key(ca[src[p]], v, f))] += 1
        key = {s: max(d, key=d.get) for s, d in votes.items()}
        out = []
        for i in range(self.n):
            s = (i if o == 0 else int(src[i])) % m
            out.append("?" if s not in key else chr(65 + palpha[K._plain_of(ca[src[i]], key[s], f)]))
        return "".join(out)

    def screen(self, on_progress=None):
        """The statistics screen (screen.py) over the same arrangements, written to screen.txt."""
        from .screen import Screen

        if "screen" in self.done:
            return
        sc = Screen(self.text, self.cribs, self.srcs, self._name, self.workers, self.log).run()
        with self.lock:
            self.progress.update(sc.progress)
            self.screen_report = sc.report()
        if self.done_file:
            (self.done_file.parent / "screen.txt").write_text(self.screen_report + "\n", encoding="utf-8")
        self._mark("screen")
        if on_progress:
            on_progress(self)

    def run(self, deadline=float("inf"), on_progress=None):
        self.screen(on_progress)
        self.autokey(deadline, on_progress)
        self.quagmire(deadline, on_progress)
        return self


def search(text, cribs, words=None, alphabet_words=None, workers=None, log=None, table=None, space=SPACE):
    """Autokey with every arrangement, and Quagmire with the given alphabet keywords (default: the
    Kryptos and theme words only, so a standalone run takes minutes)."""
    if alphabet_words is None:
        alphabet_words = KRYPTOS_WORDS + list(T.words())
    mx = Mixed(text, cribs, workers, log or (lambda m: None), words=words, alphabet_words=alphabet_words,
               table=table, space=space)
    mx.run()
    for f in mx.found + list(mx.best.values()):
        f.tried = mx.tried()
    return mx.found + list(mx.best.values())


def grid_search(text, cribs, alphabet_words=None, workers=None, log=None):
    """Turned grids and rail fences with autokey, and with Quagmire alphabets (default: the Kryptos
    and theme words, about two minutes)."""
    return search(text, cribs, alphabet_words=alphabet_words, workers=workers, log=log,
                  table=grid_table(len(L.letters(text))), space=GRID_SPACE)


def report(text, cribs, log=None, grids=False):
    found = grid_search(text, cribs, log=log) if grids else search(text, cribs, log=log)
    strong = sorted((f for f in found if f.full and f.chance < 1 and not f.model.startswith("best")), key=lambda f: f.chance)
    luck = [f for f in found if f.full and f.chance >= 1 and not f.model.startswith("best")]
    what = "Turned grids and rail fences" if grids else "Keyword transposition"
    lines = [f"{what} with autokey or a Quagmire (Kryptos and theme words as alphabet keywords).", "",
             f"Full matches unlikely to be luck: {len(strong)}"]
    for f in strong[:20]:
        lines += ["  " + f.line(), "      " + f.text]
    lines += [f"Full matches explained by luck: {len(luck)}"]
    for f in sorted(luck, key=lambda f: f.chance)[:5]:
        lines += ["  " + f.line()]
    lines += ["", "Best of each:"] + ["  " + f.line() for f in found if f.model.startswith("best")]
    return "\n".join(lines)
