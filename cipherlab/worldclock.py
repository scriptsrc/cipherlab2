"""Searches built on the World Clock (Weltzeituhr) at Alexanderplatz, which Sanborn's
2025 letter says BERLINCLOCK refers to.

The clock is a drum of 24 faces, one per time zone, each engraved with city names.
Its cities come from a text file, read from photos: world-clock-cities.txt for today's
clock, world-clock-cities-1990.txt for the clock when K4 was made. A line per face:

    +3: MOSKAU, BAGDAD, NAIROBI
    ENE: +3          (optional: the face that points east-northeast)

Faces are taken to run round the drum in order of their offsets, as listed.

What is tested, each exactly against the cribs, with what luck alone would match:
  * the city names read round the drum as a running key, both ways, from every letter
    and from the start of each face (and from the east-northeast face, if marked);
  * each city name, and each face's names joined, as a repeating key, in the ordinary,
    KRYPTOS and city-keyed alphabets;
  * each city name as the keyword of a mixed alphabet, with any repeating key;
  * 24 columns, one per face, read starting at each face in turn, both ways, then a
    repeating key.
A key with one letter per face, repeating every 24 letters (a time zone's hour, or its
offset, per face), needs no file: every repeating key of length 24 is already ruled out.
"""
import re
from pathlib import Path

import numpy as np

from . import cribs as X, kernels as K, lang as L
from .hunt import (FAMS, LEAST, LONGEST, ORDERS, Finding, Setup, _plain, columnar_src, complete, score_src,
                   setups, shared_letters)

SPACE = "World Clock"
FACE = re.compile(r"^\s*(UTC)?\s*([+\-−]?\d{1,2})(?::?(\d\d))?\s*:\s*(.*)$", re.I)


class Clock:
    def __init__(self, faces, ene=None):
        self.faces = faces  # [(label, [names])], in order round the drum
        self.ene = ene  # index into faces, or None

    @property
    def cities(self):
        return [n for _, names in self.faces for n in names]

    def describe(self):
        filled = sum(bool(names) for _, names in self.faces)
        ene = f", east-northeast face {self.faces[self.ene][0]}" if self.ene is not None else ""
        return f"{len(self.cities)} cities on {filled} of {len(self.faces)} faces{ene}"


def load(path):
    faces, ene_label = [], None
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.upper().startswith("ENE:"):
            ene_label = norm_label(line[4:].strip())
            continue
        m = FACE.match(line)
        if not m:
            raise ValueError(f"Can't read this line of {path}: {raw!r}. Expected '+3: CITY, CITY'.")
        label = norm_label(m[2] + (":" + m[3] if m[3] else ""))
        names = [n.strip() for n in m[4].split(",") if L.letters(n).size]
        faces.append((label, names))
    ene = None
    if ene_label is not None:
        labels = [f for f, _ in faces]
        if ene_label not in labels:
            raise ValueError(f"ENE names face {ene_label}, which isn't in the file.")
        ene = labels.index(ene_label)
    return Clock(faces, ene)


def norm_label(s):
    s = s.replace("−", "-").replace("UTC", "").replace("utc", "").strip()
    if not s.startswith(("+", "-")):
        s = "+" + s
    sign, rest = s[0], s[1:]
    hours, _, mins = rest.partition(":")
    return f"{sign if int(hours) or mins else '+'}{int(hours)}" + (f":{mins}" if mins else "")


def drum_text(clock, upwards=False):
    """Letters of every name round the drum, twice round so any start is covered, and where each face starts."""
    body, starts = [], []
    for _, names in clock.faces:
        starts.append(sum(len(b) for b in body))
        for n in (reversed(names) if upwards else names):
            body.append(L.letters(n).astype(np.int64))
    once = np.concatenate(body) if body else np.zeros(0, np.int64)
    return np.concatenate([once, once]), starts, len(once)


def running_drum(text, cribs, clock):
    out = []
    for upwards in (False, True):
        doubled, starts, T = drum_text(clock, upwards)
        for st in setups(text, cribs):
            if T < st.n:
                continue
            for backwards in (False, True):
                k = st.pos[doubled[::-1].copy() if backwards else doubled]
                offs = np.arange(T)  # every start once round
                # where each face begins, read in this direction
                ends = starts[1:] + [T]
                face_at = [T - e if backwards else s for s, e in zip(starts, ends)]
                face_at = [f % T for f in face_at]
                for fam in range(3):
                    need = np.array([K.need_key(st.ca[p], v, fam) for p, v in zip(st.cp, st.cv)])
                    hits = (k[offs[:, None] + st.cp[None, :]] == need[None, :]).sum(1)
                    way = (f"names read {'up' if upwards else 'down'} each face, "
                           f"{'against' if backwards else 'in'} offset order")
                    groups = [("any letter", offs, 2 * 2 * 2 * 3 * T)]
                    groups.append(("start of a face", np.array(face_at), 2 * 2 * 2 * 3 * len(face_at)))
                    if clock.ene is not None:
                        groups.append(("east-northeast face", np.array([face_at[clock.ene]]), 2 * 2 * 2 * 3))
                    for where, at, tried in groups:
                        o = int(at[hits[at].argmax()])
                        face = next((clock.faces[i][0] for i, f in enumerate(face_at) if f == o), None)
                        from_ = f"face {face}" if face else f"letter {o + 1}"
                        f = Finding(SPACE, f"running key from {where}: city names round the drum ({way}), from {from_}, "
                                           f"{FAMS[fam]}, {st.aname}", int(hits[o]), len(st.cp), len(st.cp), float(tried),
                                    params={"model": "drum", "where": where, "offset": o, "upwards": upwards,
                                            "backwards": backwards, "fam": fam, "alphabet": st.alphabet})
                        if f.full:
                            f.text = st.letters(_plain(fam, st.ca, k[o : o + st.n]))
                        out.append(f)
    return out


def keywords(clock):
    words = {}
    for n in clock.cities:
        w = L.to_text(L.letters(n))
        if len(w) >= 3:
            words.setdefault(w, f"{n}")
    for label, names in clock.faces:
        if len(names) > 1:
            w = L.to_text(L.letters("".join(names)))
            words.setdefault(w, f"face {label} joined")
    return words


def repeating_keywords(text, cribs, clock):
    return repeating_words(text, cribs, keywords(clock), SPACE)


def repeating_words(text, cribs, words, space):
    """Each word (word -> label) as a repeating key, from any starting letter of the key, in the
    ordinary, KRYPTOS and word-keyed alphabets."""
    out = []
    tried = float(sum(len(w) for w in words) * 3 * 3)
    for alpha_name in ["", "KRYPTOS", "own"]:
        best = None
        for w, label in words.items():
            st = Setup(text, cribs, w if alpha_name == "own" else alpha_name)
            kw = st.pos[L.letters(w).astype(np.int64)]
            for fam in range(3):
                need = np.array([K.need_key(st.ca[p], v, fam) for p, v in zip(st.cp, st.cv)])
                for phase in range(len(kw)):
                    h = int((kw[(st.cp + phase) % len(kw)] == need).sum())
                    shared = len(st.cp)  # the word fixes every key letter, so each crib letter must agree by luck
                    f = Finding(space, f"repeating key {label} ({w}), starting at its letter {phase + 1}, {FAMS[fam]}, "
                                       f"{st.aname}", h, len(st.cp), shared, tried,
                                params={"model": "keyword", "key": w, "phase": phase, "fam": fam, "alphabet": st.alphabet})
                    if f.full:
                        k = kw[(np.arange(st.n) + phase) % len(kw)]
                        f.text = st.letters(_plain(fam, st.ca, k))
                        out.append(f)
                    if best is None or h > best.hits:
                        best = f
        if best is not None and not best.full:
            out.append(best)
    return out


def keyed_alphabets(text, cribs, clock):
    return alphabet_words(text, cribs, keywords(clock), SPACE)


def alphabet_words(text, cribs, words, space):
    """Each word as an alphabet keyword, with any repeating key: which key lengths the cribs allow."""
    known = X.letters_at(cribs)
    blind = set(X.untestable_periods(known, LONGEST))
    c = L.letters(text)
    out, best = [], None
    tried = float(len(words) * 3)
    for w, label in words.items():
        for fam_i, fam in enumerate(X.FAMILIES):
            key = X.implied_key(c, cribs, fam, w)
            for m in range(1, LONGEST + 1):
                if m in blind:
                    continue
                shared = len(key) - len({p % m for p in key})
                hits = len(key) - X.period_conflicts(key, m)
                f = Finding(space, f"alphabet keyed by {label} ({w}), {FAMS[fam_i]} key of length {m}", hits, len(key),
                            shared, tried * (LONGEST - len(blind)),
                            params={"model": "alphabet", "alphabet": w, "fam": fam_i, "period": m})
                if f.full:
                    out.append(f)
                if best is None or (hits, shared) > (best.hits, best.shared):
                    best = f
    if best is not None and not best.full:
        out.append(best)
    return out


def face_columns(text, cribs, clock):
    """24 columns, one per face, read starting at each face in turn, then a repeating key."""
    w = len(clock.faces)
    out = []
    for st in setups(text, cribs):
        best, best_at, found = -1, None, []
        orders = []
        for r in range(w):
            for backwards in (False, True):
                order = np.array([(r - i) % w if backwards else (r + i) % w for i in range(w)], np.int64)
                for inv in (False, True):
                    orders.append((r, backwards, inv, order))
        tried = float(len(orders) * 6 * LONGEST)
        for r, backwards, inv, order in orders:
            src = columnar_src(order, st.n, inv)
            b = score_src(st, src)
            top = int(b.max())
            name = (f"{w} columns, one per face, {'written in columns' if inv else 'read off by columns'} from face "
                    f"{clock.faces[r][0]} {'against' if backwards else 'in'} offset order")
            if top > best:
                best, best_at = top, (name, src, np.unravel_index(int(b.argmax()), b.shape), r)
            for o, f, m in zip(*np.nonzero(b == len(st.cp))):
                found.append((name, src, int(o), int(f), int(m), r))
        for name, src, o, f, m, r in found:
            text_, key = complete(st, src, o, f, m)
            t = tried / w if clock.ene is not None and r == clock.ene else tried
            out.append(Finding(SPACE, f"{name}; {FAMS[f]} key of length {m} ({key}), {ORDERS[o]}, {st.aname}"
                                      + (" (the east-northeast face)" if t != tried else ""),
                               len(st.cp), len(st.cp), shared_letters(st, src, o, m), t, text_,
                               {"model": "columns", "start": r, "order": o, "fam": f, "period": m, "alphabet": st.alphabet}))
        name, src, (o, f, m), r = best_at
        out.append(Finding(SPACE, f"best: {name}; {FAMS[f]} key of length {m}, {ORDERS[o]}, {st.aname}", best, len(st.cp),
                           shared_letters(st, src, o, m), tried,
                           params={"model": "columns", "start": r, "order": int(o), "fam": int(f), "period": int(m),
                                   "alphabet": st.alphabet}))
    return out


def notes(text, cribs):
    """What is ruled out without the city list."""
    known = X.letters_at(cribs)
    c = L.letters(text)
    shared24 = len(known) - len({p % 24 for p in known})
    out = []
    fits = [f"{X.FAMILIES[fam][0]}, {a or 'ordinary'} alphabet" for a in ("", "KRYPTOS") for fam in X.FAMILIES
            if X.period_conflicts(X.implied_key(c, cribs, fam, a), 24) == 0]
    if not fits:
        out.append(f"No key with one letter per face, repeating every 24 letters, fits the clues ({shared24} of the "
                   f"{len(known)} known letters share a face with another, and they disagree). That rules out keys made "
                   "from the hours or offsets shown on the faces, read once round the drum, in every cipher family "
                   "and both alphabets.")
    else:
        out.append("A key repeating every 24 letters is still possible with: " + "; ".join(fits) + ".")
    return out


def search(text, cribs, clock):
    if not clock.cities:
        return []
    return (running_drum(text, cribs, clock) + repeating_keywords(text, cribs, clock)
            + keyed_alphabets(text, cribs, clock) + face_columns(text, cribs, clock))


def report(text, cribs, clock):
    """Plain-text results, best first."""
    lines = [f"World Clock search: {clock.describe()}.", ""]
    lines += ["• " + n for n in notes(text, cribs)]
    found = search(text, cribs, clock)
    if not clock.cities:
        lines += ["", "The file names no cities yet, so only the facts above apply. Fill in the faces from photos of "
                      "the clock and run this again."]
        return "\n".join(lines)
    strong = sorted((f for f in found if f.full and f.chance < 1), key=lambda f: f.chance)
    luck = [f for f in found if f.full and f.chance >= 1]
    lines += ["", f"Full matches unlikely to be luck: {len(strong)}"]
    for f in strong:
        lines += ["  " + f.line(), "      " + f.text]
    lines += [f"Full matches explained by luck: {len(luck)}", "", "Best of each kind:"]
    kinds = {}
    for f in found:
        k = (f.params.get("model"), f.params.get("where"))
        if k not in kinds or (f.hits, -f.chance if f.full else 0) > (kinds[k].hits, -kinds[k].chance if kinds[k].full else 0):
            kinds[k] = f
    for f in sorted(kinds.values(), key=lambda f: -f.hits):
        lines.append("  " + f.line())
    return "\n".join(lines)
