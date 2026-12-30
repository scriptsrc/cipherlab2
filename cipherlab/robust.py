"""Crib checks: rerun the fast exact searches with the cribs changed, in case one is wrong.

Sanborn made mistakes in K1-K3, and K2's ciphertext had a letter missing. If a crib is a
place off, or one of its letters was enciphered wrongly, every search here would call
the true method a miss. So the fast searches are run again with:

  * each crib alone, so one bad crib can't hide the answer;
  * each crib shifted one or two places either way, as a letter added or dropped
    between the cribs would do;
  * each one of the known letters left out in turn. A full match with one letter left out
    is a near miss with that letter wrong; this is how near misses are counted.

A search with more crib sets has more chances to match by luck, so each finding's
'expected by luck' is multiplied by the number of crib sets in its group. Leaving letters
out makes small searches (fixed keys: dictionary words, running keys, theme words, the
World Clock) only a little weaker; for searches with many free key letters, one wrong
letter is often enough to make a match luck.
"""
import dataclasses
import time
from pathlib import Path

from . import cribs as X, hunt as H, themes as T

SHIFTS = (-2, -1, 1, 2)


def from_letters(known):
    """Position (from 0) -> letter, as cribs with each unbroken run as one crib."""
    parts, run = [], []
    for p in sorted(known):
        if run and p != run[-1][0] + 1:
            parts.append(run)
            run = []
        run.append((p, known[p]))
    if run:
        parts.append(run)
    return tuple(X.Crib(r[0][0] + 1, "".join(chr(65 + v) for _, v in r)) for r in parts)


def variants(cribs, n):
    """(group, label, cribs) for every crib set to try."""
    cribs = tuple(X.parse(cribs) if isinstance(cribs, str) else cribs)
    out = [("as published", "as published", cribs)]
    if len(cribs) > 1:
        out += [("each crib alone", f"{c.word} alone", (c,)) for c in cribs]
    for i, c in enumerate(cribs):
        for d in SHIFTS:
            moved = tuple(dataclasses.replace(x, start=x.start + d) if j == i else x for j, x in enumerate(cribs))
            if moved[i].start < 1 or moved[i].end > n:
                continue
            try:
                X.letters_at(moved)
            except ValueError:  # it now overlaps another crib and disagrees with it
                continue
            out.append(("shifted", f"{c.word} at {c.start + d} instead of {c.start}", moved))
    known = X.letters_at(cribs)
    for p in sorted(known):
        rest = {q: v for q, v in known.items() if q != p}
        out.append(("one letter wrong", f"letter {p + 1} ({chr(65 + known[p])}) left out", from_letters(rest)))
    return out


def searches(clocks=()):
    from . import hill, keystreams, kryptos, quagmire, worldclock

    texts = kryptos.running_key_texts()
    out = [("dictionary words as repeating keys", lambda t, c: H.dictionary_keys(t, c)),
           ("autokey", lambda t, c: H.autokey(t, c)),
           ("running keys from the Kryptos texts", lambda t, c: H.running_key(t, c, texts)),
           ("Berlin clock lamps", lambda t, c: H.berlin(t, c)),
           ("turned grids and rail fences", lambda t, c: H.named_transpositions(t, c)),
           ("Berlin Wall and Moscow keywords", lambda t, c: T.search(t, c)),
           ("Quagmire alphabets", lambda t, c: quagmire.search(t, c)),
           ("Hill matrices", lambda t, c: hill.search(t, c)),
           ("progressive keys", lambda t, c: keystreams.progressive(t, c))]
    for path in clocks:
        clock = worldclock.load(path)
        out.append((f"World Clock ({Path(path).name})", lambda t, c, clock=clock: worldclock.search(t, c, clock)))
    return out


def run(text, cribs, clocks=(), log=print, only=None):
    """Every search on every crib set. Returns (group, label, search, findings) with luck already scaled."""
    sets = variants(cribs, len(text))
    per_group = {g: sum(1 for s in sets if s[0] == g) for g, _, _ in sets}
    out = []
    for name, fn in searches(clocks):
        if only and name not in only:
            continue
        t = time.time()
        for group, label, ct in sets:
            res = [dataclasses.replace(f, tried=f.tried * per_group[group], model=f"{f.model} [cribs: {label}]")
                   for f in fn(text, ct)]
            out.append((group, label, name, res))
        log(f"{name}: {len(sets)} crib sets in {time.time() - t:.0f} s")
    return out


def report(text, cribs, clocks=(), log=print):
    results = run(text, cribs, clocks, log)
    groups = list(dict.fromkeys(g for g, *_ in results))
    lines = [f"Crib checks: the fast exact searches, rerun with the cribs changed ({len(variants(cribs, len(text)))} "
             "crib sets). 'Expected by luck' counts every crib set in the group.", ""]
    for g in groups:
        rows = [(label, name, f) for gg, label, name, res in results if gg == g for f in res]
        strong = sorted((r for r in rows if r[2].full and r[2].chance < 1), key=lambda r: r[2].chance)
        luck = sum(r[2].full and r[2].chance >= 1 for r in rows)
        sets = len({label for label, _, _ in rows})
        lines += [f"{g.capitalize()} ({sets} crib set{'s' if sets != 1 else ''}): {len(strong)} full matches unlikely "
                  f"to be luck, {luck} explained by luck."]
        for _, _, f in strong[:10]:
            lines += ["  " + f.line(), "      " + f.text]
        best = {}
        for label, name, f in rows:
            score = f.hits / f.known
            if name not in best or score > best[name][0]:
                best[name] = (score, f)
        for name, (_, f) in best.items():
            lines.append(f"  best, {name}: {f.hits}/{f.known} {f.model}")
        lines.append("")
    return "\n".join(lines)
