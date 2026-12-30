"""Keywords from K4's stated theme: the fall of the Berlin Wall in 1989, and Moscow.

Sanborn has said K4's message relates to the Berlin Wall's fall, and the World Clock
(BERLINCLOCK) shows Moscow on its east-northeast side. The dictionary keyword attack
already tries single English words as repeating keys; this adds what it can't:
phrases run together (CHECKPOINTCHARLIE), German and Russian names, and each word

  * as a repeating key, from any starting letter, in the ordinary, KRYPTOS and
    word-keyed alphabets;
  * as the keyword of a mixed alphabet, with any repeating key;
  * as the keyword of a columnar transposition (columns read in the alphabetical order
    of its letters), then a repeating key. Long keywords matter here: a random search
    over 13 or more columns can't tell a real answer from luck, but one named keyword
    is a single guess, so a match would stand out.

Each is judged exactly against the cribs, with what luck alone would match.
"""
import numpy as np

from . import lang as L
from .hunt import FAMS, LONGEST, ORDERS, Finding, columnar_src, complete, score_src, setups, shared_letters
from .worldclock import alphabet_words, repeating_words

SPACE = "Berlin Wall and Moscow keywords"

THEMES = {
    "Berlin Wall": """
        BERLINWALL BERLINERMAUER MAUER DIEMAUER MAUERFALL FALLOFTHEWALL THEWALL TEARDOWNTHISWALL
        CHECKPOINTCHARLIE CHECKPOINT CHARLIE BRANDENBURGGATE BRANDENBURGERTOR BORNHOLMERSTRASSE
        ALEXANDERPLATZ WELTZEITUHR WORLDCLOCK URANIA ERICHJOHN UNTERDENLINDEN
        EASTBERLIN WESTBERLIN OSTBERLIN EASTGERMANY WESTGERMANY GDR DDR FRG BRD
        IRONCURTAIN EISERNERVORHANG COLDWAR KALTERKRIEG STASI VOPO TRABANT
        HONECKER KRENZ SCHABOWSKI KOHL GENSCHER BRANDT REAGAN KENNEDY ICHBINEINBERLINER
        WENDE DIEWENDE WIRSINDDASVOLK WIRSINDEINVOLK REUNIFICATION WIEDERVEREINIGUNG
        FREIHEIT FREEDOM NOVEMBERNINTH NEUNTERNOVEMBER
    """,
    "Moscow": """
        MOSCOW MOSKAU MOSKVA KREMLIN KREML REDSQUARE MOSCOWTIME MOSCOWRULES
        GLASNOST PERESTROIKA GORBACHEV GORBATSCHOW GORBY YELTSIN SHEVARDNADZE ANDROPOV BREZHNEV
        LENIN STALIN SOVIET SOVIETUNION SOWJETUNION USSR UDSSR CCCP KGB LUBYANKA POLITBURO
        WARSAWPACT WARSCHAUERPAKT COMRADE TOVARISCH
    """,
}


def words():
    """Theme word -> label, letters only."""
    out = {}
    for group, text in THEMES.items():
        for w in text.split():
            out.setdefault(L.to_text(L.letters(w)), f"a {group} keyword")
    return out


def keyword_order(word):
    """Columns read in the alphabetical order of the keyword's letters, ties left to right."""
    return np.argsort(L.letters(word), kind="stable").astype(np.int64)


def keyword_columns(text, cribs, ws):
    """Each word of four or more letters as a columnar key, both ways, then a repeating key."""
    long_enough = [w for w in ws if 4 <= len(w) < len(L.letters(text))]
    tried = float(len(long_enough) * 2 * 6 * LONGEST)
    out = []
    for st in setups(text, cribs):
        best, best_at = -1, None
        for w in long_enough:
            for inv in (False, True):
                src = columnar_src(keyword_order(w), st.n, inv)
                b = score_src(st, src)
                name = (f"columnar keyed by {ws[w]} ({w}), {len(w)} columns, "
                        f"{'written in columns' if inv else 'read off by columns'}")
                if b.max() > best:
                    best, best_at = int(b.max()), (name, src, np.unravel_index(int(b.argmax()), b.shape), w)
                for o, f, m in zip(*np.nonzero(b == len(st.cp))):
                    text_, key = complete(st, src, int(o), int(f), int(m))
                    out.append(Finding(SPACE, f"{name}; {FAMS[f]} key of length {m} ({key}), {ORDERS[o]}, {st.aname}",
                                       len(st.cp), len(st.cp), shared_letters(st, src, int(o), int(m)), tried, text_,
                                       {"model": "columns", "key": w, "inv": inv, "order": int(o), "fam": int(f),
                                        "period": int(m), "alphabet": st.alphabet}))
        if best_at:
            name, src, (o, f, m), w = best_at
            out.append(Finding(SPACE, f"best: {name}; {FAMS[f]} key of length {m}, {ORDERS[o]}, {st.aname}", best,
                               len(st.cp), shared_letters(st, src, int(o), int(m)), tried,
                               params={"model": "columns", "key": w, "order": int(o), "fam": int(f), "period": int(m),
                                       "alphabet": st.alphabet}))
    return out


def search(text, cribs, ws=None):
    ws = ws or words()
    return (repeating_words(text, cribs, ws, SPACE) + alphabet_words(text, cribs, ws, SPACE)
            + keyword_columns(text, cribs, ws))


def report(text, cribs):
    ws = words()
    found = search(text, cribs, ws)
    strong = sorted((f for f in found if f.full and f.chance < 1), key=lambda f: f.chance)
    luck = [f for f in found if f.full and f.chance >= 1]
    lines = [f"{SPACE}: {len(ws)} words and phrases.", "", f"Full matches unlikely to be luck: {len(strong)}"]
    for f in strong:
        lines += ["  " + f.line(), "      " + f.text]
    lines += [f"Full matches explained by luck: {len(luck)}", "", "Best of each kind:"]
    kinds = {}
    for f in found:
        k = f.params.get("model")
        if k not in kinds or f.hits > kinds[k].hits:
            kinds[k] = f
    lines += ["  " + f.line() for f in sorted(kinds.values(), key=lambda f: -f.hits)]
    return "\n".join(lines)
