import argparse
import shlex
import sys
from pathlib import Path


def main():
    p = argparse.ArgumentParser(prog="cipherlab", description="Analyse and crack classical ciphers.")
    p.add_argument("--web", action="store_true", help="serve the app to a browser instead of this terminal")
    p.add_argument("--port", type=int, default=8017, help="port for --web (default 8017)")
    p.add_argument("--sample", default="caesar", help="sample to open first")
    p.add_argument("--k4", action="store_true", help="print the Kryptos K4 clues and what they prove, then exit")
    p.add_argument("--tracker", nargs="?", const="", metavar="WORD",
                   help="print what has been tried on K4 and what to try next, then exit. WORD shows only entries that mention it")
    p.add_argument("--world-clock", metavar="FILE",
                   help="test K4 against keys from the World Clock's cities, listed in FILE (see world-clock-cities.txt); "
                        "with --hunt, include them in the hunt")
    p.add_argument("--themes", action="store_true",
                   help="test K4 against Berlin Wall and Moscow keywords (repeating, alphabet and column keys), then exit")
    p.add_argument("--crib-checks", action="store_true",
                   help="rerun K4's fast exact searches with each crib alone, shifted, and with one letter left out, then exit")
    p.add_argument("--quagmire", action="store_true",
                   help="test K4 as a Quagmire I-IV, with every keyword as a mixed alphabet, then exit")
    p.add_argument("--keyword-columns", action="store_true",
                   help="test K4 as columnar (standard and Myszkowski) keyed by every word, then a repeating key, then exit")
    p.add_argument("--keystreams", action="store_true",
                   help="test K4 with progressive keys, number keys (Gronsfeld, Gromark) and seed-grown keys, then exit")
    p.add_argument("--poem-code", nargs="?", const="5", metavar="WORDS",
                   help="test K4 as an SOE poem code keyed by words from K1-K3 and the Morse text, "
                        "then exit. WORDS is how many words make the key, e.g. 5 or 4,6 (default 5). "
                        "With --out, keeps summary.txt there and resumes from poem-done.txt")
    p.add_argument("--any-order", action="store_true", help="with --poem-code, take the words in any order, not just poem order")
    p.add_argument("--screen", action="store_true",
                   help="undo every keyword transposition of K4 and measure the text in between for signs of a "
                        "repeating key or a simple substitution, against random reorderings; then exit")
    p.add_argument("--grid-mixed", action="store_true",
                   help="test K4 as K3's turned grids or rail fences combined with an autokey or a Quagmire "
                        "(Kryptos and theme words as alphabets), then exit")
    p.add_argument("--every-word", action="store_true",
                   help="with --mixed or --grid-mixed, use every keyword as the Quagmire alphabet, looking only for full matches. "
                        "With --out, keeps summary.txt there and resumes from sweep.jsonl")
    p.add_argument("--phrase-keys", action="store_true",
                   help="test K4 with 27-29 letter phrases as the key, and whether any text could be its key, then exit. "
                        "--texts adds a folder of .txt files")
    p.add_argument("--moved-key", nargs="?", const="grids", choices=("grids", "columns"),
                   help="test K4 with a running key from the Kryptos texts (and --texts), combined with K3's turned grids "
                        "and rail fences (grids, the default) or every keyword columnar arrangement (columns), then exit. "
                        "With --out, also writes summary.txt there")
    p.add_argument("--hill", action="store_true", help="test K4 as a Hill cipher with every 2x2, 3x3 and 4x4 matrix, then exit")
    h = p.add_argument_group("long search against K4's clues")
    h.add_argument("--hunt", action="store_true", help="search for K4's cipher for hours, using every core")
    h.add_argument("--hours", type=float, default=1.0, help="how long to search (default 1). Parts already started finish first")
    h.add_argument("--widest", type=int, default=12, help="try every column order up to this many columns (default 12; 13 takes all night)")
    h.add_argument("--narrowest", type=int, default=2, help="skip column counts below this in the every-order search (default 2)")
    h.add_argument("--double", action="store_true",
                   help="after the quick searches, try pairs of keyword column orders (double columnar) "
                        "instead of every column order; resumes from double-done.txt")
    h.add_argument("--chaocipher", action="store_true",
                   help="after the quick searches, test Chaocipher: every keyword alphabet pair, then a guided "
                        "search over any alphabets until time is up; resumes from chaocipher-done.txt")
    h.add_argument("--mixed", action="store_true",
                   help="after the quick searches, every keyword transposition with autokey, then with Quagmire "
                        "alphabets keyword by keyword until time is up; resumes from mixed-done.txt. "
                        "Without --hunt: autokey, and Quagmire with the Kryptos and theme words, then exit")
    h.add_argument("--texts", help="folder of .txt files to try as running keys, as well as the Kryptos texts")
    h.add_argument("--out", default="hunt-results", help="folder for summary.txt and findings.jsonl (default hunt-results)")
    h.add_argument("--workers", type=int, help="threads to use (default: all cores but one)")
    a = p.parse_args()
    if a.every_word and (a.hunt or a.mixed == a.grid_mixed):
        p.error("--every-word goes with either --mixed or --grid-mixed, and not with --hunt")
    if a.tracker is not None:
        from . import tracker

        print(tracker.report(word=a.tracker))
    elif a.hunt:
        from . import hunt, kryptos

        texts = {**kryptos.running_key_texts(), **hunt.load_texts(a.texts)}
        hunt.Hunt(kryptos.K4, kryptos.CRIBS, a.out, a.hours, a.workers, a.widest, texts,
                  narrowest_exhaustive=a.narrowest, clock=a.world_clock, double=a.double,
                  chaocipher=a.chaocipher, mixed=a.mixed).run()
    elif a.world_clock:
        from . import kryptos, worldclock

        print(worldclock.report(kryptos.K4, kryptos.CRIBS, worldclock.load(a.world_clock)))
    elif a.crib_checks:
        from . import kryptos, robust

        clocks = [f for f in ("world-clock-cities.txt", "world-clock-cities-1990.txt") if Path(f).exists()]
        print(robust.report(kryptos.K4, kryptos.CRIBS, clocks, log=lambda m: print(m, file=sys.stderr)))
    elif a.keyword_columns:
        from . import kryptos, kwcolumnar

        print(kwcolumnar.report(kryptos.K4, kryptos.CRIBS, log=lambda m: print(m, file=sys.stderr)))
    elif a.quagmire or a.hill:
        from . import hill, kryptos, quagmire

        for mod, on in ((quagmire, a.quagmire), (hill, a.hill)):
            if on:
                print(mod.report(kryptos.K4, kryptos.CRIBS) + "\n")
    elif a.poem_code:
        from . import kryptos, poemcode

        choose = tuple(int(w) for w in a.poem_code.split(","))
        out = a.out if a.out != "hunt-results" else None
        print(poemcode.report(kryptos.K4, kryptos.CRIBS, log=lambda m: print(m, file=sys.stderr),
                              choose=choose, any_order=a.any_order, out=out))
    elif a.screen:
        from . import kryptos, screen

        print(screen.screen(kryptos.K4, kryptos.CRIBS).report())
    elif a.phrase_keys:
        from . import hunt, kryptos, textkey

        print(textkey.report(kryptos.K4, kryptos.CRIBS, {**textkey.default_texts(), **hunt.load_texts(a.texts)}))
    elif a.moved_key:
        from . import hunt, kryptos, movedkey, textkey

        out = a.out if a.out != "hunt-results" else None
        print(movedkey.report(kryptos.K4, kryptos.CRIBS, {**textkey.default_texts(), **hunt.load_texts(a.texts)},
                              columns=a.moved_key == "columns", workers=a.workers,
                              log=lambda m: print(m, file=sys.stderr, flush=True), out=out))
    elif a.every_word:
        from . import kryptos, sweep

        out = a.out if a.out != "hunt-results" else None
        print(sweep.report(kryptos.K4, kryptos.CRIBS, workers=a.workers, log=lambda m: print(m, file=sys.stderr, flush=True), out=out,
                           columns=a.mixed))
    elif a.mixed or a.grid_mixed:
        from . import kryptos, mixed

        print(mixed.report(kryptos.K4, kryptos.CRIBS, log=lambda m: print(m, file=sys.stderr), grids=a.grid_mixed))
    elif a.chaocipher:
        from . import chaocipher, kryptos

        print(chaocipher.report(kryptos.K4, kryptos.CRIBS, log=lambda m: print(m, file=sys.stderr)))
    elif a.keystreams:
        from . import keystreams, kryptos

        print(keystreams.report(kryptos.K4, kryptos.CRIBS))
    elif a.themes:
        from . import kryptos, themes

        print(themes.report(kryptos.K4, kryptos.CRIBS))
    elif a.k4:
        from .kryptos import sheet

        print(sheet())
    elif a.web:
        from textual_serve.server import Server

        root = str(Path(__file__).parent.parent)
        cmd = ["env", f"PYTHONPATH={root}", sys.executable, "-m", "cipherlab", "--sample", a.sample]
        Server(shlex.join(cmd), host="localhost", port=a.port, title="Cipherlab").serve()
    else:
        from .app import CipherLab

        CipherLab(a.sample).run()


if __name__ == "__main__":
    main()
