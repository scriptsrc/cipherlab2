import argparse
import shlex
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser(prog="cipherlab", description="Analyse and crack classical ciphers.")
    p.add_argument("--web", action="store_true", help="serve the app to a browser instead of this terminal")
    p.add_argument("--port", type=int, help="port for --web (default 8017) or --coordinate (default 8019)")
    p.add_argument("--sample", default="caesar", help="sample to open first")
    p.add_argument("--k4", action="store_true", help="print the Kryptos K4 clues and what they prove, then exit")
    p.add_argument("--tracker", nargs="?", const="", metavar="WORD",
                   help="print what has been tried on K4 and what to try next, then exit. WORD shows only entries that mention it. "
                        "Also lists cluster runs awaiting review (see --runs)")
    p.add_argument("--runs", default="cluster/runs.jsonl", metavar="FILE",
                   help="with --tracker, the cluster's finished runs (default cluster/runs.jsonl)")
    p.add_argument("--draft", metavar="RUN", help="print a [[tried]] entry for the tracker from a finished cluster run, then exit")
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
    p.add_argument("--update", nargs="?", const="now", choices=("now", "check"),
                   help="update this copy to the latest commit on GitHub's main branch, then exit. "
                        "`--update check` only says what is new")
    h = p.add_argument_group("long search against K4's clues")
    h.add_argument("--hunt", action="store_true", help="search for K4's cipher for hours, using every core")
    h.add_argument("--hours", type=float, default=1.0, help="how long to search (default 1). Parts already started finish first")
    h.add_argument("--widest", type=int, help="try every column order up to this many columns (default 12; 13 takes all night)")
    h.add_argument("--narrowest", type=int, help="skip column counts below this in the every-order search (default 2)")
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
    h.add_argument("--workers", type=int, help="threads to use (default: all cores but one; with --coordinate, 0 runs no parts here)")
    c = p.add_argument_group("sharing searches among computers on the local network (see the README)")
    c.add_argument("--coordinate", action="store_true",
                   help="keep the job queue, hand parts to workers and write each job's output under --out (default cluster). "
                        "Runs parts here too unless --workers 0")
    c.add_argument("--worker", nargs="?", const="", metavar="HOST:PORT",
                   help="work for a coordinator until stopped: the one at HOST:PORT, or one found on the network")
    c.add_argument("--submit", metavar="SEARCH",
                   help="queue a search on the coordinator: columnar-every-order (with --narrowest and --widest), "
                        "turning-grille or same-alphabet-columns (with --shortest and --longest), or quick")
    c.add_argument("--shortest", type=int, help="with --submit, the shortest key to try (default 1)")
    c.add_argument("--longest", type=int, 
                   help="with --submit, the longest key to try (default 10; at most 16 for turning-grille, 12 for same-alphabet-columns)")
    c.add_argument("--text", help="with --submit, a ciphertext with a planted answer to search instead of K4 (needs --cribs)")
    c.add_argument("--cribs", help="with --text, its known plaintext, like \"22:EASTNORTHEAST 64:BERLINCLOCK\"")
    c.add_argument("--jobs", action="store_true", help="list the coordinator's jobs, then exit")
    c.add_argument("--cancel", type=int, metavar="JOB", help="cancel a job on the coordinator, then exit")
    c.add_argument("--coordinator", metavar="HOST:PORT",
                   help="with --submit, --jobs or --cancel: the coordinator to use (default: this computer's, or one found on the network)")
    c.add_argument("--auto-update", action="store_true",
                   help="with --worker, update to the coordinator's commit when it changes and start again; "
                        "with --coordinate, start again when this copy has been updated. Only commits on GitHub's main are used")
    c.add_argument("--token", metavar="FILE", help="the cluster's shared token (default ~/.cipherlab/cluster-token)")
    a = p.parse_args()
    if a.auto_update or a.update:
        from . import update

        if a.update:
            try:
                status = update.check()
                print(update.describe(status))
                if status.available and a.update == "now":
                    update.apply(status)
                    print("Updated. Start cipherlab again to use it. A coordinator running with --auto-update restarts by itself.")
            except update.UpdateError as e:
                sys.exit(str(e))
            return
        if not a.coordinate and a.worker is None:
            p.error("--auto-update goes with --worker or --coordinate")
        if not update.supervised():
            sys.exit(update.supervise(sys.argv[1:], log=lambda m: print(time.strftime("%H:%M:%S ") + m, flush=True)))
    if a.coordinate or a.worker is not None or a.submit or a.jobs or a.cancel is not None:
        from . import cluster

        try:
            return run_cluster(a, cluster)
        except cluster.ClusterError as e:
            sys.exit(str(e))
    if a.draft:
        from . import tracker

        try:
            print(tracker.draft(a.draft, a.runs))
        except (KeyError, OSError) as e:
            sys.exit(f"No run {a.draft} in {a.runs}" if isinstance(e, KeyError) else str(e))
        return
    widest = 12 if a.widest is None else a.widest
    narrowest = 2 if a.narrowest is None else a.narrowest
    if a.every_word and (a.hunt or a.mixed == a.grid_mixed):
        p.error("--every-word goes with either --mixed or --grid-mixed, and not with --hunt")
    if a.tracker is not None:
        from . import tracker

        print(tracker.report(word=a.tracker, runs=tracker.load_runs(a.runs)))
    elif a.hunt:
        from . import hunt, kryptos

        texts = {**kryptos.running_key_texts(), **hunt.load_texts(a.texts)}
        hunt.Hunt(kryptos.K4, kryptos.CRIBS, a.out, a.hours, a.workers, widest, texts,
                  narrowest_exhaustive=narrowest, clock=a.world_clock, double=a.double,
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
        Server(shlex.join(cmd), host="localhost", port=a.port or 8017, title="Cipherlab").serve()
    else:
        from .app import CipherLab

        CipherLab(a.sample).run()


def run_cluster(a, cluster):
    from . import update

    def log(message):
        print(time.strftime("%H:%M:%S ") + message, flush=True)  # flushed, so a log file shows it at once

    def params():
        return {k: v for k, v in (("narrowest", a.narrowest), ("widest", a.widest), ("shortest", a.shortest),
                                  ("longest", a.longest), ("text", a.text), ("cribs", a.cribs))
                if v is not None}

    if a.coordinate:
        token, began = cluster.load_token(a.token, create=True), update.head()
        out = a.out if a.out != "hunt-results" else "cluster"
        co = cluster.Coordinator(out, token, port=a.port or cluster.PORT, log=log).start()
        print(f"Workers need a copy of {cluster.token_path(a.token)}, and the same cipherlab commit.")
        if a.submit:
            co.submit(a.submit, params(), by="--coordinate --submit")
        own = cluster.Worker(token, f"127.0.0.1:{co.port}", a.workers, log=log).start() if a.workers != 0 else None
        print(cluster.describe_jobs(co.jobs_list()))
        print("Coordinating until stopped (Ctrl-C). Submit more with --submit; follow jobs in the app's Hunt tab or with --jobs.")
        try:
            while True:
                time.sleep(5)
                if a.auto_update and update.head() not in ("", began):
                    log("This copy has been updated. Restarting the coordinator; finished parts are kept.")
                    if own:
                        own.finish()
                    co.close()
                    update.ask_restart()
        except KeyboardInterrupt:
            co.close()
            print("Stopped. Start it again with the same --out to carry on: finished parts are kept.")
        return
    token = cluster.load_token(a.token)
    if a.worker is not None:
        w = cluster.Worker(token, a.worker or None, a.workers, log=log, updates=a.auto_update).run()
        if w.outdated.is_set() and not w.stop.is_set():
            log("The coordinator runs other code.")
            update.ask_restart(w.needs)
        return
    address = cluster.find(token, a.coordinator)
    if a.submit:
        got = cluster.request(address, token, "POST", "/jobs", {"search": a.submit, "params": params(), "by": "--submit"})
        shown = " ".join(f"{k}={v}" for k, v in got["params"].items() if k not in ("text", "cribs"))
        shown += " (planted test)" if "text" in got["params"] else ""
        print(f"Queued job {got['job']} on {address}: {' '.join([a.submit, shown]).strip()}. "
              f"Its output goes in {got['folder']} in the coordinator's folder.")
    elif a.cancel is not None:
        got = cluster.request(address, token, "POST", f"/jobs/{a.cancel}/cancel", {})
        print(f"Job {got['job']}: {got['status']}.")
    else:
        print(cluster.describe_jobs(cluster.request(address, token, "GET", "/jobs")["jobs"]))


if __name__ == "__main__":
    main()
