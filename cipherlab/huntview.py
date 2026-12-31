"""Reading a hunt's output folder and drawing it for the app's Hunt tab.

A hunt writes status.json (structured, with live progress of running parts). Hunts
started by older versions only wrote summary.txt, so that is read as a fallback,
with less detail: no live progress inside parts, and no way to tell if it stopped early."""
import json
import os
import re
import sys
import time
from pathlib import Path

from rich.text import Text

STALE = 60  # seconds without a status update before a run that should be going is called stopped


def find_runs(root="."):
    """Folders directly under root that hold a hunt's output, most recently updated first. A cluster
    coordinator's folder (it holds queue.json) is looked into: each of its jobs is a hunt."""
    runs = []
    folders = []
    for d in Path(root).iterdir():
        if d.is_dir():
            folders += [j for j in d.iterdir() if j.is_dir()] if (d / "queue.json").exists() else [d]
    for d in folders:
        if d.is_dir():
            files = [d / "status.json", d / "summary.txt"]
            times = [f.stat().st_mtime for f in files if f.exists()]
            if times:
                runs.append((max(times), d))
    return [d for _, d in sorted(runs, key=lambda r: r[0], reverse=True)]


def read(folder):
    """The run's state as a dict in status.json's shape, or None if the folder has neither file yet."""
    folder = Path(folder)
    try:
        st = json.loads((folder / "status.json").read_text(encoding="utf-8"))
        st["legacy"] = False
        return st
    except (OSError, ValueError):
        pass
    try:
        # Older versions wrote this in the system's encoding, so don't fail on a stray accent.
        st = parse_summary((folder / "summary.txt").read_text(encoding="utf-8", errors="replace"))
    except OSError:
        return None
    ledger = folder / "parts-done.txt"
    st["parts_done"] = sum(1 for line in ledger.read_text(encoding="utf-8").splitlines() if line) if ledger.exists() else None
    return st


HEADER = re.compile(r"Hunt against (\d+) known letters\. Started (.+?), (\d+) min so far, (\d+) min left\.")
WIDTH = re.compile(r"columnar (\d+) \((.+?)\): (\d+)/(\d+) parts, best (\d+)/\d+, last part (\d+) s")
RANDOM = re.compile(r"columnar random search: ([\d,]+) runs, each of ([\d,]+) combinations.*widths (\d+)-(\d+)")


def parse_summary(text):
    """status.json's shape, as far as summary.txt can fill it."""
    st = {"legacy": True, "known": 0, "began": None, "deadline": None, "updated": None, "workers": None, "pid": None,
          "phase": None, "finished": False, "strong": [], "luck": 0, "best": [], "widths": [], "running": [],
          "random": None, "notes": {}}
    section = None
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if m := HEADER.match(line):
            st["known"] = int(m[1])
            try:
                began = time.mktime(time.strptime(m[2], "%a %b %d %H:%M:%S %Y"))
            except ValueError:
                began = None
            if began is not None:
                st["began"], st["deadline"] = began, began + (int(m[3]) + int(m[4])) * 60
                st["updated"] = began + int(m[3]) * 60
            continue
        if line.startswith("Full matches unlikely to be luck"):
            section = "strong"
        elif line.startswith("Full matches easily explained by luck:"):
            st["luck"], section = int(line.rsplit(":", 1)[1]), None
        elif line.startswith("Best in each space:"):
            section = "best"
        elif line.startswith("Progress:"):
            section = "progress"
        elif section == "strong" and line.startswith("  [") and i + 1 < len(lines):
            st["strong"].append({"line": line.strip(), "text": lines[i + 1].strip(), "chance": None, "fit": None})
        elif section == "best" and line.startswith("  ") and ": [" in line:
            space, rest = line.strip().split(": ", 1)
            m = re.match(r"\[(\d+)/(\d+)\]", rest)
            full = rest.startswith("[FULL MATCH]")
            hits, known = (int(m[1]), int(m[2])) if m else (st["known"], st["known"])
            st["best"].append({"space": space, "line": rest, "hits": hits, "known": known, "full": full, "chance": None})
        elif section == "progress" and line.startswith("  "):
            body = line.strip()
            if m := WIDTH.match(body):
                st["widths"].append({"name": f"columnar {m[1]} ({m[2]})", "width": int(m[1]), "alphabet": m[2],
                                     "done": int(m[3]), "total": int(m[4]), "best": int(m[5]),
                                     "part_seconds": [float(m[6])]})
            elif m := RANDOM.match(body):
                st["random"] = {"runs": int(m[1].replace(",", "")), "combinations": int(m[2].replace(",", "")),
                                "narrowest": int(m[3]), "widest": int(m[4])}
            elif ": " in body:
                k, v = body.split(": ", 1)
                if not k.startswith("columnar"):
                    st["notes"][k] = v
    if st["random"]:
        st["phase"] = "random search of wider grids"
    elif st["widths"]:
        st["phase"] = "every column order"
    return st


def alive(pid):
    """Whether a process is running, without disturbing it."""
    if not pid:
        return False
    if sys.platform == "win32":  # os.kill(pid, 0) would send Ctrl+C there
        return alive_windows(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def alive_windows(pid):
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.argtypes, k32.OpenProcess.restype = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD], wintypes.HANDLE
    k32.WaitForSingleObject.argtypes, k32.WaitForSingleObject.restype = [wintypes.HANDLE, wintypes.DWORD], wintypes.DWORD
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.OpenProcess(0x00100000, False, pid)  # SYNCHRONIZE: enough to see whether it has exited
    if not handle:
        return ctypes.get_last_error() == 5  # access denied: it exists, but belongs to someone else
    try:
        return k32.WaitForSingleObject(handle, 0) == 0x102  # WAIT_TIMEOUT: still running
    finally:
        k32.CloseHandle(handle)


def state(st, now=None):
    """'running', 'finished', 'stopped', or for older runs 'probably running' and 'ended'."""
    now = now or time.time()
    if st.get("finished"):
        return "finished"
    if st.get("legacy"):
        return "probably running" if st.get("deadline") and now < st["deadline"] else "ended"
    if alive(st.get("pid")) and now - (st.get("updated") or 0) < STALE:
        return "running"
    return "stopped"


def ago(seconds):
    seconds = max(0, int(seconds))
    if seconds < 90:
        return f"{seconds} s"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} min"
    h, m = divmod(round(seconds / 60), 60)
    return f"{h} h {m} min" if h < 24 else f"{h // 24} d {h % 24} h"


def short(alphabet):
    return alphabet.replace(" alphabet", "")


def bar(fraction, width=20):
    fraction = min(1.0, max(0.0, fraction))
    full = fraction * width
    whole = int(full)
    eighth = int((full - whole) * 8)
    part = "▏▎▍▌▋▊▉"[eighth - 1] if whole < width and eighth else ""
    return ("█" * whole + part).ljust(width, "·")


def part_seconds(width, widths, running, now=None):
    """Best guess at how long one part of this width takes, in either alphabet (they cost the same):
    finished parts, else running ones extrapolated from how far they've got."""
    now = now or time.time()
    xs = [x for wd in widths if wd["width"] == width for x in wd.get("part_seconds") or []]
    if xs:
        return sum(xs) / len(xs)
    guesses = sorted((now - r["began"]) / r["fraction"] for r in running if r["width"] == width and r["fraction"] > 0.01)
    return guesses[len(guesses) // 2] if guesses else None


def eta(st, now=None):
    """Seconds until the every-order search ends, roughly, or None when there is nothing to go on."""
    now = now or time.time()
    left, threads = 0.0, st.get("workers") or 1
    widths, running = st.get("widths", []), st.get("running", [])
    for wd in widths:
        remaining = wd["total"] - wd["done"] - sum(r["fraction"] for r in running if r["name"] == wd["name"])
        if remaining <= 0:
            continue
        secs = part_seconds(wd["width"], widths, running, now)
        if secs is None:
            return None
        left += remaining * secs
    return left / threads


def render(st, folder, now=None, ink=None):
    """The Hunt tab's text."""
    now = now or time.time()
    ink = ink or {}
    good, warn, muted, accent = (ink.get(k, d) for k, d in
                                 (("success", "green"), ("warning", "yellow"), ("muted", "dim"), ("primary", "cyan")))
    t = Text()
    if st is None:
        t.append(f"{folder}\n", "bold")
        t.append("This folder has no hunt output yet.\n", muted)
        return t
    known = st.get("known") or 24
    s = state(st, now)
    colour = {"running": good, "probably running": good, "finished": accent}.get(s, warn)
    t.append("● ", colour)
    t.append(s.capitalize(), f"bold {colour}")
    bits = []
    if st.get("phase") and s in ("running", "probably running"):
        bits.append(st["phase"])
    if st.get("began"):
        bits.append(f"started {time.strftime('%a %H:%M', time.localtime(st['began']))} ({ago(now - st['began'])} ago)")
    if st.get("deadline") and s in ("running", "probably running"):
        bits.append(f"starts no new work after {time.strftime('%a %H:%M', time.localtime(st['deadline']))}")
    if st.get("workers"):
        bits.append(f"{st['workers']} threads")
    t.append("  " + " · ".join(bits) + "\n", muted)
    cluster = st.get("machines") is not None
    if s == "stopped":
        again = ("Start the coordinator again with the same --out to carry on" if cluster else
                 "Run the same command again to resume the every-order search")
        t.append(f"No update for {ago(now - (st.get('updated') or now))} and the process has gone. {again} "
                 "where it left off.\n", warn)
    unfinished = sum(wd["total"] - wd["done"] for wd in st.get("widths", []))
    if cluster and st.get("phase") == "cancelled":
        t.append("Cancelled on the coordinator.\n", warn)
    elif cluster and s in ("finished", "ended") and unfinished:
        t.append(f"{unfinished} parts were not searched because they kept crashing. The errors are in summary.txt.\n", warn)
    elif s in ("finished", "ended") and unfinished:
        t.append(f"Hit its time limit with {unfinished} every-order parts not done. Run the same command again "
                 "(with more --hours) to do just those.\n", warn)
    if st.get("legacy"):
        t.append("Started by an older version, which only writes summary.txt: progress shows when whole parts finish, "
                 "and an early stop can't be detected.\n", muted)
    t.append(f"{folder}\n\n", muted)

    strong = st.get("strong", [])
    t.append("Full matches unlikely to be luck  ", "bold")
    t.append(f"{len(strong)}\n", f"bold {good}" if strong else "bold")
    for f in strong:
        t.append("  " + f["line"] + "\n", good)
        t.append("    " + f["text"] + "\n")
    t.append("Full matches explained by luck    ", "bold")
    t.append(f"{st.get('luck', 0):,}\n", muted)
    t.append("A full match means some key fits every known letter. It only counts if luck would rarely produce it.\n",
             muted)

    widths, running = sorted(st.get("widths", []), key=lambda w: (w["width"], w["alphabet"])), st.get("running", [])
    if st.get("legacy") and not widths and not st.get("random") and s == "probably running":
        t.append("\nEvery column order\n", "bold")
        t.append(f"  {st.get('parts_done') or 0} parts finished so far. Each part shows here when it finishes.\n", muted)
    columnar = [r for r in running if r.get("width")]
    if widths or columnar:
        t.append("\nEvery column order\n", "bold")
        for wd in widths:
            live = [r for r in running if r["name"] == wd["name"]]
            done = wd["done"] + sum(r["fraction"] for r in live)
            t.append(f"  {wd['width']:>2} columns, {short(wd['alphabet']):<8} ")
            t.append(bar(done / wd["total"], 16), accent if done < wd["total"] else good)
            t.append(f" {done:.1f}/{wd['total']} parts" if live else f" {wd['done']}/{wd['total']} parts")
            best = max([wd["best"] or 0] + [r["best"] for r in live])
            if best:
                t.append(f"  best {best}/{known}", muted)
            t.append("\n")
        left = eta(st, now)
        if left is not None and left > 0 and s in ("running", "probably running"):
            t.append(f"  About {ago(left)} to go, finishing around "
                     f"{time.strftime('%a %H:%M', time.localtime(now + left))}.\n", muted)
        elif left is None and s in ("running", "probably running"):
            t.append("  No estimate of time left until a part has made some progress.\n", muted)
    if running:
        t.append(f"\n  Running now ({len(running)} part{'s' if len(running) != 1 else ''})\n", "bold")
        for r in running:
            if r.get("width"):
                t.append(f"  {r['width']:>2} columns, {short(r['name'].split('(')[-1].rstrip(')')):<8} ")
                t.append(bar(r["fraction"], 16), accent)
                t.append(f" {r['fraction']:>4.0%}  {ago(now - r['began']):>10}", "")
            else:
                t.append(f"  {r['name']:<40} {ago(now - r['began']):>10}")
            if r["best"]:
                t.append(f"  best {r['best']}/{known}", muted)
            if r.get("machine"):
                t.append(f"  on {r['machine']}", muted)
            t.append("\n")

    if st.get("machines") is not None and s in ("running", "probably running"):
        ms = st["machines"]
        t.append(f"\nComputers working ({len(ms)})\n", "bold")
        if not ms:
            t.append("  None yet. Start `python -m cipherlab --worker` on a computer with the cluster token.\n", muted)
        for m in sorted(ms, key=lambda m: m["host"]):
            t.append(f"  {m['host']:<28} {m['os']:<22} {m['threads']:>3} threads  {m['parts_done']:>4} parts done"
                     f"  seen {ago(now - m['last_seen'])} ago\n")

    if st.get("random"):
        r = st["random"]
        t.append("\nRandom search of wider grids\n", "bold")
        t.append(f"  {r['runs']:,} runs over {r['narrowest']}-{r['widest']} columns, each of "
                 f"{r['combinations']:,} combinations tried {r['runs'] // max(1, r['combinations'])} times\n")

    best = st.get("best", [])
    if best:
        t.append("\nBest in each space\n", "bold")
        for b in best:
            hits, k = b["hits"], b["known"] or known
            score = "FULL" if b["full"] else f"{hits}/{k}"
            t.append(f"  {score:>5} ", good if b["full"] and b.get("chance") is not None and b["chance"] < 1 else "")
            t.append(bar(hits / k, 12), accent)
            t.append(f"  {b['space']}\n")
    notes = st.get("notes", {})
    if notes:
        t.append("\nSearches\n", "bold")
        for k, v in notes.items():
            if k != "columnar random search":
                t.append(f"  {k}: {v}\n", muted)
    return t


def none_found(root):
    t = Text()
    t.append("No hunt output found\n", "bold")
    t.append(f"Looked for folders under {Path(root).resolve()} holding status.json or summary.txt.\n\n", "dim")
    t.append("Start one in a terminal, for example:\n")
    t.append("  .venv/bin/python -m cipherlab --hunt --hours 6\n", "bold")
    t.append("It writes to hunt-results/ and this tab follows it.\n", "dim")
    return t
