"""The K4 tracker: what has been tried, how far each result goes, and what to try next.

The record is data/k4-tracker.toml, written by hand (or by whoever ran the search).
This reads it, checks it for mistakes, and prints it with the ideas in order.

Cluster runs (see cluster.py) are logged in runs.jsonl on the coordinator, outside git. A run
counts as reviewed once a [[tried]] entry names it in `runs`; until then the report lists it
as awaiting review, and draft() writes an entry to start from."""
import datetime
import json
import textwrap
import tomllib
from pathlib import Path

from .lang import DATA

FILE = DATA / "k4-tracker.toml"
VERDICTS = ("ruled out", "no match", "can't tell", "not recorded")
STATUSES = ("open", "doing", "done")
TRIED = {"id", "model", "verdict", "scope", "result", "source", "date"}
IDEA = {"id", "title", "why", "first_step", "related", "promise", "clarity", "effort", "status"}
SCORES = ("promise", "clarity", "effort")


def score(idea):
    return idea["promise"] * idea["clarity"] / idea["effort"]


def problems(data):
    """Everything wrong with the record, as sentences; empty if it is sound."""
    out = [f"unknown section {k!r}" for k in data if k not in ("tried", "idea")]
    seen, tried = set(), {t.get("id") for t in data.get("tried", [])}
    for kind, needed, optional in (("tried", TRIED, {"command", "runs"}), ("idea", IDEA, {"result"})):
        for i, e in enumerate(data.get(kind, []), 1):
            name = f"{kind} {e.get('id', f'number {i}')!r}"
            missing, extra = needed - e.keys(), e.keys() - needed - optional
            if missing or extra:
                out += [f"{name}: missing {k}" for k in sorted(missing)] + [f"{name}: unknown field {k}" for k in sorted(extra)]
                continue
            if e["id"] in seen:
                out.append(f"{name}: id used twice")
            seen.add(e["id"])
            if kind == "tried":
                if "runs" in e and not (isinstance(e["runs"], list) and all(isinstance(r, str) for r in e["runs"])):
                    out.append(f"{name}: runs must be a list of cluster run names, like [\"job-3-quick\"]")
                if e["verdict"] not in VERDICTS:
                    out.append(f"{name}: verdict must be one of {', '.join(VERDICTS)}")
                if not isinstance(e["date"], datetime.date):
                    out.append(f"{name}: date must be written like 2026-12-29, without quotes")
                continue
            if e["status"] not in STATUSES:
                out.append(f"{name}: status must be one of {', '.join(STATUSES)}")
            out += [f"{name}: {k} must be a whole number from 1 to 5" for k in SCORES
                    if type(e[k]) is not int or not 1 <= e[k] <= 5]
            out += [f"{name}: no tried entry called {r!r}" for r in e["related"] if r not in tried]
            if e["status"] == "done" and e.get("result") not in tried:
                out.append(f"{name}: a done idea needs `result`, the id of its tried entry")
    return out


def load(path=FILE):
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    if bad := problems(data):
        raise ValueError(f"{path.name} has mistakes:\n  " + "\n  ".join(bad))
    return {"tried": data.get("tried", []), "idea": data.get("idea", [])}


def ranked(ideas):
    """Unfinished ideas, best first; those with equal scores keep the file's order."""
    return sorted((i for i in ideas if i["status"] != "done"), key=score, reverse=True)


def _matches(entry, word):
    return word.lower() in " ".join(str(v) for v in entry.values()).lower()


def load_runs(path):
    """Finished cluster runs from runs.jsonl, oldest first; none if the file isn't there."""
    path = Path(path)
    if not path.exists():
        return []
    runs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            runs.append(json.loads(line))
        except ValueError:
            pass  # a line cut short by a crash
    return runs


def awaiting(data, runs):
    """K4 runs no [[tried]] entry names yet. Planted tests are checks of a search, not K4 results."""
    named = {r for t in data["tried"] for r in t.get("runs", [])}
    return [r for r in runs if r["run"] not in named and not r.get("planted")]


def report(data=None, word="", width=100, runs=()):
    data = data or load()
    tried = [t for t in data["tried"] if _matches(t, word)]
    ideas = [(n, i) for n, i in enumerate(ranked(data["idea"]), 1) if _matches(i, word)]
    done = [i for i in data["idea"] if i["status"] == "done" and _matches(i, word)]

    def para(label, text):
        return textwrap.fill(f"{label}{text}", width, initial_indent="      ", subsequent_indent="        ",
                             break_long_words=False, break_on_hyphens=False)

    out = ["KRYPTOS K4 TRACKER" + (f": entries mentioning {word!r}" if word else ""), ""]
    pending = [r for r in awaiting(data, runs) if _matches(r, word)]
    if not tried and not ideas and not done and not pending:
        return "\n".join(out + ["Nothing matches."])
    if pending:
        out += [f"Cluster runs awaiting review ({len(pending)}): finished, but no [[tried]] entry names them yet. "
                "Start one with --draft RUN.", ""]
        for r in pending:
            when = datetime.datetime.fromtimestamp(r["finished"]).strftime("%Y-%m-%d %H:%M")
            params = " ".join(f"{k}={v}" for k, v in r["params"].items())
            out += [f"  {r['run']}  [{r['search']} {params}]".replace(" ]", "]"),
                    para("Result: ", f"best {r['best_hits']}/{r['known']}, {r['full_matches']} full matches, "
                                     f"{r['unlikely_to_be_luck']} unlikely to be luck"
                                     + (f". INCOMPLETE: {len(r['failed'])} of {r['parts']} parts kept crashing and were not "
                                        "searched" if r.get("failed") else "")),
                    para("Ran: ", f"finished {when}, {r['hours']} h on {', '.join(r['machines']) or 'no computers'}"), ""]
    if ideas:
        out += ["What to try next, best first (promise x clarity / effort, each scored 1-5 by judgement)", ""]
        for n, i in ideas:
            doing = ", in progress" if i["status"] == "doing" else ""
            out += [f"  {n:>2}. {i['title']}  [{score(i):.1f} = {i['promise']} x {i['clarity']} / {i['effort']}{doing}]",
                    para("", i["why"]), para("First step: ", i["first_step"])]
            if i["related"]:
                out.append(para("Builds on: ", ", ".join(i["related"])))
            out.append("")
    if done:
        out += ["Done ideas", ""] + [f"  {i['title']}  [result: {i['result']}]" for i in done] + [""]
    meaning = {"ruled out": "every key in the scope was tested, and none fits if the clues are right",
               "no match": "nothing beyond luck, but the search was partial or could miss an answer",
               "can't tell": "too many keys fit by luck",
               "not recorded": "the search exists, but no K4 result is written down"}
    for v in VERDICTS:
        rows = [t for t in tried if t["verdict"] == v]
        if rows:
            out += [f"{v.capitalize()} ({len(rows)}): {meaning[v]}", ""]
        for t in rows:
            out += [f"  {t['model']}  [{t['id']}]", para("Scope: ", t["scope"]), para("Result: ", t["result"]),
                    para("Source: ", f"{t['source']}, {t['date']}")]
            if t.get("command"):
                out.append(f"      Run: python -m cipherlab {t['command']}")
            out.append("")
    return "\n".join(out).rstrip()


def draft(run_name, runs_path):
    """A [[tried]] entry for a finished cluster run, to check and paste into k4-tracker.toml."""
    from . import cluster

    run = {r["run"]: r for r in load_runs(runs_path)}[run_name]
    if run.get("planted"):
        return (f"# {run_name} was a planted test, not a K4 run, so it doesn't go in the tracker. It found "
                f"{run['full_matches']} full matches, best {run['best_hits']}/{run['known']}.")
    model, scope, command = cluster.make_search(run["search"], run["params"]).describe()
    full, strong = run["full_matches"], run["unlikely_to_be_luck"]
    failed = run.get("failed") or {}
    if failed:
        verdict = "not recorded"
        note = f"# INCOMPLETE: {len(failed)} of {run['parts']} parts kept crashing and were not searched, so nothing is ruled out."
    elif run.get("gaps"):
        verdict, note = "not recorded", "# INCOMPLETE: part of this space was not searched, so nothing is ruled out."
    elif strong:
        verdict, note = "not recorded", "# At least one full match is unlikely to be luck: look at it before choosing a verdict."
    elif full:
        verdict, note = "can't tell", "# Every full match is explained by luck. Use \"no match\" instead if few keys fit."
    else:
        verdict, note = "ruled out", "# No key fits every known letter, and the search was exhaustive."
    result = (f"Best {run['best_hits']}/{run['known']}. {full:,} full matches, {strong} unlikely to be luck."
              if run["best_hits"] else "Nothing fits every known letter.")
    if run.get("gaps"):
        result += " " + run["gaps"]
    if run["strongest"]:
        result += f" Strongest: {run['strongest'][0]}"
    if failed:
        result += f" Not searched: {len(failed)} of {run['parts']} parts, which kept crashing."
    machines = ", ".join(f"{m} ({n} parts)" for m, n in run["machines"].items())
    when = datetime.date.fromtimestamp(run["finished"])
    parts, hours = run["parts"], run["hours"]
    return "\n".join([
        f"# Draft from cluster run {run_name}. Check every field, the verdict above all, before committing.",
        note,
        "[[tried]]",
        f"id = {_toml(run_name)}",
        f"model = {_toml(model)}",
        f"verdict = {_toml(verdict)}",
        f"scope = {_toml(f'{scope} {parts} parts.')}",
        f"result = {_toml(result)}",
        f"source = {_toml(f'Cluster run {run_name}: {hours} h on {machines}')}",
        f"date = {when.isoformat()}",
        f"command = {_toml(command)}",
        f"runs = [{_toml(run_name)}]",
    ])


def _toml(text):
    return json.dumps(text, ensure_ascii=False)  # a JSON string is a valid TOML basic string
