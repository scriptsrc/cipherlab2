"""The K4 tracker: what has been tried, how far each result goes, and what to try next.

The record is data/k4-tracker.toml, written by hand (or by whoever ran the search).
This reads it, checks it for mistakes, and prints it with the ideas in order."""
import datetime
import textwrap
import tomllib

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
    for kind, needed, optional in (("tried", TRIED, {"command"}), ("idea", IDEA, {"result"})):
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


def report(data=None, word="", width=100):
    data = data or load()
    tried = [t for t in data["tried"] if _matches(t, word)]
    ideas = [(n, i) for n, i in enumerate(ranked(data["idea"]), 1) if _matches(i, word)]
    done = [i for i in data["idea"] if i["status"] == "done" and _matches(i, word)]

    def para(label, text):
        return textwrap.fill(f"{label}{text}", width, initial_indent="      ", subsequent_indent="        ",
                             break_long_words=False, break_on_hyphens=False)

    out = ["KRYPTOS K4 TRACKER" + (f": entries mentioning {word!r}" if word else ""), ""]
    if not tried and not ideas and not done:
        return "\n".join(out + ["Nothing matches."])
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
