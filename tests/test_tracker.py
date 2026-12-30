import copy
import re
import subprocess
import sys

import pytest

from cipherlab import cribs as X, kryptos, lang as L, tracker as T


def test_the_shipped_record_is_sound_and_ranked():
    data = T.load()
    scores = [T.score(i) for i in T.ranked(data["idea"])]
    assert data["tried"] and scores == sorted(scores, reverse=True)
    text = T.report(data)
    assert all(t["model"] in text for t in data["tried"]) and all(i["title"] in text for i in data["idea"])


def test_proofs_in_the_record_still_hold():
    assert len(set(kryptos.K4)) == 26  # small-squares
    facts = " ".join(X.analyse(L.letters(kryptos.K4), kryptos.CRIBS))
    assert "Transposition alone is impossible" in facts and "33, 74" in facts and "27, 28, 29" in facts


def test_every_command_uses_real_options():
    out = subprocess.run([sys.executable, "-m", "cipherlab", "--help"], capture_output=True, text=True, check=True).stdout
    options = set(re.findall(r"--[a-z0-9-]+", out))
    used = {o for t in T.load()["tried"] for o in re.findall(r"--[a-z0-9-]+", t.get("command", ""))}
    assert used and used <= options


@pytest.mark.parametrize("kind,field,value,complaint", [
    ("tried", "verdict", "impossible", "verdict must be"),
    ("tried", "date", "yesterday", "date must be"),
    ("tried", "scoop", "typo", "unknown field scoop"),
    ("idea", "promise", 9, "from 1 to 5"),
    ("idea", "effort", 0, "from 1 to 5"),
    ("idea", "related", ["nothing"], "no tried entry"),
    ("idea", "status", "done", "needs `result`"),
])
def test_mistakes_are_reported(kind, field, value, complaint):
    data = copy.deepcopy(T.load())
    if kind == "idea":
        data[kind][0].pop("result", None)  # so marking it done without one is a mistake, even if it was done
    data[kind][0][field] = value
    assert any(complaint in p for p in T.problems(data))


def test_missing_fields_and_repeated_ids_are_reported():
    data = copy.deepcopy(T.load())
    del data["tried"][0]["scope"]
    data["tried"][2]["id"] = data["tried"][1]["id"]
    bad = T.problems(data)
    assert any("missing scope" in p for p in bad) and any("used twice" in p for p in bad)


def test_search_and_finished_ideas():
    data = copy.deepcopy(T.load())
    assert "Hill cipher" in T.report(data, "hill") and "Autokey" not in T.report(data, "hill")
    assert "Nothing matches" in T.report(data, "zzzz")
    first = T.ranked(data["idea"])[0]
    first.update(status="done", result="hill")
    assert not T.problems(data) and first not in T.ranked(data["idea"])
