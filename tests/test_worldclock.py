"""The World Clock searches must find answers planted under a made-up clock, and read the city file."""
import numpy as np

from cipherlab import ciphers as C, hunt as H, kryptos as Y, lang as L, worldclock as W
from tests.test_hunt import CRIBS, KA, P, enc, move

ABC = L.to_text(np.arange(26))


def made_up_clock(ene=None):
    rng = np.random.default_rng(7)
    faces = [(f"{o:+d}", [L.to_text(rng.integers(0, 26, rng.integers(5, 9))) for _ in range(3)]) for o in range(-11, 13)]
    return W.Clock(faces, ene)


def found(ct, clock, model):
    return [f for f in W.search(ct, CRIBS, clock) if f.full and f.params.get("model") == model and f.text == P]


def test_running_key_round_the_drum():
    clock = made_up_clock(ene=5)
    doubled, starts, _ = W.drum_text(clock)
    key = L.to_text(doubled[starts[5] : starts[5] + 97])
    hits = found(enc(P, key, KA), clock, "drum")
    assert {f.params["where"] for f in hits} == {"any letter", "start of a face", "east-northeast face"}
    ene = next(f for f in hits if f.params["where"] == "east-northeast face")
    assert ene.chance < next(f for f in hits if f.params["where"] == "any letter").chance


def test_city_name_as_repeating_key():
    clock = made_up_clock()
    name = clock.faces[2][1][0]
    assert found(enc(P, name, ABC, fam=1), clock, "keyword")


def test_city_name_as_alphabet_keyword():
    clock = made_up_clock()
    name = clock.faces[9][1][1]
    hits = [f for f in W.search(enc(P, "SEVENKY", C.keyed_alphabet(name)), CRIBS, clock)
            if f.full and f.params.get("model") == "alphabet" and f.params["alphabet"] == name]
    assert any(f.params["period"] == 7 and f.params["fam"] == 0 for f in hits)


def test_one_column_per_face_from_the_east_northeast_face():
    clock = made_up_clock(ene=4)
    src = H.columnar_src(np.array([(4 + i) % 24 for i in range(24)]), 97)
    hits = found(enc(move(P, src), "CLOCK", KA), clock, "columns")
    assert any(f.params["start"] == 4 and "east-northeast" in f.model for f in hits)


def test_reads_the_city_file(tmp_path):
    p = tmp_path / "clock.txt"
    p.write_text("# comment\nENE: +3\n+2: KAIRO, ATHEN\nUTC+3: MOSKAU, BAGDAD  # note\n+5:30: NEW DELHI +30\n−4:\n")
    clock = W.load(p)
    assert [f for f, _ in clock.faces] == ["+2", "+3", "+5:30", "-4"]
    assert clock.faces[1][1] == ["MOSKAU", "BAGDAD"] and clock.ene == 1
    assert L.to_text(L.letters(clock.faces[2][1][0])) == "NEWDELHI"
    assert W.load("world-clock-cities.txt").cities == []  # the template ships empty


def test_k4_facts_without_a_city_list():
    assert "No key with one letter per face" in W.notes(Y.K4, Y.CRIBS)[0]
