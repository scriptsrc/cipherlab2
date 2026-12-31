"""Turning grilles: the search finds every pattern brute force finds, and planted K4-sized answers."""
import itertools

import numpy as np
import pytest

from cipherlab import cribs as X, grille as G, lang as L, samples as S

P = L.to_text(L.letters(S.HOLMES))[:97]
CRIBS = [X.Crib(22, P[21:34]), X.Crib(64, P[63:74])]  # same places as K4's clues


def physical(plain, mask, clockwise):
    """Write a message through a real mask, turning it with numpy, and read the grid by rows."""
    grid, letters = np.full(mask.shape, ".", "<U1"), iter(plain)
    for t in range(4):
        turned = np.rot90(mask, -t if clockwise else t)
        for r, k in np.argwhere(turned):
            grid[r, k] = next(letters)
    return "".join(grid.ravel())


@pytest.mark.parametrize("clockwise", (0, 1))
def test_the_grille_turns_like_a_real_one(clockwise):
    rng = np.random.default_rng(clockwise)
    turns, (orbit, lag) = rng.integers(0, 4, 25), G.orbits(10, clockwise)
    mask = ((turns[orbit] + lag) % 4 == 0).reshape(10, 10)
    text = L.to_text(L.letters(S.HOLMES))[:100]
    s = G.Setting(clockwise, 0, 0, 0, 0, 0, 0)
    assert mask.sum() == 25 and G.encrypt(text, turns, "A", s) == physical(text, mask, clockwise)


@pytest.mark.parametrize("through,columns", ((0, 0), (0, 1), (1, 0), (1, 1)))
def test_finds_exactly_the_patterns_brute_force_finds(through, columns):
    """6x6 grilles have 4^9 patterns: few enough to try them all."""
    s = G.Setting(columns, columns, through, through, 1 - columns, 1, through)
    rng, side, n = np.random.default_rng(5), 6, 34
    text = P[:n]
    cribs = [X.Crib(8, text[7:13]), X.Crib(24, text[23:27])]
    cipher = G.encrypt(text, rng.integers(0, 4, 9), "CAB", s, side)
    g = G.Grille(cipher, cribs, s, 3, side)
    grid, (orbit, lag) = G.grid_places(side, n, s.columns, s.spare_first), G.orbits(side, s.clockwise)
    c, known, want = g.st.ca, dict(zip(g.st.cp.tolist(), g.st.cv.tolist())), 0
    for turns in itertools.product(range(4), repeat=9):
        shows, key, ok = (np.array(turns)[orbit] + lag) % 4, {}, True
        cells = np.lexsort((np.arange(side * side), shows))
        for hole, place in enumerate(grid[cells][grid[cells] >= 0].tolist()):
            p, q = (place, hole) if through else (hole, place)
            if p in known:
                k = (c[q] + known[p]) % 26 if s.beaufort else (c[q] - known[p]) % 26
                if key.setdefault((q if s.after else p) % 3, k) != k:
                    ok = False
                    break
        want += ok
    got = [g.block(b) for b in range(g.blocks)]
    assert want > 0 and sum(f for f, _, _ in got) == want and not any(miss for _, _, miss in got)


@pytest.mark.parametrize("through,columns,key", (
    (0, 0, "BERLIN"), (0, 1, "KRYPTOS"), pytest.param(1, 0, "PALIMPSEST", marks=pytest.mark.slow),
    pytest.param(1, 1, "ABSCISSA", marks=pytest.mark.slow)))
def test_finds_a_planted_grille(through, columns, key):
    rng = np.random.default_rng(len(key))
    s = G.Setting(1, columns, 0, through, columns, 1, 0)
    cipher = G.encrypt(P, rng.integers(0, 4, 25), key, s)
    m, i = len(key), G.SETTINGS.index(s)
    texts = [f for k in range(G.slices(m)) for f in G.run_part(cipher, CRIBS, f"{m}|{i}|{k}|{G.slices(m)}")[2]]
    best = max(texts, key=lambda f: f.fit)
    assert best.text == P and best.full and best.chance < 0.01 and best.params["key"] == key


def test_parts_cover_every_block_once():
    names = G.parts(8, 11)
    assert len(names) == len(set(names)) == 128 * (1 + 4 + 4 + 16)
    s = G.Grille(P, CRIBS, G.SETTINGS[0], 11)
    mine = [int(k) for m, i, k, _ in (n.split("|") for n in names) if (m, i) == ("11", "0")]
    assert sorted(b for k in mine for b in range(k, s.blocks, 16)) == list(range(s.blocks))


def test_text_must_fill_the_grid():
    with pytest.raises(ValueError, match="94 to 100"):
        G.check(P[:80], CRIBS)