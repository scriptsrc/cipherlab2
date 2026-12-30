"""Known plaintext ("cribs"): letters you already know at known positions.

A crib can't decrypt anything by itself, but it rules ideas out quickly. For a
substitution with a repeating key, every crib letter gives away one key letter,
and those key letters must repeat with the key. If they don't, no key of that
length can be right, however good the decryption reads.
"""
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import lang as L
from .ciphers import keyed_alphabet

# How each family relates cipher (c), plain (p) and key (k), as positions in the alphabet.
FAMILIES = {
    "vigenere": ("Vigenère", "c = p + k"),
    "beaufort": ("Beaufort", "c = k − p"),
    "variant": ("Variant Beaufort", "c = p − k"),
}


@dataclass(frozen=True)
class Crib:
    start: int  # counted from 1, as Kryptos clues are published
    word: str

    @property
    def end(self):
        return self.start + len(self.word) - 1


def parse(text: str) -> list[Crib]:
    """'22:EASTNORTHEAST 64:BERLINCLOCK' -> cribs. Commas, spaces or semicolons separate them."""
    out = []
    for part in re.split(r"[\s,;]+", (text or "").strip()):
        if not part:
            continue
        m = re.fullmatch(r"(\d+)\s*[:=]\s*([A-Za-z]+)", part)
        if not m or int(m.group(1)) < 1:
            raise ValueError(f"Can't read {part!r}. Write a position and the letters, like 64:BERLIN.")
        out.append(Crib(int(m.group(1)), L.fold(m.group(2))))
    return out


def letters_at(cribs) -> dict[int, int]:
    """Position (from 0) -> plain letter (0-25). Overlapping cribs must agree."""
    out = {}
    for c in cribs:
        for i, ch in enumerate(c.word):
            pos, v = c.start - 1 + i, ord(ch) - 65
            if out.get(pos, v) != v:
                raise ValueError(f"Two cribs disagree about position {pos + 1}.")
            out[pos] = v
    return out


def fits(cribs, n) -> list[str]:
    """Problems that stop the cribs being used on a text of n letters."""
    return [f"{c.word} at {c.start} runs past the end ({n} letters)." for c in cribs if c.end > n]


def hits(arr, cribs) -> tuple[int, int]:
    """How many crib letters a decryption gets right, out of how many."""
    known = letters_at(cribs)
    return sum(1 for p, v in known.items() if p < len(arr) and arr[p] == v), len(known)


def implied_key(c_arr, cribs, family="vigenere", alphabet=""):
    """Key letter each crib letter would need, as {position: alphabet index}."""
    s = keyed_alphabet(alphabet)
    pos = {ch: i for i, ch in enumerate(s)}
    out = {}
    for p, v in sorted(letters_at(cribs).items()):
        ci, pi = pos[chr(65 + int(c_arr[p]))], pos[chr(65 + v)]
        out[p] = {"vigenere": ci - pi, "beaufort": ci + pi, "variant": pi - ci}[family] % 26
    return out


def key_text(key, alphabet=""):
    s = keyed_alphabet(alphabet)
    return "".join(s[k] for k in key.values())


def period_conflicts(key: dict, period: int) -> int:
    """Crib positions that share a slot in a repeating key of this length but need different key letters."""
    slots = {}
    for p, k in key.items():
        slots.setdefault(p % period, Counter())[k] += 1
    return sum(sum(c.values()) - max(c.values()) for c in slots.values())


def consistent_periods(key: dict, longest: int) -> list[int]:
    """Key lengths that the crib letters don't contradict.

    A long key is always 'consistent' once every crib letter has a slot of its
    own, which proves nothing. So only lengths where at least two crib letters
    share a slot are worth reporting."""
    out = []
    for m in range(1, longest + 1):
        shared = len(key) - len({p % m for p in key})
        if shared and period_conflicts(key, m) == 0:
            out.append(m)
    return out


def self_encrypted(c_arr, cribs) -> list[int]:
    """Positions (from 1) where the letter encrypts to itself.

    Enigma-style machines never do this. A Vigenère key letter of A (or the
    alphabet's first letter) does."""
    return [p + 1 for p, v in sorted(letters_at(cribs).items()) if p < len(c_arr) and c_arr[p] == v]


def transposition_shortfall(c_arr, cribs) -> dict[str, tuple[int, int]]:
    """Letters the cribs need more of than the ciphertext has: letter -> (needed, present).

    A transposition only moves letters, so any shortfall rules out transposition on its own."""
    need, have = Counter("".join(c.word for c in cribs)), Counter(L.to_text(c_arr))
    return {ch: (need[ch], have[ch]) for ch in sorted(need) if need[ch] > have[ch]}


def differences(c_arr, cribs):
    """Cipher minus plain at each crib position, as (position from 1, cipher, plain, difference).

    A pure Vigenère with the ordinary alphabet makes the difference the key letter."""
    out = []
    for p, v in sorted(letters_at(cribs).items()):
        c = int(c_arr[p])
        out.append((p + 1, chr(65 + c), chr(65 + v), (c - v) % 26))
    return out


def analyse(c_arr, cribs, alphabets=("", "KRYPTOS"), longest=None):
    """Everything the cribs can tell on their own, as plain sentences."""
    c_arr = np.asarray(c_arr)
    n = len(c_arr)
    longest = longest or min(n // 2, 48)
    facts = []
    known = letters_at(cribs)
    facts.append(f"{len(known)} letters of plaintext are known, at {len(cribs)} place(s): "
                 + ", ".join(f"{c.word} at {c.start}–{c.end}" for c in cribs) + ".")
    short = transposition_shortfall(c_arr, cribs)
    if short:
        what = ", ".join(f"{need} {ch}'s but the ciphertext has {have}" for ch, (need, have) in short.items())
        facts.append(f"Transposition alone is impossible: the cribs need {what}. Letters must have been replaced, "
                     "perhaps as well as moved.")
    same = self_encrypted(c_arr, cribs)
    if same:
        facts.append(f"At position{'s' if len(same) > 1 else ''} {', '.join(map(str, same))} a letter stands for itself. "
                     "That rules out Enigma-style machines, which never do this.")
    blind = untestable_periods(known, longest)
    for a in alphabets:
        aname = f"{keyed_alphabet(a)[:7]}… alphabet" if a else "ordinary alphabet"
        for fam, (name, _) in FAMILIES.items():
            key = implied_key(c_arr, cribs, fam, a)
            ok = consistent_periods(key, longest)
            if ok:
                facts.append(f"{name}, {aname}: a repeating key of length {', '.join(map(str, ok))} fits the cribs.")
            else:
                facts.append(f"{name}, {aname}: every repeating key of length 1–{longest} that the cribs can test is ruled out.")
    if blind:
        facts.append(f"Key lengths {', '.join(map(str, blind))} can't be tested: no two known letters fall in the same "
                     "place in the key, so any key letters would do.")
    return facts


def untestable_periods(known, longest) -> list[int]:
    """Key lengths at which every known letter has a key slot to itself."""
    return [m for m in range(1, longest + 1) if len({p % m for p in known}) == len(known)]
