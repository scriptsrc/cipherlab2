"""Kryptos: everything published about K4, and the solved sections for reference.

Official clues come from Jim Sanborn himself. Context is what's on the
sculpture or reported about it, and is labelled as such: treat it as hints, not facts.
Last checked December 2026.
"""
from dataclasses import dataclass

import numpy as np

from . import ciphers as C, cribs as X, kernels as K, lang as L, samples as S

ALPHABET = C.keyed_alphabet("KRYPTOS")  # KRYPTOSABCDEFGHIJLMNQUVWXZ, the tableau on the sculpture
K4 = S.K4

# Sanborn's four plaintext clues, positions counted from 1.
CRIBS = (X.Crib(22, "EASTNORTHEAST"), X.Crib(64, "BERLINCLOCK"))
CRIB_TEXT = " ".join(f"{c.start}:{c.word}" for c in CRIBS)


@dataclass(frozen=True)
class Clue:
    when: str
    kind: str  # "crib" (plaintext at known positions), "hint" (from Sanborn), "context" (reported, not a clue)
    text: str
    source: str


CLUES = (
    Clue("Nov 2010", "crib", "Positions 64–69, NYPVTT, decrypt to BERLIN.",
         "Sanborn, for the sculpture's 20th anniversary (The New York Times)."),
    Clue("Nov 2014", "crib", "Positions 70–74, MZFPK, decrypt to CLOCK, so 64–74 read BERLINCLOCK.",
         "Sanborn (The New York Times)."),
    Clue("Nov 2014", "hint", "\"You'd better delve into that particular clock.\" Also: \"There are several really interesting "
         "clocks in Berlin.\" Usually read as the Mengenlehreuhr (the set-theory clock, which tells time with lit blocks) "
         "or the Weltzeituhr (the World Clock at Alexanderplatz). His 2025 letter settled it: the World Clock.",
         "Sanborn, interviews after the 2014 clue."),
    Clue("Jan 2020", "crib", "Positions 26–34, QQPRNGKSS, decrypt to NORTHEAST.", "Sanborn (The New York Times)."),
    Clue("Aug 2020", "crib", "Positions 22–25, FLRV, decrypt to EAST, so 22–34 read EASTNORTHEAST. Some solvers suspect "
         "Sanborn confirmed this one without meaning to give it away, but it is confirmed.", "Sanborn, via his assistant."),
    Clue("Nov 2025", "hint", "Two events in Sanborn's life shaped K4: his 1986 trip to Egypt and the fall of the Berlin "
         "Wall in 1989. (K3 is Howard Carter's account of opening Tutankhamun's tomb.)",
         "Sanborn's open letter, released around the auction of his archive."),
    Clue("Nov 2025", "hint", "The BERLINCLOCK in the earlier clues refers to the World Clock in Berlin: the Weltzeituhr "
         "at Alexanderplatz (1969), a 24-sided drum naming cities in each time zone, with a ring of hours turning inside "
         "it. Not the Mengenlehreuhr, the set-theory clock many solvers had assumed.",
         "Sanborn's open letter, as reported by Scientific American, Nov 12 2025."),
    Clue("Nov 2025", "hint", "There is a K5: another 97-character message using a similar system, to be released once "
         "K4 has been solved by cryptanalysis.", "Sanborn's open letter."),
    Clue("Sep 2025", "context", "Writers Jarett Kobek and Richard Byrne found K4's plaintext among Sanborn's papers at the "
         "Smithsonian's Archives of American Art. Sanborn confirmed it. They have not published it, and they say finding "
         "the text is not the same as working out the method.", "News reports; Sanborn's statements."),
    Clue("Nov 2025", "context", "Sanborn's K4 archive, with the plaintext and method, sold at RR Auction for $962,500. "
         "In June 2026 the buyer was revealed as the investment firm Paradigm. As of late 2026 neither the plaintext nor "
         "the method has been published, and K4 is still unsolved by cryptanalysis.", "RR Auction; news reports."),
    Clue("1990", "context", "The sculpture's misspellings: IQLUSION in K1 (Q for L), UNDERGRUUND in K2 (U for O), "
         "DESPARATLY in K3 (A for E), and DIGETAL in the Morse code (E for I). Solvers note the odd letters, with an extra L "
         "in the tableau, spell EQUAL or QUAEL. Sanborn has said some errors are deliberate, without saying which.",
         "On the sculpture; the reading is the community's, not Sanborn's."),
    Clue("Apr 2006", "context", "Sanborn corrected K2: a letter was left out of the ciphertext, so its last words are "
         "X LAYER TWO, not ID BY ROWS. That suggests 'layers' matter, and that K4 may be enciphered more than once.",
         "Sanborn's correction; the inference is the community's."),
    Clue("1990", "context", "Morse code on the copper plates near the entrance: VIRTUALLY INVISIBLE, DIGETAL INTERPRETATU, "
         "SHADOW FORCES, LUCID MEMORY, T IS YOUR POSITION, SOS, RQ.", "On the sculpture."),
    Clue("1990s–2005", "context", "Ed Scheidt, the retired head of the CIA's Cryptographic Center who designed the systems with "
         "Sanborn, has said he taught Sanborn techniques that could be changed to mislead solvers, described as masking. "
         "Wording varies between interviews.", "Interviews with Scheidt; secondhand."),
)


def _decrypt_k3():
    a = L.letters(S.K3).astype(np.int64)
    for w in (4, 48):  # found by the turning solver: two anticlockwise turns
        out = np.empty(len(a), np.int64)
        K.turn_grid(a, w, False, out)
        a = out
    return L.to_text(a)


SOLVED = {
    "K1": ("Vigenère, KRYPTOS alphabet, key PALIMPSEST",
           L.to_text(L.letters(C.vigenere(S.K1, "PALIMPSEST", ALPHABET, decrypt=True)))),
    "K2": ("Vigenère, KRYPTOS alphabet, key ABSCISSA",
           L.to_text(L.letters(C.vigenere(S.K2, "ABSCISSA", ALPHABET, decrypt=True)))),
    "K3": ("Transposition: rows of 4 turned anticlockwise, then rows of 48 turned anticlockwise", _decrypt_k3()),
}


MORSE = "VIRTUALLY INVISIBLE DIGETAL INTERPRETATU SHADOW FORCES LUCID MEMORY T IS YOUR POSITION SOS RQ"


def running_key_texts():
    """Texts on or behind the sculpture, to try as running keys."""
    out = {f"{k} plaintext": v[1] for k, v in SOLVED.items()}
    out |= {"K1 ciphertext": S.K1, "K2 ciphertext": S.K2, "K3 ciphertext": S.K3, "Morse code": MORSE,
            "K1-K3 plaintext": "".join(v[1] for v in SOLVED.values()),
            "KRYPTOS tableau": "".join(ALPHABET[i:] + ALPHABET[:i] for i in range(26))}
    return out


def alignment(text=K4, cribs=CRIBS, width=None):
    """The ciphertext with known plaintext under it, so cribs can be read in place."""
    c = L.to_text(L.letters(text))
    known = X.letters_at(cribs)
    plain = "".join(chr(65 + known[i]) if i in known else "·" for i in range(len(c)))
    width = width or len(c)
    rows = []
    for s in range(0, len(c), width):
        ruler = "".join(str((i + 1) // 10 % 10) if (i + 1) % 10 == 0 else " " for i in range(s, min(s + width, len(c))))
        rows += [ruler, c[s : s + width], plain[s : s + width], ""]
    return "\n".join(rows).rstrip()


def sheet(width=97):
    """Everything here as plain text, for the terminal."""
    out = ["KRYPTOS K4", "", alignment(width=width), "", "What the cribs prove on their own:"]
    out += ["  • " + f for f in X.analyse(L.letters(K4), CRIBS)]
    out += ["", "Implied key letters at the crib positions (a repeating key would show the same pattern again):"]
    c = L.letters(K4)
    for a in ("", "KRYPTOS"):
        for fam, (name, _) in X.FAMILIES.items():
            label = f"{name}, {'KRYPTOS' if a else 'ordinary'} alphabet"
            out.append(f"  {label:<38} {X.key_text(X.implied_key(c, CRIBS, fam, a), a)}")
    out += ["", "Published clues:"]
    for cl in CLUES:
        out.append(f"  [{cl.kind}] {cl.when}: {cl.text}")
        out.append(f"      Source: {cl.source}")
    out += ["", "Solved sections, for reference:"]
    for name, (how, text) in SOLVED.items():
        out += [f"  {name} ({how})", f"      {text}"]
    return "\n".join(out)
