"""Build cipherlab/data/keywords_extra.txt.gz: words that keywords.txt.gz lacks.

Sources: Grady Ward's Moby word lists (public domain; Project Gutenberg ebook #3201:
single, compound, crosswd, names and places), plus a short hand-made list of rare
words near Kryptos's themes. Phrases are run together (BERLIN WALL -> BERLINWALL).
Only the known-plaintext searches read this file, so the other attacks stay as fast.

    python tools/build_extra_keywords.py FOLDER_WITH_MOBY_TXT_FILES
"""
import gzip
import sys
import unicodedata
from pathlib import Path

OUT = Path(__file__).parent.parent / "cipherlab" / "data"
MOBY = ["single.txt", "compound.txt", "crosswd.txt", "names.txt", "places.txt"]
LONGEST = 48

# Rare words around Kryptos's themes: time, sundials and clocks; surveying, maps and
# magnetism (K2); Egypt and Carter's tomb (K3); and the sculpture itself.
HAND = """
    analemma, gnomon, horologe, horologium, clepsydra, orrery, armillary, astrolabe, ephemeris, equation of time,
    sidereal, synodic, ecliptic, precession, nutation, meridian, antemeridian, postmeridian, solstice, equinox,
    weltzeituhr, world clock, mengenlehreuhr, set theory clock, urania,
    abscissa, ordinate, azimuth, declination, inclination, isogonic, agonic, magnetic north, lodestone,
    theodolite, triangulation, benchmark, geodesy, geodetic, loxodrome, rhumb line, graticule,
    palimpsest, kryptos, iqlusion, undergruund, desparatly, antipodes, scheidt, sanborn, langley,
    tutankhamun, tutankhamen, howard carter, carnarvon, valley of the kings, sarcophagus, cartouche
    """


def fold(w):
    w = w.replace("ß", "ss").replace("œ", "oe").replace("æ", "ae")
    return "".join(c for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c))


def letters(w):
    return "".join(c for c in fold(w).lower() if "a" <= c <= "z")


def main(folder):
    known = set(gzip.open(OUT / "keywords.txt.gz", "rt").read().split())
    raw = [line for name in MOBY for line in (Path(folder) / name).read_bytes().decode("latin-1").splitlines()]
    raw += HAND.split(",")
    seen, out = set(known), []
    for r in raw:
        w = letters(r)
        if 3 <= len(w) <= LONGEST and w not in seen:
            seen.add(w)
            out.append(w)
    with gzip.open(OUT / "keywords_extra.txt.gz", "wt") as f:
        f.write("\n".join(out))
    print(f"{len(out):,} extra words; {len(known) + len(out):,} in all")


main(sys.argv[1])
