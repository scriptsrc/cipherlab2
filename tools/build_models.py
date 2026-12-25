"""Rebuild cipherlab/data from wordfreq's word frequencies (dev-only dependency).

Letter statistics come from a long pseudo-text: words drawn at random in
proportion to how common they are, then run together without spaces.
"""
import gzip, re, unicodedata
from pathlib import Path
import numpy as np
from wordfreq import get_frequency_dict

OUT = Path(__file__).parent.parent / "cipherlab" / "data"
LANGS = ["en", "fr", "de", "es", "it"]


def fold(w):
    w = w.replace("ß", "ss").replace("œ", "oe").replace("æ", "ae")
    return "".join(c for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c))


def main():
    rng = np.random.default_rng(1843)
    arrays = {}
    for lang in LANGS:
        freqs = {}
        for w, f in get_frequency_dict(lang, wordlist="best").items():
            w = fold(w.lower().replace("'", "").replace("’", ""))
            if re.fullmatch(r"[a-z]+", w):
                freqs[w] = freqs.get(w, 0) + f
        ranked = sorted(freqs.items(), key=lambda t: -t[1])
        words = [w for w, _ in ranked]
        p = np.array([f for _, f in ranked]); p /= p.sum()
        text = "".join(words[i] for i in rng.choice(len(words), 3_000_000, p=p))
        a = np.frombuffer(text.encode(), np.uint8).astype(np.int64) - 97
        q = a[:-3] * 17576 + a[1:-2] * 676 + a[2:-1] * 26 + a[3:]
        counts = np.bincount(q, minlength=26**4)
        lq = np.log10((counts + 0.05) / (counts.sum() + 0.05 * 26**4)).astype(np.float32)
        uni = np.bincount(a, minlength=26) / len(a)
        sh = rng.permutation(a)[:500_000]
        qs = sh[:-3] * 17576 + sh[1:-2] * 676 + sh[2:-1] * 26 + sh[3:]
        arrays[f"{lang}_quad"] = np.round(lq, 2)
        arrays[f"{lang}_uni"] = uni
        arrays[f"{lang}_ref"] = np.array([lq[qs].mean(), lq[q].mean()])
        print(lang, len(words), "scrambled/real score:", arrays[f"{lang}_ref"].round(3), "IC", (uni**2).sum().round(4))
        with gzip.open(OUT / f"words_{lang}.txt.gz", "wt") as f:
            f.writelines(f"{w}\t{np.log10(x):.2f}\n" for w, x in zip(words[:40000], p))
        if lang == "en":
            print("palimpsest rank", words.index("palimpsest") if "palimpsest" in freqs else None)
            keys = [w for w in words if 3 <= len(w) <= 16]
            with gzip.open(OUT / "keywords.txt.gz", "wt") as f:
                f.write("\n".join(keys))
    np.savez_compressed(OUT / "ngrams.npz", **arrays)


main()
