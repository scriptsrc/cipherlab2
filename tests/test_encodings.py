"""Undoing encodings: every format, ambiguous input, and input that must be left alone."""
import base64, bz2, gzip, html, io, lzma, time, urllib.parse, zipfile, zlib

import numpy as np
import pytest

from cipherlab import analysis, ciphers as C, encodings as E, lang as L, samples as S

T = "Meet me at the old bridge at midnight, and bring the second map with you."
B = T.encode()


def b64(b):
    return base64.b64encode(b).decode()


def base58(b):
    n, out = int.from_bytes(b, "big"), ""
    while n:
        n, r = divmod(n, 58)
        out = E.BASE58[r] + out
    return out


def deflate(b):
    c = zlib.compressobj(wbits=-15)
    return c.compress(b) + c.flush()


def zipped(*names, data=B):
    f = io.BytesIO()
    with zipfile.ZipFile(f, "w", zipfile.ZIP_DEFLATED) as z:
        for n in names:
            z.writestr(n, data)
    return f.getvalue()


def dump(b, colon):
    rows = []
    for i in range(0, len(b), 16):
        row, text = b[i : i + 16], b[i : i + 16].decode()
        rows.append(f"{i:08x}: {row.hex(' ', -2):<39}  {text}" if colon else f"{i:08x}  {row[:8].hex(' ')}  {row[8:].hex(' '):<23}  |{text}|")
    return "\n".join(rows)


def join(form, sep=" "):
    return sep.join(form.format(x) for x in B)


CASES = {
    "hex": (B.hex(), ["hexadecimal"]), "hex colons": (B.hex(":"), ["hexadecimal"]), "hex semicolons": (B.hex(";"), ["hexadecimal"]),
    "hex dashes": (B.hex("-").upper(), ["hexadecimal"]), "hex 0x": (join("0x{:02x}", ", "), ["hexadecimal"]),
    "hex \\x": (join("\\x{:02x}", ""), ["hexadecimal"]), "xxd": (dump(B, True), ["hex dump"]), "hexdump -C": (dump(B, False), ["hex dump"]),
    "binary": (join("{:08b}"), ["binary"]), "binary commas": (join("{:08b}", ","), ["binary"]),
    "octal": (join("{:03o}"), ["octal character codes"]), "octal \\": (join("\\{:03o}", ""), ["octal character codes"]),
    "decimal": (join("{}"), ["decimal character codes"]), "decimal semicolons": (join("{}", ";"), ["decimal character codes"]),
    "base32": (base64.b32encode(B).decode(), ["Base32"]), "base32 bare": (base64.b32encode(B).decode().rstrip("="), ["Base32"]),
    "base32hex": (base64.b32hexencode(B).decode(), ["Base32hex"]), "base58": (base58(B), ["Base58"]),
    "base64": (b64(B), ["Base64"]), "base64 bare": (b64(B).rstrip("="), ["Base64"]),
    "base64 lines": ("\n".join(b64(B)[i : i + 20] for i in range(0, 100, 20)), ["Base64"]),
    "ascii85": (base64.a85encode(B).decode(), ["Ascii85"]), "ascii85 marked": (base64.a85encode(B, adobe=True).decode(), ["Ascii85"]),
    "base85": (base64.b85encode(B).decode(), ["Base85"]),
    "z85": (base64.b85encode(B).decode().translate(str.maketrans(E.BASE85, E.Z85)), ["Z85"]),
    "url": (urllib.parse.quote(T), ["URL escapes"]), "url all": (join("%{:02X}", ""), ["URL escapes"]),
    "html": (join("&#{};", ""), ["HTML entities"]), "html hex": (join("&#x{:x};", ""), ["HTML entities"]),
    "unicode": (join("\\u{:04x}", ""), ["Unicode escapes"]), "unicode U+": (join("U+{:04X}"), ["Unicode escapes"]),
    "gzip": (b64(gzip.compress(B)), ["Base64", "gzip"]), "zlib": (b64(zlib.compress(B)), ["Base64", "zlib"]),
    "deflate": (b64(deflate(B)), ["Base64", "deflate"]), "bzip2": (b64(bz2.compress(B)), ["Base64", "bzip2"]),
    "xz": (b64(lzma.compress(B)), ["Base64", "xz"]), "zip": (b64(zipped("a.txt")), ["Base64", "zip"]),
    "gzip hex": (gzip.compress(B).hex(), ["hexadecimal", "gzip"]),
    "nested": (urllib.parse.quote(b64(gzip.compress(base64.b85encode(B)))).replace("/", "%2F") + "%0A%0A", ["URL escapes", "Base64", "gzip", "Base85"]),
}


@pytest.mark.parametrize("name", CASES)
def test_format(name):
    text, chain = CASES[name]
    layers = E.peel(text)
    assert [n for n, _ in layers] == chain and layers[-1][1] == B
    assert analysis.analyze(text).suggestions[0].solver == "encodings"


@pytest.mark.parametrize("text,want", [
    ("=C3=A0 bient=C3=B4t, mon cher ami", "à bientôt, mon cher ami"), ("Tom &amp; Jerry &lt;3", "Tom & Jerry <3"),
    ("\\ud83d\\ude00 hello there", "😀 hello there"), ("72 101 108 108 111 10 119 111 114 108 100", "Hello\nworld"),
    ("110 145 154 154 157 040 167 157 162 154 144", "Hello world"), ("13;5;5;20;13;5;1;20;14;15;15;14", "MEETMEATNOON"),
])
def test_other_text(text, want):
    assert E.peel(text)[-1][1].decode() == want


def test_unreadable_bytes_still_reach_the_xor_attack():
    data = C.xor(S.HOLMES.encode(), b"\x13kEy")
    assert E.peel(data.hex()) == [("hexadecimal", data)]
    assert [n for n, _ in E.peel(b64(data.hex().encode()))] == ["Base64", "hexadecimal"]


# Nihilist numbers are valid hex as written; the analysis recognises them before trying encodings.
@pytest.mark.parametrize("s", [s for s in S.SAMPLES if s.id not in ("layers", "xor", "homophonic", "nihilist")], ids=lambda s: s.id)
def test_ciphers_are_not_taken_for_encodings(s):
    assert E.peel(s.text) == []


@pytest.mark.parametrize("text", [T, S.HOLMES, "Call me on 555-0199 after 9pm, or at room 12B", "100% sure, 50% off", "a=b and c=d", "Fish & chips; salt"])
def test_ordinary_writing_is_left_alone(text):
    assert E.peel(text) == []


@pytest.mark.parametrize("alphabet", ["ABCDEFGHIJKLMNOPQRSTUVWXYZ", E.BASE58, E.BASE85, "".join(map(chr, range(33, 118)))], ids=["A-Z", "58", "85", "ascii85"])
def test_random_symbols_are_not_given_a_readable_meaning(alphabet):
    rng = np.random.default_rng(1)
    for n in list(range(12, 60)) * 4:
        layers = E.peel("".join(rng.choice(list(alphabet), n)))
        assert not layers or E.printable(layers[-1][1]) is None


def test_a_compression_bomb_is_refused_quickly():
    big = b"A" * 200_000_000
    t = time.perf_counter()
    for packed in (gzip.compress(big, 1), bz2.compress(big[:50_000_000]), zipped("a", data=big[: E.LIMIT + 1])):
        start = time.perf_counter()
        assert len(E.peel(b64(packed))) == 1
        assert time.perf_counter() - start < 5


@pytest.mark.parametrize("data", [gzip.compress(B)[:-12], gzip.compress(B)[:20], zipped("a", "b"), b"PK\3\4" + bytes(40), bz2.compress(B)[:-9]])
def test_damaged_or_unsupported_archives_stay_bytes(data):
    assert E.peel(data.hex()) == [("hexadecimal", data)]
