"""Encodings are not ciphers: no key, just a different way of writing bytes.

Several encodings can fit the same characters: "110 145" is octal or decimal, and nearly
anything is valid Base85. So every decoder that fits is tried, its output is searched the
same way, and the chain with the best ending wins: text that reads as language, then other
readable text, then bytes. (The idea of trying everything comes from CyberChef's Magic.)
"""
import base64, bz2, html, io, lzma, quopri, re, zipfile, zlib
from typing import NamedTuple
from urllib.parse import unquote_to_bytes

from . import lang as L
from .lang import fold

LIMIT = 1_000_000  # bytes a compressed layer may expand to; more is refused, so a tiny input can't fill memory
DEPTH = 6
TRIES = 200  # decodings tried in all, whatever the input
SEPARATORS = r"[\s,;:]+"
MORSE = dict(zip(
    ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. "
    "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----.".split(),
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
BACON24 = "ABCDEFGHIKLMNOPQRSTUWXYZ"
BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BASE85 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz!#$%&()*+-;<=>?@^_`{|}~"
Z85 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#"


def _numbers(t, separators=SEPARATORS):
    """The text's numbers as strings, if it holds nothing else; otherwise []."""
    parts = [x for x in re.split(separators, t.strip()) if x]
    return parts if all(x.isascii() and x.isdigit() for x in parts) else []


def _codes(values):
    """Character codes as bytes, if they could all belong to text."""
    if len(values) >= 4 and all(32 <= v < 256 or v in (9, 10, 13) for v in values):
        return bytes(values)


def _hex(t):
    parts = [x for x in re.split(r"0x|\\x|[,;:-]", re.sub(r"\s+", " ", t)) if x.strip()]
    if len(parts) > 1 and any(len(x.replace(" ", "")) % 2 for x in parts):
        return None  # separators other than spaces must fall between whole bytes
    s = "".join(parts).replace(" ", "")
    if len(s) >= 8 and len(s) % 2 == 0 and re.fullmatch(r"[0-9a-fA-F]+", s):
        return bytes.fromhex(s)


def _hexdump(t):
    """The layout of xxd and hexdump -C: an offset, up to 16 bytes, then the same bytes as text."""
    out = bytearray()
    for line in t.strip().splitlines():
        m = re.match(r"\s*([0-9a-fA-F]{4,16})(:?)(?:\s+(.*))?$", line)
        if not m or int(m[1], 16) != len(out):
            return None
        body = (m[3] or "").split("|")[0]
        if m[2]:
            body = re.split(r"\s{2,}", body)[0]  # xxd puts two spaces before the text
        body = re.sub(r"\s", "", body)
        if len(body) % 2 or len(body) > 64 or not re.fullmatch(r"[0-9a-fA-F]*", body):
            return None
        out += bytes.fromhex(body)
    return bytes(out) if len(out) >= 4 else None


def _binary(t):
    s = re.sub(SEPARATORS, "", t)
    if len(s) >= 16 and len(s) % 8 == 0 and set(s) == {"0", "1"}:
        return bytes(int(s[i : i + 8], 2) for i in range(0, len(s), 8))


def _octal(t):
    n = _numbers(t.replace("\\", " "))
    if all(2 <= len(x) <= 3 and not set(x) & {"8", "9"} for x in n):
        return _codes([int(x, 8) for x in n])


def _decimal(t):
    n = _numbers(t)
    if all(len(x) <= 3 for x in n):
        return _codes([int(x) for x in n])


def _a1z26(t):
    n = re.findall(r"\d+", t)
    if len(n) >= 4 and re.fullmatch(r"[\d\s,;./|-]+", t.strip()) and all(len(x) <= 2 and 1 <= int(x) <= 26 for x in n):
        words = re.split(r"\s*[/|]\s*|\s{2,}", t.strip())
        if len(words) == 1 and re.search(r"\d-\d", t):  # 8-9 20-8-5-18-5
            words = t.split()
        return " ".join("".join(chr(64 + int(x)) for x in re.findall(r"\d+", w)) for w in words).encode()


def _try(f, *args, **kw):
    try:
        return f(*args, **kw)
    except (ValueError, OverflowError):  # binascii.Error is a ValueError
        return None


def _base32(t):
    s = re.sub(r"\s", "", t)
    if len(s) >= 16 and len(s) % 8 == 0 and re.fullmatch(r"[A-Z2-7]+=*", s) and re.search(r"[2-7=]", s):
        return _try(base64.b32decode, s)


def _base32_loose(t):
    """No padding, or lowercase."""
    s = re.sub(r"\s", "", t).upper().rstrip("=")
    if len(s) >= 13 and re.fullmatch(r"[A-Z2-7]+", s) and re.search(r"[2-7]", s):
        return _try(base64.b32decode, s + "=" * (-len(s) % 8))


def _base32hex(t):
    s = re.sub(r"\s", "", t).upper().rstrip("=")
    if len(s) >= 13 and re.fullmatch(r"[0-9A-V]+", s) and re.search(r"[0-9]", s):
        return _try(base64.b32hexdecode, s + "=" * (-len(s) % 8))


def _base64_letters(t):
    s = re.sub(r"\s", "", t).replace("-", "+").replace("_", "/")
    if re.search(r"[a-z]", s) and re.search(r"[A-Z]", s) and re.search(r"[0-9+/=]", s) and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", s):
        return s


def _base64(t):
    s = _base64_letters(t)
    if s and len(s) >= 8 and len(s) % 4 == 0 and " " not in t.strip():
        return _try(base64.b64decode, s, validate=True)


def _base64_loose(t):
    """No padding, or with spaces in it, which ordinary writing has too."""
    s = (_base64_letters(t) or "").rstrip("=")
    if len(s) >= 8 and len(s) % 4 != 1:
        return _try(base64.b64decode, s + "=" * (-len(s) % 4), validate=True)


def _base58(t):
    s = t.strip()
    if 12 <= len(s) <= 2000 and re.fullmatch(r"[1-9A-HJ-NP-Za-km-z]+", s):
        n = 0
        for c in s:
            n = n * 58 + BASE58.index(c)
        return bytes(len(s) - len(s.lstrip("1"))) + n.to_bytes((n.bit_length() + 7) // 8, "big")


def _ascii85_marked(t):
    s = t.strip()
    if s.startswith("<~") and s.endswith("~>") and len(s) > 4:
        return _try(base64.a85decode, s, adobe=True)


def _ascii85(t):
    s = re.sub(r"\s", "", t)
    if len(s) >= 10 and re.fullmatch(r"[!-uz]+", s):
        return _try(base64.a85decode, s)


def _base85(t):
    s = re.sub(r"\s", "", t)
    return _try(base64.b85decode, s) if len(s) >= 10 and s.isascii() else None


def _z85(t):
    s = re.sub(r"\s", "", t)
    if len(s) >= 10 and set(s) <= set(Z85):
        return _try(base64.b85decode, s.translate(str.maketrans(Z85, BASE85)))


def _url(t):
    codes = len(re.findall(r"%[0-9a-fA-F]{2}", t))
    if codes >= 2 and codes == t.count("%"):
        return unquote_to_bytes(t)


def _html(t):
    if re.search(r"&(#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z]{2,31});", t):
        out = html.unescape(t)
        return out.encode("utf-8", "replace") if out != t else None


def _unicode(t):
    pattern = r"\\u([0-9a-fA-F]{4})|[Uu]\+([0-9a-fA-F]{4,6})\s?"
    if len(re.findall(pattern, t)) < 2:
        return None
    # Characters past U+FFFF are written as two \\u codes, which UTF-16 puts back together.
    out = _try(lambda: re.sub(pattern, lambda m: chr(int(m[1] or m[2], 16)), t).encode("utf-16-le", "surrogatepass").decode("utf-16-le"))
    return out.encode() if out else None


def _quoted_printable(t):
    codes = len(re.findall(r"=[0-9A-F]{2}|=\r?\n", t))
    if codes >= 2 and codes == t.count("=") and t.isascii():
        return quopri.decodestring(t.encode())


def _morse(t):
    t = t.strip().replace("·", ".").replace("−", "-").replace("–", "-").replace("—", "-")
    if len(t) >= 5 and "." in t and "-" in t and re.fullmatch(r"[.\-\s/|]+", t):
        ws = re.split(r"\s*[/|]\s*|\s{2,}|\n", t)
        return " ".join("".join(MORSE.get(c, "?") for c in w.split()) for w in ws).encode()


def _bacon(t):
    s = "".join(c for c in fold(t) if c.isalnum())
    if len(s) >= 25 and len(s) % 5 == 0 and set(s) == {"A", "B"}:
        v = [int(s[i : i + 5].replace("A", "0").replace("B", "1"), 2) for i in range(0, len(s), 5)]
        table = BACON24 if max(v) < 24 else "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if max(v) < 26:
            return "".join(table[i] for i in v).encode()


def _expand(make, data, whole=False):
    """Decompress no more than LIMIT bytes. None if it is damaged, cut short or too big."""
    try:
        d = make()
        out = d.decompress(data, LIMIT)
        return out if d.eof and not (whole and d.unused_data) else None
    except (zlib.error, OSError, lzma.LZMAError, EOFError, ValueError):
        return None


def _gzip(b):
    return _expand(lambda: zlib.decompressobj(31), b) if b[:3] == b"\x1f\x8b\x08" else None


def _zlib(b):
    return _expand(lambda: zlib.decompressobj(15), b) if len(b) > 6 and b[0] & 15 == 8 and (b[0] << 8 | b[1]) % 31 == 0 else None


def _deflate(b):
    return _expand(lambda: zlib.decompressobj(-15), b, whole=True) if len(b) >= 8 else None


def _bzip2(b):
    return _expand(bz2.BZ2Decompressor, b) if b[:3] == b"BZh" else None


def _xz(b):
    return _expand(lambda: lzma.LZMADecompressor(lzma.FORMAT_XZ, memlimit=1 << 27), b) if b[:6] == b"\xfd7zXZ\0" else None


def _zip(b):
    """A zip holding a single file."""
    if b[:4] != b"PK\3\4":
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            files = [i for i in z.infolist() if not i.is_dir()]
            if len(files) != 1 or files[0].file_size > LIMIT:
                return None
            with z.open(files[0]) as f:
                out = f.read(LIMIT + 1)
            return out if len(out) <= LIMIT else None
    except (zipfile.BadZipFile, zlib.error, lzma.LZMAError, OSError, EOFError, RuntimeError, ValueError):
        return None  # RuntimeError covers a password and unknown compression


class Decoder(NamedTuple):
    name: str
    run: object
    trust: str = "fair"  # "sure": nothing else looks like this. "weak": fits by chance, so it must end in readable text


# Where two endings are equally good, the earlier decoder wins.
TEXT = [Decoder("Morse code", _morse), Decoder("hex dump", _hexdump, "sure"), Decoder("URL escapes", _url, "sure"),
        Decoder("HTML entities", _html, "sure"), Decoder("Unicode escapes", _unicode, "sure"),
        Decoder("quoted-printable", _quoted_printable, "sure"), Decoder("Ascii85", _ascii85_marked, "sure"),
        Decoder("binary", _binary), Decoder("Bacon's cipher", _bacon), Decoder("A1Z26 numbers", _a1z26),
        Decoder("octal character codes", _octal, "weak"), Decoder("decimal character codes", _decimal),
        Decoder("hexadecimal", _hex), Decoder("Base32", _base32), Decoder("Base64", _base64),
        Decoder("Base64", _base64_loose, "weak"), Decoder("Base32", _base32_loose, "weak"),
        Decoder("Base32hex", _base32hex, "weak"), Decoder("Base58", _base58, "weak"), Decoder("Ascii85", _ascii85, "weak"),
        Decoder("Base85", _base85, "weak"), Decoder("Z85", _z85, "weak")]
BYTES = [Decoder("gzip", _gzip, "sure"), Decoder("bzip2", _bzip2, "sure"), Decoder("xz", _xz, "sure"),
         Decoder("zip", _zip, "sure"), Decoder("zlib", _zlib, "sure"), Decoder("deflate", _deflate, "weak")]


def printable(data: bytes):
    """The bytes as text, or None if they are not readable text."""
    try:
        s = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if s and all(c.isprintable() or c in "\n\r\t" for c in s) else None


def reads(text):
    """0 to 1: how much the text looks like one of the languages, from its first few hundred letters."""
    arr = L.letters(text[:1000])[:300]
    if len(arr) < 4 or len(arr) < 0.5 * len("".join(text[:300].split())):
        return 0.0
    best = 0.0
    for lang in L.LANGS:
        f = min(1, max(0, (L.fit(arr, lang) - 0.6) / 0.28))
        if f > best:
            best = max(best, f * min(1, max(0, (L.segment(arr, lang)[1] - 0.45) / 0.25)))
    return best


def _search(data, text, depth, budget):
    """(value, layers) for the best way to go on from here, which may be to stop."""
    found, sure = [], False
    if depth < DEPTH:
        for order, d in enumerate(BYTES if text is None else TEXT):
            if budget[0] <= 0:
                break
            out = d.run(data if text is None else text)
            if not out or out == data:
                continue
            budget[0] -= 1
            shown = printable(out)
            value, rest = _search(out, shown, depth + 1, budget)
            if d.trust == "weak" and (len(out) < 4 or printable(rest[-1][1] if rest else out) is None):
                continue
            sure |= d.trust == "sure"
            found.append((value - 0.1 - 0.001 * order, [(d.name, out)] + rest))
    if text is None:
        here = 0.0 if found else 1.0
    else:
        language = reads(text) if found or depth else 0.0
        # Text that can be decoded further is a step on the way, unless it already makes sense.
        here = 0.0 if found and (sure or language < 0.5) else \
            2 + 0.5 * sum(c.isalpha() or c.isspace() for c in text) / len(text) + 1.5 * language
    best = max(found, key=lambda f: f[0], default=(-1.0, []))
    return best if best[0] > here else (here, [])


def peel(text):
    """Undo nested encodings. Returns [(name, bytes)], outermost first."""
    if not text.strip():
        return []
    return _search(text.encode("utf-8", "replace"), text, 0, [TRIES])[1]
