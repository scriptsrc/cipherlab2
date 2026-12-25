"""Encodings are not ciphers: no key, just a different way of writing bytes."""
import base64, binascii, re
from .lang import fold

MORSE = dict(zip(
    ".- -... -.-. -.. . ..-. --. .... .. .--- -.- .-.. -- -. --- .--. --.- .-. ... - ..- ...- .-- -..- -.-- --.. "
    "----- .---- ..--- ...-- ....- ..... -.... --... ---.. ----.".split(),
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"))
BACON24 = "ABCDEFGHIKLMNOPQRSTUWXYZ"


def _hex(t):
    s = re.sub(r"0x|[\s:,]", "", t)
    if len(s) >= 8 and len(s) % 2 == 0 and re.fullmatch(r"[0-9a-fA-F]+", s):
        return bytes.fromhex(s)


def _binary(t):
    s = re.sub(r"\s", "", t)
    if len(s) >= 16 and len(s) % 8 == 0 and set(s) == {"0", "1"}:
        return bytes(int(s[i : i + 8], 2) for i in range(0, len(s), 8))


def _decimal(t):
    n = re.findall(r"\d+", t)
    if len(n) >= 4 and re.fullmatch(r"[\d\s,]+", t.strip()) and all(32 <= int(x) < 256 for x in n):
        return bytes(map(int, n))


def _a1z26(t):
    n = re.findall(r"\d+", t)
    if len(n) >= 4 and re.fullmatch(r"[\d\s,./|-]+", t.strip()) and all(1 <= int(x) <= 26 for x in n):
        words = re.split(r"\s*[/|]\s*|\s{2,}", t.strip())
        if len(words) == 1 and re.search(r"\d-\d", t):  # 8-9 20-8-5-18-5
            words = t.split()
        return " ".join("".join(chr(64 + int(x)) for x in re.findall(r"\d+", w)) for w in words).encode()


def _base32(t):
    s = re.sub(r"\s", "", t)
    if len(s) >= 16 and len(s) % 8 == 0 and re.fullmatch(r"[A-Z2-7]+=*", s) and re.search(r"[2-7=]", s):
        try:
            return base64.b32decode(s)
        except binascii.Error:
            return None


def _base64(t):
    s = re.sub(r"\s", "", t).replace("-", "+").replace("_", "/")
    mixed = re.search(r"[a-z]", s) and re.search(r"[A-Z]", s) and re.search(r"[0-9+/=]", s)
    if len(s) >= 8 and len(s) % 4 == 0 and mixed and re.fullmatch(r"[A-Za-z0-9+/]+={0,2}", s):
        try:
            return base64.b64decode(s, validate=True)
        except binascii.Error:
            return None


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


DECODERS = [("Morse code", _morse), ("binary", _binary), ("Bacon's cipher", _bacon), ("A1Z26 numbers", _a1z26),
            ("decimal character codes", _decimal), ("hexadecimal", _hex), ("Base32", _base32), ("Base64", _base64)]


def decode_once(text):
    """(name, bytes) for the first encoding that matches, else None."""
    for name, f in DECODERS:
        out = f(text)
        if out:
            return name, out
    return None


def printable(data: bytes):
    """The bytes as text, or None if they are not readable text."""
    try:
        s = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return s if s and all(c.isprintable() or c in "\n\r\t" for c in s) else None


def peel(text, limit=6):
    """Undo nested encodings. Returns [(name, bytes)], outermost first."""
    layers = []
    while len(layers) < limit:
        hit = decode_once(text)
        if not hit:
            break
        layers.append(hit)
        text = printable(hit[1])
        if text is None:
            break
    return layers
