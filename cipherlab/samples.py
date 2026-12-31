"""Sample ciphertexts: real historical ones, and practice ones encrypted here
from public-domain books so that the answer can be checked."""
import base64
from dataclasses import dataclass
from . import ciphers as C, lang as L

HOLMES = ("To Sherlock Holmes she is always the woman. I have seldom heard him mention her under any other name. "
          "In his eyes she eclipses and predominates the whole of her sex. It was not that he felt any emotion akin "
          "to love for Irene Adler. All emotions, and that one particularly, were abhorrent to his cold, precise "
          "but admirably balanced mind.")
CITIES = ("It was the best of times, it was the worst of times, it was the age of wisdom, it was the age of "
          "foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the season of light, "
          "it was the season of darkness, it was the spring of hope, it was the winter of despair.")
MOBY = ("Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse, "
        "and nothing particular to interest me on shore, I thought I would sail about a little and see the watery "
        "part of the world. It is a way I have of driving off the spleen and regulating the circulation.")
VERNE = ("L'année 1866 fut marquée par un événement bizarre, un phénomène inexpliqué et inexplicable que personne "
         "n'a sans doute oublié. Sans parler des rumeurs qui agitaient les populations des ports et surexcitaient "
         "l'esprit public à l'intérieur des continents, les gens de mer furent particulièrement émus.")
ALICE = ("Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do. "
         "Once or twice she had peeped into the book her sister was reading, but it had no pictures or "
         "conversations in it, and what is the use of a book, thought Alice, without pictures or conversations?")

GOLD_BUG = ("53‡‡†305))6*;4826)4‡.)4‡);806*;48†8¶60))85;;]8*;:‡*8†83(88)5*†;46(;88*96*?;8)*‡(;485);5*†2:*‡(;4956*2(5*"
            "—4)8¶8*;4069285);)6†8)4‡‡;1(‡9;48081;8:8‡1;48†85;4)485†528806*81(‡9;48;(88;4(‡?34;48)4‡;161;:188;‡?;")
K1 = "EMUFPHZLRFAXYUSDJKZLDKRNSHGNFIVJYQTQUXQBQVYUVLLTREVJYQTMKYRDMFD"
K2 = """VFPJUDEEHZWETZYVGWHKKQETGFQJNCE
GGWHKK?DQMCPFQZDQMMIAGPFXHQRLG
TIMVMZJANQLVKQEDAGDVFRPJUNGEUNA
QZGZLECGYUXUEENJTBJLBQCRTBJDFHRR
YIZETKZEMVDUFKSJHKFWHKUWQLSZFTI
HHDDDUVH?DWKBFUFPWNTDFIYCUQZERE
EVLDKFEZMOQQJLTTUGSYQPFEUNLAVIDX
FLGGTEZ?FKZBSFDQVGOGIPUFXHHDRKF
FHQNTGPUAECNUVPDJMQCLQUMUNEDFQ
ELZZVRRGKFFVOEEXBDMVPNFQXEZLGRE
DNQFMPNZGLFLPMRJQYALMGNUVPDXVKP
DQUMEBEDMHDAFMJGZNUPLGEWJLLAETG"""
K3 = """ENDYAHROHNLSRHEOCPTEOIBIDYSHNAIA
CHTNREYULDSLLSLLNOHSNOSMRWXMNE
TPRNGATIHNRARPESLNNELEBLPIIACAE
WMTWNDITEENRAHCTENEUDRETNHAEOE
TFOLSEDTIWENHAEIOYTEYQHEENCTAYCR
EIFTBRSPAMHHEWENATAMATEGYEERLB
TEEFOASFIOTUETUAEOTOARMAEERTNRTI
BSEDDNIAAHTTMSTEWPIEROAGRIEWFEB
AECTDDHILCEIHSITEGOEAOSDDRYDLORIT
RKLMLEHAGTDHARDPNEOHMGFMFEUHE
ECDMRIPFEIMEHNLSSTTRTVDOHW?"""
K4 = "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"

# Sent by coastwatcher Reginald Evans after PT-109, John F. Kennedy's boat, was sunk.
PT109 = """KXJEY UREBE ZWEHE WRYTU HEYFS KREHE GOYFI WTTTU OLKSY CAJPO
BOTEI ZONTX BYBNT GONEY CUZWR GDSON SXBOU YWRHE BAAHY USEDQ"""

# The Zodiac Killer's first cipher, in the usual keyboard stand-ins for his hand-drawn symbols.
Z408 = r"""
9%P/Z/UB%kOR=pX=B
WV+eGYF69HP@K!qYe
MJY^UIk7qTtNQYD5)
S(/9#BPORAU%fRlqE
k^LMZJdr\pFHVWe8Y
@+qGD9KI)6qX85zS(
RNtIYElO8qGBTQS#B
Ld/P#B@XqEHMU^RRk
cZKqpI)Wq!85LMr9#
BPDR+j=6\N(eEUHkF
ZcpOVWI5+tL)l^R6H
I9DR_TYr\de/@XJQA
P5M8RUt%L)NVEKH=G
rI!Jk598LMlNA)Z(P
zUpkA9#BVW\+VTtOP
^=SrlfUe67DzG%%IM
Nk)ScE/9%%ZfAP#BV
peXqWq_F#8c+@9A9B
%OT5RUc+_dYq_^SqW
VZeGYKE_TYA9%#Lt_
H!FBX9zXADd\7L!=q
_ed##6e5PORXQF%Gc
Z@JTtq_8JI+rBPQW6
VEXr9WI6qEHM)=UIk
""".strip()


@dataclass
class Sample:
    id: str
    title: str
    text: str
    note: str
    answer: str | None = None  # start of the plaintext, letters only
    alphabet: str = ""
    cribs: str = ""  # known plaintext, as position:LETTERS


def _build():
    mono = "QWERTYUIOPASDFGHJKLZXCVBNM"
    layered = base64.b64encode(base64.b64encode(C.caesar(MOBY[:104], 13).encode()).hex().encode()).decode()
    return [
        Sample("caesar", "Practice 1: a gentle start", C.caesar(ALICE[:105], 7), "Only 25 possible keys.", "ALICEWASBEGINNING"),
        Sample("mono", "Practice 2: which letter is E?", C.substitute(HOLMES, mono),
               "More possible keys than a computer could ever try one by one.", "TOSHERLOCKHOLMES"),
        Sample("french", "Practice 3: not in English", C.substitute(VERNE, "PHQGIUMEAYLNOFDXJKRCVSTZWB"),
               "Same trick as Practice 2, different language.", "LANNEEFUTMARQUEE"),
        Sample("vigenere", "Practice 4: flattened letters", C.vigenere(CITIES, "LANTERN"),
               "The letter counts look bland. Check the key-length chart.", "ITWASTHEBESTOFTIMES"),
        Sample("rail", "Practice 5: zigzag", C.rail_fence(ALICE, 5), "The letter counts look perfectly normal. Suspicious.",
               "ALICEWASBEGINNING"),
        Sample("columnar", "Practice 6: shuffled columns", C.columnar(MOBY, "HARPOON"),
               "Every letter is itself, just not where it should be.", "CALLMEISHMAEL"),
        Sample("layers", "Practice 7: an onion", layered, "Takes several steps. Use 'Next layer' on a result to continue.", None),
        Sample("xor", "Practice 8: bytes, not letters", C.xor(HOLMES.encode(), b"\x13kEy").hex(),
               "The simplest cipher built on computer operations.", "TOSHERLOCKHOLMES"),
        Sample("homophonic", "Practice 9: too many symbols", C.homophonic(HOLMES + ALICE, C.number_table(L.UNI["en"])),
               "Common letters take turns between several numbers, so nothing stands out.", "TOSHERLOCKHOLMES"),
        Sample("playfair", "Practice 10: letters in pairs", C.playfair(MOBY, "MONARCHY"),
               "Letters are replaced two at a time, so counting single letters says little.", "CALLMEISHMAEL"),
        Sample("bifid", "Practice 11: halves of letters", C.bifid(ALICE, C.playfair_square("WHITE RABBIT"), 7),
               "Each letter is split into a row and a column of a 5×5 square, and the halves are mixed with their "
               "neighbours'. Delastelle, 1895.", "ALICEWASBEGINNING"),
        Sample("foursquare", "Practice 12: four squares", C.four_square(HOLMES, C.playfair_square("BAKER STREET"),
               C.playfair_square("MORIARTY")),
               "Letters are replaced two at a time, using two keyed squares. Delastelle again.", "TOSHERLOCKHOLMES"),
        Sample("nihilist", "Practice 13: only numbers", C.nihilist(CITIES, C.playfair_square("DOSTOEVSKY"), "NIGHT"),
               "Square numbers plus a key's, added. The Russian Nihilists' cipher of the 1880s.", "ITWASTHEBESTOFTIMES"),
        Sample("adfgvx", "Practice 14: six letters", C.adfgvx(MOBY, C.adfgvx_square("PAINVIN"), "SPRING"),
               "The German army's field cipher of 1918, broken that June by Georges Painvin.", "CALLMEISHMAEL"),
        Sample("z340", "Practice 15: the Zodiac's 340", C.z340(HOLMES, C.zodiac_table(L.UNI["en"]), 12, seed=3),
               "The killer's second cipher was a homophonic substitution plus a diagonal transposition, "
               "solved in 2020. Cipherlab's version simplifies it: each letter hides among pairs of his "
               "symbols instead of single ones, and the pairs are read off in one plain diagonal "
               "reading of a 12-column grid. "
               "Two layers at once used to be too much for the attacks here, but the z340 attack tries "
               "every grid width, undoes the diagonals, and attacks the homophonic layer. The passage is "
               "the same one as Practice 2.", "TOSHERLOCKHOLMES"),
        Sample("goldbug", "Poe, The Gold-Bug (1843)", GOLD_BUG, "The cryptogram that made codebreaking popular.",
               "AGOODGLASSINTHEBISHOPS"),
        Sample("k1", "Kryptos K1, CIA headquarters (1990)", K1,
               "Vigenère over a scrambled alphabet. The alphabet hint is filled in for you.", "BETWEENSUBTLESHADING", "KRYPTOS"),
        Sample("k2", "Kryptos K2, the buried message", K2,
               "Same method and alphabet as K1, with a different keyword. Spelling slips are the sculptor's.",
               "ITWASTOTALLYINVISIBLE", "KRYPTOS"),
        Sample("k3", "Kryptos K3, the opened tomb", K3,
               "No letters are changed here, only moved. The text is based on Howard Carter's account of Tutankhamun's tomb.",
               "SLOWLYDESPARATLYSLOWLY"),
        Sample("k4", "Kryptos K4 (no published solution)", K4,
               "Unsolved. Sanborn's four clues are filled in as known plaintext. The plaintext was found in his papers in "
               "2025 and sold at auction, but it and the method are unpublished. See the Kryptos tab.",
               alphabet="KRYPTOS", cribs="22:EASTNORTHEAST 64:BERLINCLOCK"),
        Sample("pt109", "PT-109 rescue message (1943)", PT109,
               "Real wartime Playfair, about John F. Kennedy's sunken boat. Short, so it takes the solver several attempts.", "PTBOATONEOWENINE"),
        Sample("z408", "Zodiac 408 (1969)", Z408,
               "A real killer's letter, so the plaintext is grim. Solved in days by a schoolteacher couple. "
               "The misspellings and the gibberish at the end are his.", "ILIKEKILLINGPEOPLEBECAUSE"),
    ]


SAMPLES = _build()
BY_ID = {s.id: s for s in SAMPLES}
