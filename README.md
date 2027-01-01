# Cipherlab

Paste in a ciphertext. Cipherlab measures it, explains what the numbers suggest, and runs the likely attacks in parallel.
It is for learning about classical ciphers. It cannot break modern encryption.

## Run it

    .venv/bin/python -m cipherlab          # in the terminal
    .venv/bin/python -m cipherlab --web    # in a browser, at http://localhost:8017

    .venv/bin/python -m cipherlab --k4     # print the Kryptos K4 clue sheet and exit

The first run takes a few extra seconds while the solvers are compiled.
On a new machine, create the environment first: `uv venv --python 3.13 && uv pip install -e .`

The web server listens on localhost only and has no login. Don't expose it to a network.

## Tests

    .venv/bin/python -m pytest           # the quick tier, about 4 minutes
    .venv/bin/python -m pytest --slow    # everything, about 30 minutes

Tests that take 5 seconds or more are marked `@pytest.mark.slow` (for a parametrized test, only its slow cases), and
run only with `--slow`. Run them before merging a change to the solvers or the hunt. Mark a new test slow if it takes
5 seconds or more; `--durations=20` lists the slowest.

## What it can crack

Caesar, Atbash, affine, simple substitution (including invented symbols), homophonic substitution (several symbols per letter,
like the Zodiac Killer's 408 cipher; needs roughly 250 symbols of text), Vigenère and Beaufort (with a keyed alphabet if
you know the keyword), Playfair (reliably from about 150 letters,
shorter if the keyword is a dictionary word), Delastelle's Bifid, Trifid, Four-square and Two-square (see below), Nihilist substitution, ADFGX and ADFGVX, columnar transposition, turned grids (as in Kryptos K3), rail fence, single-byte and repeating-key XOR, and nested encodings (see below). Languages: English, French, German, Spanish, Italian.

### Encodings

Hex (and hex dumps), binary, octal, decimal, Base32, Base58, Base64, Base85, Morse, Bacon, A1Z26, URL and Unicode escapes,
HTML entities, quoted-printable, and gzip, zlib, deflate, bzip2, xz and single-file zip data inside any of them. Several
can fit the same text, so every one that fits is tried, up to 6 layers deep, and the chain that ends in the most readable
text wins. Compressed data that would expand past 1 MB is left alone.

## Delastelle's square ciphers

Félix Delastelle's ciphers from the 1890s and 1900s, from the [ACA's list of cipher types](https://www.cryptogram.org/resource-area/cipher-types/):

- **Bifid:** each letter becomes a row and a column of a 5×5 square; within each block of letters (the period) the
  rows are written out, then the columns, and the numbers are read back in pairs. Cracked from about 120 letters.
- **Trifid:** the same in three dimensions, with a 3×3×3 cube of 27 symbols, so the ciphertext shows a 27th symbol, `+`.
  Needs about 250 letters and up to a minute.
- **Four-square:** letters are replaced two at a time. Each plain letter is found in a plain square, and the cipher
  letters are at the other corners of their rectangle, in two keyed squares. Needs about 250 letters.
- **Two-square:** the same with two keyed squares, one above the other or side by side; both are tried. Needs about 250 letters.

None needs the keyword: each attack starts from random squares and swaps cells while the text reads better. Bifid and
Trifid also need the period, which is found by a short attack at every period from 2 to 20. The squares have 25 cells,
so their ciphertext has no J, which is how the analysis spots them. If you know the keyword, enter it in the alphabet
box (for Four-square and Two-square, two keywords separated by a comma).

## Nihilist and ADFGVX

- **Nihilist substitution:** each letter becomes its row and column in a 5×5 square, as a number from 11 to 55, and
  a repeating key's numbers are added (37 106 62…). Within each key position rows and columns can only vary by 4,
  which gives away the key length and nearly all of the key, leaving a simple substitution. Cracked from about 80
  numbers, in a second.
- **ADFGX and ADFGVX:** each letter (and, in ADFGVX, digit) becomes two of the letters A D F G V X, its row and column
  in a 5×5 or 6×6 square, and the result goes through a columnar transposition. The attack tries every number of
  columns up to 20, putting them in the order that makes the letter pairs repeat most, then solves the square as a
  simple substitution. About 150 letters of plaintext (300 of ciphertext), in seconds. With an even number of columns
  beyond 12 it may fail.

## Known plaintext and Kryptos K4

If you know some of the plaintext, enter it as `position:LETTERS` (for example `64:BERLIN 70:CLOCK`, counting from 1).
Cipherlab then says what those letters prove on their own: whether transposition alone is possible, where letters
encrypt to themselves, and which repeating-key lengths are ruled out for Vigenère and Beaufort. Every result is checked
against them, and an answer that misses any known letter can't be marked solved. A keyword attack tries every dictionary
word as a repeating key, from every starting letter, judged only on the known letters.

The K4 sample comes with Sanborn's four published clues filled in (EASTNORTHEAST at 22–34, BERLINCLOCK at 64–74).
The Kryptos tab lists every clue with its date and source, labelled as a clue, a hint or context, plus the solved
sections. K4 is still unsolved: its plaintext was found in 2025 but hasn't been published.

### The K4 tracker

    .venv/bin/python -m cipherlab --tracker            # what to try next, then everything tried
    .venv/bin/python -m cipherlab --tracker autokey    # only entries that mention a word

The record is `cipherlab/data/k4-tracker.toml`. Each search has its scope, result, source and a verdict: **ruled out**
(every key in the scope was tested), **no match** (partial, or could miss an answer), **can't tell** (too many keys fit
by luck) or **not recorded**. Ideas are ranked by promise × clarity ÷ effort, which are judgement calls. After a run,
add or update its entry; the notes at the top of the file explain the fields, and mistakes are reported when it loads.

Runs on the cluster (see below) are logged on the coordinator in `cluster/runs.jsonl`, outside git, so no commit is
needed when a job finishes. `--tracker` lists finished runs that no entry names yet as **awaiting review**;
`--draft RUN` prints an entry to check and paste in, with `runs = ["RUN"]` linking the two. Use `--runs FILE` if the
coordinator's folder is elsewhere. Planted tests aren't listed: they check a search, not K4.

### Quagmire and Hill ciphers

    .venv/bin/python -m cipherlab --quagmire --hill

The Quagmire search treats K4 as a Vigenère with keyword-mixed alphabets. K1 and K2 used KRYPTOS on both sides (Quagmire III); this tries every one of the 736,000 keywords on the plain side only (I), the cipher side only (II), both sides (III), and against KRYPTOS, PALIMPSEST or ABSCISSA on the other side (IV), Vigenère- and Beaufort-style, at every key length the cribs can test. About 10 seconds. The Hill search tries every 2×2, 3×3 and 4×4 matrix, in both alphabets, both directions and every block offset, in about a second. Both run in the hunt, the crib checks and the app's known-plaintext attack.

### Keys that change as they go

    .venv/bin/python -m cipherlab --keystreams

Three kinds of key that don't repeat the way the repeating-key searches assume, each tested exactly against the cribs:

- **Progressive keys:** a repeating key that moves on by a fixed step each time it repeats, at every testable length, step and starting point, in both alphabets. Under a second.
- **Number keys (Gronsfeld, Gromark):** key values are digits 0–9 added within a mixed alphabet. Whatever rule makes the digits, every crib key value must then be a digit, so every alphabet pair from the keyword lists (and Gromark's column-mixed alphabets for the Kryptos and theme words) is tested at once. Luck is counted over distinct key-value patterns, since many keyword alphabets give the same ones. Gromark-style rules (k[i] = k[i−a] + k[i−b] mod 10, seeds up to 6 digits) then run on any pair that passes. About a minute.
- **Seed-grown keys:** k[i] = k[i−a] + k[i−b] mod 26 from every seed of up to 5 letters, in both alphabets. About 20 seconds.

The hunt runs all three; the crib checks rerun the progressive keys.

### Chaocipher

    .venv/bin/python -m cipherlab --chaocipher                                  # keyword alphabets only, minutes
    .venv/bin/python -m cipherlab --hunt --chaocipher --hours 10 --out hunt-chao  # then a guided search all night

Byrne's Chaocipher permutes both alphabets after every letter, so its key never repeats in a pattern. The key is the pair of starting alphabets. The exact search tries every word's keyword alphabet with itself, and each priority word (the alphabet in order, the Kryptos words, the Berlin Wall and Moscow keywords) against every word, both ways round: about 175 million pairs. In the hunt, a guided search (simulated annealing over any two alphabets) then runs until time is up. It bends both alphabets towards the cribs, so its crib count alone proves nothing (90 seconds on K4 reaches 17 of 24 with gibberish elsewhere); only an answer that also reads as English counts. Finished priority words are listed in `chaocipher-done.txt`, so rerunning resumes.

### Keyword columnar

    .venv/bin/python -m cipherlab --keyword-columns

Every word in the keyword lists as a column key at its own width (4 to 48 columns), in standard columnar and Myszkowski form (columns under a repeated letter read together, row by row), written in rows or in columns, then a repeating key before or after, in all three families and both alphabets. Past 13 columns, a random search over column orders always finds luck matches; a keyword is one guess, so a word that fits every known letter would stand out. Words giving the same arrangement are tried once. It takes minutes; the hunt runs it too.

### Double columnar (overnight)

    .venv/bin/python -m cipherlab --hunt --double --hours 10 --out hunt-double

Two keyword column orders in a row, then a repeating key: the classic Cold War hand cipher. After the quick searches, it pairs the 10,000 commonest words with each other (about an hour), then tries first keys in priority order (Kryptos words, theme words, then the commonest words) against every arrangement from the whole list as the second key, until time runs out. Each first key against the whole list takes about 15 seconds. Progress shows in the Hunt tab; finished first keys are listed in `double-done.txt`, so rerunning the same command resumes.

### Transposition with autokey or a Quagmire (overnight)

    .venv/bin/python -m cipherlab --hunt --mixed --hours 10 --out hunt-mixed

The transposition searches above pair moving letters only with a plain repeating key. This one combines every keyword arrangement (all 1.77 million: standard and Myszkowski, written in rows or columns) with stronger substitutions, before or after moving the letters:

* autokey, with plaintext or ciphertext feeding the key, in all three families, primers of 1 to 26 letters, in the ordinary and KRYPTOS alphabets. Every arrangement takes about 16 seconds in all;
* a Quagmire with keyword alphabets (I, II, III, and IV against KRYPTOS), with a repeating key of every testable length. Each keyword takes about 17 seconds against every arrangement, so they go in priority order (Kryptos words, theme words, then the commonest words) until time is up.

Progress shows in the Hunt tab, and finished keywords are listed in `mixed-done.txt`, so rerunning resumes. Without `--hunt`, `--mixed` runs autokey and the Kryptos and theme words in a few minutes.

    .venv/bin/python -m cipherlab --mixed --every-word --out hunt-column-words

This tries all 737,000 keywords as the Quagmire alphabet over every keyword arrangement, looking only for keys that fit every known letter. It takes about 45 minutes on 8 cores and 1 GB or more of memory. Expect about 150 full matches by luck on K4: they are listed with the best-reading first, and only one that reads as English matters. With `--out`, rerunning resumes.

### K3's turned grids with autokey or a Quagmire

    .venv/bin/python -m cipherlab --grid-mixed

The same autokey and Quagmire tests, over K3's kind of transposition instead of keyword columns: every turned grid the hunt knows (one or two turns, rows of 2 to 48, either direction) and every rail fence, each also undone the other way. That is 22,188 arrangements, so autokey takes under a second and the Kryptos and theme words as Quagmire alphabets take under a minute. The hunt runs it in its quick phase.

    .venv/bin/python -m cipherlab --grid-mixed --every-word --out hunt-grid-words

This tries all 737,000 keywords as the Quagmire alphabet over the same arrangements. It looks only for keys that fit every known letter and drops a key at its first wrong one, so it takes about 6 minutes on 8 cores, but it doesn't report near misses. Words that give the same alphabet are tried once. With `--out`, rerunning resumes.

### Text as the key

    .venv/bin/python -m cipherlab --phrase-keys                    # the Kryptos texts and World Clock names
    .venv/bin/python -m cipherlab --phrase-keys --texts my-books/  # and your own .txt files

Repeating keys of 27 to 29 letters are the only lengths up to 48 that K4's clues can't test, so this tries every stretch of that length in a set of texts. It also asks a wider question. If K4 were one layer keyed by text, the clues would reveal 13 and then 11 letters of that text in a row. They read like random letters in every family and both alphabets, so no ordinary text is the key on its own, from any book.

### Text as the key, with the letters moved

    .venv/bin/python -m cipherlab --moved-key --texts my-books/           # K3's turned grids and rail fences
    .venv/bin/python -m cipherlab --moved-key columns --texts my-books/   # every keyword columnar arrangement

The test above reads the key letters beside the clues, which only works if no letters were moved. With a transposition as well, those key letters are scattered, so this tries the texts themselves: each text, forwards and backwards, from every starting letter, as a running key before or after moving the letters, for every turned grid and rail fence (or every keyword columnar arrangement), 3 families and 2 alphabets. A running key fixes every letter, so any match decrypts in full. A key may get up to 7 of the 24 known letters wrong, in case of typos in a scanned book: 17 of 24 is still far beyond luck. Each text is held as one bitset per letter, so 64 starting letters are tested at once. The grids take about a minute over the Carter books, and the keyword columns about an hour.

### Statistics screen between layers

    .venv/bin/python -m cipherlab --screen

The crib tests only recognise second layers someone wrote a check for. The screen asks a looser question of every keyword arrangement, assuming the letters were moved last: undo the move, and does the text in between look like a simpler cipher's output? A transposition never changes letter counts, so it measures two statistics that depend on position: a period signal (each column of some period looking like one alphabet, the mark of a repeating key) and a pair signal (letter pairs repeating more than chance, the mark of a simple substitution of English). Luck is judged by running the same statistics on four random reorderings of K4's letters for every arrangement, so "expected by luck" is a plain count. The top candidates also show their best crib score, so the two kinds of evidence can be compared. It takes about a minute, and `--hunt --mixed` runs it first and writes `screen.txt`. With only 97 letters the signals are weak: on K4 nothing stands out from luck, and the strongest period signal (AUTOTELISM, period 10) fits only 10–11 of the 24 known letters at that key length.

### SOE poem code

    .venv/bin/python -m cipherlab --poem-code 5 --any-order --out poem-5-any

The WWII SOE poem code: the agent picks five words from a memorized poem, numbers their letters alphabetically to make a column key, and does a columnar transposition twice with that key. Here the "poems" are K1, K2 and K3 as carved and the sculpture's Morse text. The search tries every choice of words (in poem order, or in any order with `--any-order`), using the key once or twice, written in rows or columns, then a repeating key in every family and both alphabets. `--poem-code 4,6` tries 4- and 6-word keys. With `--out`, finished parts are listed in `poem-done.txt`, so rerunning resumes. On K4, 4, 5 and 6 words in poem order and 4 and 5 words in any order (3.6 billion keys in all) give nothing beyond luck.

### Crib checks

    .venv/bin/python -m cipherlab --crib-checks

In case a clue is wrong: Sanborn made spelling mistakes in K1–K3, and K2's ciphertext was missing a letter. This reruns the fast exact searches (dictionary words, autokey, running keys, Berlin clock lamps, turned grids and rail fences, theme words, the World Clock) with 35 crib sets: each crib alone, each crib shifted one or two places, and each of the 24 known letters left out in turn. A full match with one letter left out is a near miss with that letter wrong. 'Expected by luck' is multiplied by the number of crib sets tried, so a hit here is still judged fairly. It takes about 10 minutes; the hunt runs it too.

### The keyword lists

`cipherlab/data/keywords.txt.gz` holds 297,000 words from word-frequency data, used by every keyword attack. The known-plaintext searches also read `keywords_extra.txt.gz`: 440,000 rarer words, names and phrases run together (up to 48 letters) from Grady Ward's public-domain Moby word lists, plus a few rare words near Kryptos's themes (ANALEMMA, GNOMON, LOXODROME…). Rebuild it with `python tools/build_extra_keywords.py FOLDER`, where FOLDER holds Moby's single, compound, crosswd, names and places files from Project Gutenberg ebook #3201.

### Berlin Wall and Moscow keywords

    .venv/bin/python -m cipherlab --themes

Tries 87 words and phrases from K4's stated theme (the fall of the Berlin Wall in 1989) and from Moscow, which lies east-northeast of the clock: CHECKPOINTCHARLIE, IRONCURTAIN, GLASNOST, MOSCOWRULES and the like, in English, German and Russian forms. Each is tried as a repeating key, as the keyword of a mixed alphabet, and as the keyword of a columnar transposition followed by a repeating key. Long keywords matter most there: a random search over 13 or more columns can't tell an answer from luck, but a named keyword is one guess. Edit the list in `cipherlab/themes.py`. The hunt and the app's known-plaintext attack include it.

### The World Clock

Sanborn's 2025 letter says BERLINCLOCK means the World Clock at Alexanderplatz: a drum of 24 faces, one per time
zone, engraved with city names. The names were read from photos: `world-clock-cities.txt` is today's clock, and
`world-clock-cities-1990.txt` is the clock around 1990, when K4 was made (three faces are unreadable, and it mixes
photos from several years). Each has one line per face, and can take an `ENE:` line naming the face that points
east-northeast.

    .venv/bin/python -m cipherlab --world-clock world-clock-cities-1990.txt

It tests the names read round the drum as a running key (from every letter, from each face, and from the
east-northeast face), each name as a repeating key and as an alphabet keyword, and 24 columns, one per face, read
from each face in turn. Any key that repeats every 24 letters, one letter per face, is already ruled out. Add
`--world-clock FILE` to `--hunt` to include these in a long run.

### Long searches

    .venv/bin/python -m cipherlab --hunt --hours 6            # uses every core but one
    .venv/bin/python -m cipherlab --hunt --texts my-books/    # also try .txt files as running keys
    .venv/bin/python -m cipherlab --hunt --narrowest 13 --widest 13 --hours 24 --out hunt-13   # every 13-column order

The hunt tests cipher models against K4's clues exactly: for each model it works out the most clue letters any key
could get right, so a model that falls short is ruled out completely. It covers autokey (any primer length), running
keys (the Kryptos texts and your own), keys read off the Berlin clock, turned grids and rail fences followed by a
repeating key, every columnar order up to `--widest` columns (12 by default, both directions, with the key applied
before or after), then random restarts over 13 to 24 columns until time runs out. Results go to
`hunt-results/summary.txt`, rewritten as it goes. A full match is only interesting if its "expected by luck" figure
is well below 1: past about 15 columns, 24 known letters can't single out one arrangement.

Each finished part of the every-order search is listed in `parts-done.txt` in the output folder. Run the same command
again after an interruption and it skips those parts. The 13-column search takes most of a day on 10 cores.

To follow a hunt, open the app's **Hunt** tab (tab 5). It finds output folders in the current directory and shows,
every 2 seconds: whether the run is still going, any full match luck can't explain, each width of the every-order
search with progress inside the parts still running, a rough time left, and the best result in each space.

### Sharing a search among computers

On one computer, the coordinator keeps a queue of jobs and writes their output. On every other Mac or Windows PC
on the same network, a worker takes parts of the jobs and sends back the results:

    .venv/bin/python -m cipherlab --coordinate                    # one computer; works on parts too unless --workers 0
    .venv/bin/python -m cipherlab --worker                        # each other computer, until Ctrl-C

    .venv/bin/python -m cipherlab --submit columnar-every-order --narrowest 14 --widest 14
    .venv/bin/python -m cipherlab --submit turning-grille --shortest 1 --longest 10
    .venv/bin/python -m cipherlab --submit same-alphabet-columns --shortest 1 --longest 11
    .venv/bin/python -m cipherlab --submit quick                  # the hunt's quick searches, one part each
    .venv/bin/python -m cipherlab --jobs                          # or watch them in the Hunt tab
    .venv/bin/python -m cipherlab --cancel 3

Workers find the coordinator by its broadcast on UDP port 8018 and talk to it on TCP port 8019. If the network blocks
broadcasts, give the address: `--worker 192.168.1.20:8019`, and `--coordinator 192.168.1.20:8019` for `--submit`,
`--jobs` and `--cancel` from another computer. The first time each computer runs it, macOS or Windows asks whether to
let Python accept connections: allow it on private networks only.

Each job gets a folder in `cluster/` with the same files as a hunt, so the Hunt tab shows it, with the computers
working on it. A part whose worker stops reporting for 2 minutes is given to another, so a computer can be switched
off at any time. A part that crashes is tried 3 times, then left out: the job ends as **failed**, with the error in its
`summary.txt`, and its tracker draft says it is incomplete. Stop the coordinator and start it again with the same `--out` to carry on: finished parts are kept.
Every finished job is added to `cluster/runs.jsonl` for the tracker. Jobs can also be submitted by a script, such as
the AI harness, with a signed `POST /jobs` (see `cluster.request`).

To check that a search finds an answer before trusting its K4 result, give it a ciphertext with a planted answer:
`--submit columnar-every-order --narrowest 6 --widest 6 --text CIPHERTEXT --cribs "22:EASTNORTHEAST 64:BERLINCLOCK"`.

`turning-grille` tries every 10x10 turning grille with a repeating key. There are 4^25 hole patterns, so `grille.py`
builds them cell by cell and drops each as soon as two known letters disagree about the key. Longer keys take longer:
they are dropped later. From about 13 letters, wrong grilles start to fit K4's clues by luck, so read a match's text.

`same-alphabet-columns` is K1 and K2's method, one scrambled alphabet on both sides with a repeating key, but with any
alphabet at all and the letters also moved by any of 1.77 million keyword column arrangements. The clues rule out most
settings, and `samealphabet.py` lists every alphabet that fits the rest. Many fit by luck, so `summary.txt` shows the
best-reading text for each key length: 1 reads like English, 0 like random letters. Each worker needs a minute or two to
build the arrangements before its first part. Keys up to 10 letters take about 23 thread-hours, 11 letters about 100
more and 12 about 600 more. With 12, about 6% of the settings fit too many alphabets to list, and the job says so.

**Setting it up safely.** The coordinator makes a random token in `~/.cipherlab/cluster-token` when it first starts.
Copy that file to the same place on each worker (`%USERPROFILE%\.cipherlab\cluster-token` on Windows), by USB or
another private route, and keep it private. Every request and reply is signed with it, and requests without it are
refused. Workers only run parts of the searches built into cipherlab, never commands sent over the network. All the
computers need the same commit of cipherlab (`git pull` on each); a worker on other code says so and stops. Their
clocks must agree within 10 minutes. It is made for a home or office network: don't forward its ports to the internet.

Hill, double transposition and Enigma are not covered. Ciphers that combine homophones with transposition are not searched by the
hunt either; the Zodiac's 340 (a homophonic substitution plus a diagonal transposition, solved in 2020) is cracked by the app in
Cipherlab's simplified form: symbol pairs instead of single symbols, read off in one plain diagonal reading (Practice 15).

### Updating

    .venv/bin/python -m cipherlab --update          # move this copy to the latest main, and reinstall if needed
    .venv/bin/python -m cipherlab --update check    # only say what is new

The Hunt tab's **Check for updates** button does the same. To keep a whole cluster on the same code, start every
computer with `--auto-update`:

    .venv/bin/python -m cipherlab --coordinate --auto-update
    .venv/bin/python -m cipherlab --worker --auto-update

Then only the coordinator's computer needs updating (`--update`, in another terminal). The coordinator restarts by
itself, and each worker finishes its parts (for up to 15 minutes), moves to the coordinator's commit and starts again.
Updates only ever go forward to commits on GitHub's main branch. A copy with edited files, its own commits or another
branch checked out is left alone, and says so. Anything merged to main will run on those computers unasked, so leave
`--auto-update` off if others can merge there.

## How it is laid out

- `analysis.py` measures the text and ranks suggestions, with reasons
- `solvers.py` holds the attacks: one generator per cipher. Add one here and list it in `SOLVERS`
- `delastelle.py` holds the Bifid, Trifid, Four-square and Two-square attacks, added to `SOLVERS`
- `polybius.py` holds the Nihilist and ADFGVX attacks, added to `SOLVERS`
- `kernels.py` holds the hot loops, compiled by numba, which release Python's lock so threads use every core
- `encodings.py` undoes encodings: add a decoder to `TEXT` or `BYTES`
- `lang.py` scores how much letters look like a language
- `cribs.py` works out what known plaintext proves; `kryptos.py` holds the Kryptos clues, with sources
- `hunt.py` holds the exact searches against known plaintext, and the long run
- `tracker.py` prints the K4 tracker, `data/k4-tracker.toml`
- `sweep.py` tries every keyword as a Quagmire alphabet, for full matches only
- `textkey.py` tests whether the key could be a piece of text
- `movedkey.py` tries texts as running keys combined with a transposition
- `huntview.py` reads a hunt's output folder for the Hunt tab
- `grille.py` searches turning grilles combined with a repeating key
- `samealphabet.py` searches any one scrambled alphabet on both sides, with a repeating key and keyword columns
- `cluster.py` shares searches among computers: the coordinator, workers, and the searches they can run
- `update.py` updates this copy from GitHub's main branch and restarts it
- `worldclock.py` holds the World Clock searches
- `samples.py` holds the sample ciphertexts
- `app.py` is the Textual interface
- `tools/build_models.py` rebuilds the language data (needs `wordfreq`)

"Trust" is a heuristic, not a probability. It combines how natural the text reads with whether the text is long enough
for only one key to make sense.

## Credits

Language data is derived from [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer (data under CC BY-SA 4.0).
