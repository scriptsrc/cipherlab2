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

## What it can crack

Caesar, Atbash, affine, simple substitution (including invented symbols), homophonic substitution (several symbols per letter,
like the Zodiac Killer's 408 cipher; needs roughly 250 symbols of text), Vigenère and Beaufort (with a keyed alphabet if
you know the keyword), Playfair (reliably from about 150 letters,
shorter if the keyword is a dictionary word), columnar transposition, turned grids (as in Kryptos K3), rail fence, single-byte and repeating-key XOR, and nested encodings (Base64,
Base32, hex, binary, decimal, Morse, Bacon, A1Z26). Languages: English, French, German, Spanish, Italian.

## Known plaintext and Kryptos K4

If you know some of the plaintext, enter it as `position:LETTERS` (for example `64:BERLIN 70:CLOCK`, counting from 1).
Cipherlab then says what those letters prove on their own: whether transposition alone is possible, where letters
encrypt to themselves, and which repeating-key lengths are ruled out for Vigenère and Beaufort. Every result is checked
against them, and an answer that misses any known letter can't be marked solved. A keyword attack tries every dictionary
word as a repeating key, from every starting letter, judged only on the known letters.

The K4 sample comes with Sanborn's four published clues filled in (EASTNORTHEAST at 22–34, BERLINCLOCK at 64–74).
The Kryptos tab lists every clue with its date and source, labelled as a clue, a hint or context, plus the solved
sections. K4 is still unsolved: its plaintext was found in 2025 but hasn't been published.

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

Hill, ADFGVX, double transposition, Enigma and
ciphers that combine homophones with transposition (Zodiac's 340) are not covered.

## How it is laid out

- `analysis.py` measures the text and ranks suggestions, with reasons
- `solvers.py` holds the attacks: one generator per cipher. Add one here and list it in `SOLVERS`
- `kernels.py` holds the hot loops, compiled by numba, which release Python's lock so threads use every core
- `lang.py` scores how much letters look like a language
- `cribs.py` works out what known plaintext proves; `kryptos.py` holds the Kryptos clues, with sources
- `hunt.py` holds the exact searches against known plaintext, and the long run
- `huntview.py` reads a hunt's output folder for the Hunt tab
- `worldclock.py` holds the World Clock searches
- `samples.py` holds the sample ciphertexts
- `app.py` is the Textual interface
- `tools/build_models.py` rebuilds the language data (needs `wordfreq`)

"Trust" is a heuristic, not a probability. It combines how natural the text reads with whether the text is long enough
for only one key to make sense.

## Credits

Language data is derived from [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer (data under CC BY-SA 4.0).
