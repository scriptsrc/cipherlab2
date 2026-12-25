# Cipherlab

Paste in a ciphertext. Cipherlab measures it, explains what the numbers suggest, and runs the likely attacks in parallel.
It is for learning about classical ciphers. It cannot break modern encryption.

## Run it

    .venv/bin/python -m cipherlab          # in the terminal
    .venv/bin/python -m cipherlab --web    # in a browser, at http://localhost:8017

The first run takes a few extra seconds while the solvers are compiled.
On a new machine, create the environment first: `uv venv --python 3.13 && uv pip install -e .`

The web server listens on localhost only and has no login. Don't expose it to a network.

## What it can crack

Caesar, Atbash, affine, simple substitution (including invented symbols), homophonic substitution (several symbols per letter,
like the Zodiac Killer's 408 cipher; needs roughly 250 symbols of text), Vigenère and Beaufort (with a keyed alphabet if
you know the keyword), Playfair (reliably from about 150 letters,
shorter if the keyword is a dictionary word), columnar transposition, turned grids (as in Kryptos K3), rail fence, single-byte and repeating-key XOR, and nested encodings (Base64,
Base32, hex, binary, decimal, Morse, Bacon, A1Z26). Languages: English, French, German, Spanish, Italian.

Hill, ADFGVX, double transposition, Enigma and
ciphers that combine homophones with transposition (Zodiac's 340) are not covered.

## How it is laid out

- `analysis.py` measures the text and ranks suggestions, with reasons
- `solvers.py` holds the attacks: one generator per cipher. Add one here and list it in `SOLVERS`
- `kernels.py` holds the hot loops, compiled by numba, which release Python's lock so threads use every core
- `lang.py` scores how much letters look like a language
- `samples.py` holds the sample ciphertexts
- `app.py` is the Textual interface
- `tools/build_models.py` rebuilds the language data (needs `wordfreq`)

"Trust" is a heuristic, not a probability. It combines how natural the text reads with whether the text is long enough
for only one key to make sense.

## Credits

Language data is derived from [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer (data under CC BY-SA 4.0).
