# Ideas

Ideas for Cipherlab as a whole. Ideas for cracking Kryptos K4 itself are in the K4 tracker:
`python -m cipherlab --tracker`.

The thoughts are Claude's, from reading the code in December 2026. Nothing here has been prototyped except the tracker.

| Order | Idea | Status | Depends on |
|---|---|---|---|
| 1 | [K4 tracker](#1-k4-tracker) | Done (PR #3) | |
| 2 | [CyberChef ideas](#2-cyberchef-ideas) | Decoder ranking and common formats built | |
| 3 | [More cipher types](#3-more-cipher-types) | Started (PRs #8, #10) | |
| 4 | [Zodiac Z340](#4-zodiac-z340) | Simplified version built (PR #14) | |
| 5 | [Graphics cards](#5-graphics-cards) | Open | |
| 6 | [AI harness](#6-ai-harness) | Open | K4 tracker; the cluster's job queue is ready for it |
| 7 | [Cluster](#7-cluster) | Built; not yet tried on two computers | |
| 8 | [Deploy to the phoenix server](#8-deploy-to-the-phoenix-server) | Open | AI harness |

**More computing power may not crack K4.** Only 24 letters are known. The 13–24 column searches already found more
than 50,000 keys that fit all of them, all explained by luck. Faster hardware would mostly find more false matches, so
narrower theories and better ways to judge the decrypted text come first. That is why graphics cards and the cluster
are lower down.

## 1. K4 tracker

> Investigate a tracker of things we have tried for Kryptos-4 and maintain a sorted list of our next ideas.

**Thoughts:** The most useful first step. Results were scattered across PR text, the README and the hunts' output
folders. The tracker separates "ruled out" from "not found", which stops repeat work and shows where the gaps are.

**Next step:** Done. Record each new K4 run in it, and start with its top idea: K3's turned grids combined with a
Quagmire or autokey.

## 2. CyberChef ideas

> See if there are any ideas in GCHQ's CyberChef that are worth using like Shannon Entropy. The "Magic" mode looks kind
> of neat.

**Thoughts:** Worth borrowing: Magic's habit of trying every decoding that fits and ranking the results. Not worth
copying: its scoring. Entropy is a small extra for bytes and adds nothing for letters.

**How Magic works** (CyberChef source, commit 9506a45, December 2026). About 50 operations carry a pattern saying what
their input looks like. Magic runs every one that matches, repeats on each output up to 3 levels deep, then sorts the
results by byte frequencies against about 40 languages, valid UTF-8, known file types, entropy and fewest steps.
Intensive mode also tries one-byte XOR, bit rotation and character sets on the first 100 bytes. A crib filters results.

**What Cipherlab did before** (tested on one short message in 45 forms). `encodings.peel` took the first decoder that
matched and never reconsidered, so some input was decoded wrongly:

| Input | Cipherlab read it as |
|---|---|
| Octal codes (`115 145 145`) | Decimal codes |
| Binary bytes separated by commas | Hexadecimal |
| Decimal codes that include a line break (10) | Hexadecimal |
| Base58 whose length is a multiple of 4 | Base64 |
| Compressed data in Base64 | Homophonic cipher, as the first attack |

It didn't recognise these at all:

- **Common:** Base64 and Base32 without padding, URL escapes, HTML entities, `\u0041` and `\x41` escapes,
  quoted-printable, Base85, hex dumps, and semicolons as separators.
- **Compressed bytes:** gzip, zlib, raw deflate, bzip2, xz and zip.
- **Puzzle forms:** 7-bit binary, Bacon written in 0 and 1, Morse with underscores, reversed Base64, and UTF-16 text.

**Entropy, measured.** For letters it separates simple substitution from Vigenère no better than the index of
coincidence (both over 99% at 97 letters). For bytes it tells short-key XOR (5.7 bits at 200 bytes) from compressed or
random data (7.0), but not compressed from random. The limits must depend on length: Magic only tries raw deflate above
7.5 bits, which fewer than 182 bytes can never reach.

**Built:** every decoder that fits is tried and the results ranked, which fixes the wrong readings above, and the common
and compressed formats are added.

**Next steps**, in order:

1. For unreadable bytes, say whether entropy for that length looks like short-key XOR or like compressed or encrypted
   data.
2. Add the puzzle forms.

Skip Magic's file, certificate, network and web formats. CyberChef is under the Apache 2.0 licence; Python's standard
library covers most of these formats, so no code needs copying. CyberChef also has Bifid, Caesar box, Enigma and Bombe
operations, useful for checking idea 3's results.

## 3. More cipher types

> Build out our list of ciphers from here: https://www.cryptogram.org/resource-area/cipher-types/

**Thoughts:** The best fit for the goal of learning about ciphers. Each cipher is a separate, testable piece of work.
Standard 5×5 square ciphers can't be K4's last step, because K4 uses all 26 letters, so do these for their own sake.

**Done so far:** Bifid, Trifid, Four-square and Two-square (PR #8); Nihilist substitution, ADFGX and ADFGVX (PR #10).
Each can be encrypted and cracked without the key, and the analysis suggests it from the text's fingerprint.

**Next step:** The fractionated Morse family (Fractionated Morse, Morbit, Pollux), then transpositions that are quick to
add next to the existing ones (AMSCO, Redefence, Cadenus, Nicodemus), then Porta and Ragbaby.

## 4. Zodiac Z340

> See if Qwen4 / Inkling2Mini can implement Zodiac Z340

**Thoughts:** A great test, because the answer is known: homophonic substitution plus a diagonal transposition. It also
fills a gap the README names. The models may have seen the published solution, so solving Z340 alone proves little.

**Built:** Qwen4 wrote a simplified version (PR #14): a cipher, a practice sample, and an attack that cracks it without
the key. It writes each letter as a pair of symbols and reads the grid along plain diagonals. The real Z340 uses single
symbols, and steps one row down and two columns across in separate sections, so this attack doesn't solve it.

**Next steps**, in order:

1. Add the real Z340 text and its reading order, and check the result against the published solution.
2. To compare models, make a few new ciphers built the same way with different text and keys, and score each model on
   those as well as on Z340.

## 5. Graphics cards

> Investigate whether graphics cards (RTX3060/RTX4080/RTX5080) could help instead of fully relying on CPU.

**Thoughts:** Large batch searches, such as double columnar and Chaocipher, could suit them. The gain is unknown until
measured, and the solvers would need a second version to maintain. See the note above about luck.

**Next step:** Profile the slowest searches, port one, and check that it gives the same answers as the CPU version
before comparing speed.

## 6. AI harness

> Investigate an AI harness to monitor progress from the tracker and come up with new ideas and distribute work to the
> cluster.

**Thoughts:** Promising now that the tracker exists; without it, an AI would keep suggesting things already tried. It
doesn't need the cluster to be useful. The main risk is mistaking luck for a result.

**Next step:** Start small, on one computer: read the tracker, propose one new test, and have a person approve it. Every
new search should find a planted answer before its K4 result counts. The cluster is ready for it: the harness can read
`runs.jsonl`, submit jobs (planted ones too) with a signed `POST /jobs`, and never needs a commit for a finished run.

## 7. Cluster

> Investigate clustering abilities to distribute jobs across mac computers and windows gaming PCs.

**Thoughts:** Several long searches already split into parts and can resume, so a simple shared job queue may be enough.
It's only worth building once a search deserves days of computing. Hunts now work on Windows as well as macOS.

**Built:** a coordinator keeps a job queue and each job's output folder, and workers on other computers find it by
broadcast, take parts, and send back results (`--coordinate`, `--worker`, `--submit`; see the README). Requests are
signed with a shared token, and workers only run searches built into cipherlab. Finished jobs go to `runs.jsonl`, outside
git, and the tracker lists them until someone reviews them. The every-column-order search, the quick searches,
turning grilles and any one scrambled alphabet under keyword columns can run on it. Jobs can carry a planted ciphertext, so a search can prove it finds an answer first.

**Next step:** Try it on a Mac and a Windows PC. The 13-column search is done (`columnar-13`), so the first real job is
every 14-column order: about 14 times the work, roughly two weeks on one 10-core laptop. Then add the other resumable
searches (double columnar, Quagmire alphabets, poem code) as job types.

## 8. Deploy to the phoenix server

> Deploy to AI harness to phoenix server

**Thoughts:** This has to wait for the harness. Cipherlab's web server has no login, so don't expose it to a network as
it is.

**Next step:** None until the harness runs well on one computer.
