# E7 results: the hidden word

Protocol: `protocol-E7.md`, frozen at 525a003, with amendment 1 (d77354a) made after a crash and before any result
existed. Engine e955b97, checkpoint fr. Output: `e7/out/e7-e955b97.json`. Run 2026-12-10.

**Registered readings: both pass.**
- Represented: the hidden word's median rank at k = 16 is ≤ 10 for **7 of 8** targets (needed 6). Both controls' median
  ranks are > 100 for every target (C1 256–894, C2 336–651, of 916 common words).
- Used: at k = 64 the folded vector's median Jensen–Shannon divergence to the real word's prediction is below the
  unknown word's for **8 of 8** targets (needed 6).

The re-fold check passed (dog, bird, play: cosine ≥ 0.9999).

## The hidden word's rank among 916 common words: rank 1 in n of 20 draws

| k | important | be | john | soon | forest | mommy | running | before | puppy (hook) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 3 | 0 | 0 | 0 | 0 | 1 | 2 | 2 | 0 |
| 2 | 6 | 1 | 0 | 0 | 0 | 0 | 7 | 0 | 0 |
| 4 | 12 | 2 | 0 | 2 | 0 | 4 | 10 | 1 | 1 |
| 8 | 18 | 7 | 0 | 6 | 0 | 7 | 14 | 6 | 0 |
| 16 | 20 | 11 | 0 | 13 | 0 | 10 | 18 | 16 | 5 |
| 32 | 20 | 16 | 0 | 16 | 2 | 13 | 19 | 20 | 14 |
| 64 | 20 | 20 | 0 | 20 | 10 | 16 | 20 | 20 | 18 |

Median rank at k = 16: important 1, be 1, john 30, soon 1, forest 4.5, mommy 1.5, running 1, before 1; puppy 3.

## Used: next-word predictions on 60 unseen frames (draw 0)

Median JS to the real word's prediction, unknown word → k = 64: important 0.372 → 0.033, be 0.480 → 0.225,
john 0.423 → 0.329, soon 0.264 → 0.124, forest 0.172 → 0.051, mommy 0.242 → 0.159, running 0.260 → 0.067,
before 0.199 → 0.116; puppy 0.205 → 0.110.
Same top word as the real word's (unknown / k = 16 / k = 64, of 60): important 6 / 44 / 45, be 1 / 2 / 2,
john 8 / 13 / 11, soon 29 / 23 / 25, forest 49 / 57 / 53, mommy 26 / 23 / 22, running 15 / 20 / 26,
before 42 / 44 / 34; puppy 43 / 42 / 45. Top-word agreement was not gated; it moves little for most words.

## The game (puppy, draw 0, k = 1 … 16, as registered)

doctor, giant, giant, spider, duck, spider ×7, monkey, monkey, spider. Draw 0 does not reach puppy by 16 sentences.
Over 20 draws, puppy is the top guess at 16 sentences in 5, at 32 in 14 and at 64 in 18.

## What it shows

1. **A made-up word gets a usable vector from a handful of sentences, by counting alone.** For most words, 8 to 16
   unseen sentences put the hidden word at the top of 916 candidates; random sentences or another word's sentences
   never do. Function words and verbs (be, soon, before, running) are recovered as well as nouns.
2. **The vector is used.** With 64 sentences, the model's predictions after the made-up word move much closer to the
   real word's for all eight. With fewer, the effect is smaller and the top word often doesn't change.
3. **Names stay names.** John is never recovered (median rank 27–38 at every k): his sentences make him a name, not
   John. The same lesson as E6.
4. **Puppy is harder than the pilot suggested.** The pilot's draw was a lucky one; across draws puppy needs about 32
   sentences.

Only the word vector is learned. The made-up word's address and role stay the engine's unknown word's.
