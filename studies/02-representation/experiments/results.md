# EXPLAINER-REPRESENTATION-002 · E1 (at scale) and E2 results

Run 2026-12-09 under `protocol.md` (frozen at commit 7995ec3, before any run). Model `fr`. Engine **e955b97** (the pinned main) and a main build at 28bb9ed: identical to every printed digit. Raw output: `e1/out/`, `e2/out/`.

## E1 at scale: FR's word vectors (five nearest, cosine)

All six pre-chosen words, none dropped.

| Word | Nearest five |
|---|---|
| cat | dog 0.954, bird 0.933, bear 0.914, rabbit 0.908, mouse 0.900 |
| ball | balloon 0.859, car 0.836, kite 0.808, wagon 0.780, block 0.774 |
| ran | walked 0.918, hopped 0.918, skipped 0.858, jumped 0.854, crawled 0.850 |
| happy | relieved 0.859, excited 0.834, surprised 0.829, proud 0.785, sad 0.774 |
| lily | sue 0.957, tim 0.952, max 0.943, mia 0.941, anna 0.938 |
| play | sit 0.787, draw 0.782, write 0.759, sleep 0.750, travel 0.706 |

Observations (not gated):
- **lily's neighbours are other names.** Its word vector says "a name", not which one. That fits the episode's Lily failure: reading this vector back tells the model "a name", not "Lily".
- **play's neighbours are all verbs.** Its one vector is dominated by the verb sense; the noun ("after the play") is folded in. This is the "every play counted into one vector" beat, measured.
- Known wart: some vocabulary rows have zero norm, so numpy warns on the division; those rows become NaN and sort last. It doesn't change any row above. A fix is a new script version.

## E2: same word, two jobs

Word-vector cosine is 1.000 for every pair, by construction.

| Word | A | B | C (same job as A) | role cos A·B | role cos A·C |
|---|---|---|---|---|---|
| play | she wanted to play | after the play | every day they play | −0.033 | +0.996 |
| watch | they sat down to watch | he looked at his watch | every day they watch | −0.136 | +0.876 |
| fly | the bird began to fly | there was a fly | the birds can fly | +0.099 | +0.999 |
| light | she turned on the light | the box was light | he saw a bright light | −0.156 | +0.763 |
| smile | she gave a big smile | she began to smile | he had a happy smile | +0.337 | +1.000 |
| park | they went to the park | dad stopped to park | they played in the park | −0.164 | +1.000 |

**Gate: PASS, 6 of 6** (needed 4). The different-job pair is less similar than the same-job control for every word.

Next words (top 3):

| Word | A | B | C |
|---|---|---|---|
| play | with 55.55, in 7.02, outside 4.95 | , 31.22, . 13.66, was 8.23 | with 29.97, in 13.62, together 9.03 |
| watch | the 27.45, . 9.72, them 8.41 | and 36.29, . 28.80, , 4.04 | the 42.72, them 16.47, their 5.55 |
| fly | away 17.56, around 9.95, down 7.62 | . 28.19, in 21.62, and 7.41 | around 24.55, and 13.72, in 8.23 |
| light | and 40.24, . 9.05, on 4.34 | and 45.96, . 23.09, ! 7.37 | on 28.11, and 16.97, . 15.42 |
| smile | on 29.60, . 25.42, and 21.99 | and 28.09, on 25.36, . 15.17 | on 43.12, . 27.15, and 12.29 |
| park | . 27.04, and 23.03, with 16.59 | where 31.06, . 20.01, with 8.84 | . 25.40, and 22.47, with 16.74 |

Caveats:
- smile is the weakest separation (+0.337), and its next words barely differ between jobs. light A and B share "and" as the top next word. The role separates jobs more cleanly than the next-word prediction shows.
- Four of six controls are ≥ 0.996 (the others: watch 0.876, light 0.763). The role mostly tracks the immediately preceding word's class ("to" → verb, "the"/"a" → noun), which is what a left-to-right HMM can see. Don't say it "understands" the sentence.
- Six words, hand-picked by us (before running). It's a demonstration with a pre-registered gate, not a measurement of how often FR separates word senses.
