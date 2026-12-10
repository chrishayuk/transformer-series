# EXPLAINER-REPRESENTATION-002 · E7 protocol: the hidden word

Frozen before the confirmation run (see `FROZEN-E7.sha256`). Pilots, which shaped this protocol and are not results, are
in `e7-pilot/README.md`.

## Question

Can my model learn a usable vector for a word it has never seen, from a handful of sentences, by its own recipe and
nothing else? And does that vector, once learned, change what the model predicts?

"Its own recipe": FR's word vectors are the PPMI → truncated SVD (64 dimensions) of the first 100,000 sentences of the
TinyStories training text, rows scaled to length 1 (q-lm `v6/embed.py`; checked: max difference 0.0 from the
checkpoint). A new word is **folded in**: count its company in the teaching sentences (offsets −2, −1, +1, +2, with
sentence start and end, as in training), weight it by PPMI against the training corpus's own statistics, project it with
the same SVD's context basis, and scale it to length 1. That is counting and one fixed projection. Nothing is trained:
no gradient, no backpropagation, no neural network, no change to any of the model's own numbers. (FR's readout and
attention were themselves fitted with gradients when FR was built; the claim is about this learning path only.)
`foldin.py` re-folding an existing word from its own training counts must give that word's vector (cosine ≥ 0.9999), or
nothing is read.

## Words, sentences, k

- **The hidden word's sentences** come from lines 100,000 and later of `data/ts/train.txt`, which FR's word vectors were
  never counted from (FR's attention and readout were fitted inside the first 100,000, per the build logs). Every
  occurrence of the hidden word in a sentence is replaced by the made-up token `wug`.
- **Common words**, the field the hidden word is ranked in: words made only of letters, with at least 100 occurrences in
  the first 100,000 sentences.
- **Targets, chosen by rule, not by hand:** common words with between 300 and 3,000 occurrences in the first 100,000
  sentences and at least 300 sentences at lines 100,000 and later; 8 drawn with seed 7000 from the sorted candidates, puppy excluded. Plus **puppy**, named in
  advance as the hook's word and reported separately, because it was piloted.
- **k** = 1, 2, 4, 8, 16, 32, 64 teaching sentences. For each target, 20 draws (seeds 7100–7119): each draw shuffles the
  target's unseen sentences, takes the first 64 as the teaching pool (the first k for each k) and keeps the rest apart for
  test frames.

## Measures

- **M1, represented:** the hidden word's rank among the common words by cosine to the folded vector (1 = the model's
  best guess is right). Per target and k: the median rank over the 20 draws, and the fraction of draws with rank 1 and
  with rank ≤ 5.
- **M2, used:** 60 test frames per target (from the held-apart sentences of draw 0, each cut just after the hidden word,
  1 to 25 words before it). For each frame, FR's next-word distribution with the hidden word restored (the truth), with
  `wug` as an unknown word (no teaching), and with `wug` given the folded vector (`predict.py`: only its word vector and
  value change; its address and role stay the unknown word's). Jensen–Shannon divergence to the truth (natural log), and
  whether the top word matches the truth's. Medians and counts over frames, per target and k.
- **The game:** for draw 0 of each target and each k = 1 … 16 in turn, the model's guess, its nearest common word.

## Controls

- **C1, another word's sentences:** the folded vector from k sentences of a *different* target (the next one in the
  drawn order, its own word replaced by `wug`), ranked against this target. Expected: rank near chance.
- **C2, random sentences:** k random sentences from lines 100,000 and later, one random token of each replaced by `wug`
  (seed 7200). Expected: rank near chance (median about half of the common words).

## Registered readings

- **Represented (primary):** at k = 16, the target's median rank is ≤ 10 for at least 6 of the 8 targets, and both
  controls' median ranks are > 100 for every target.
- **Used:** at k = 64, the folded vector's median JS to the truth is below the unknown word's for at least 6 of the 8
  targets. At smaller k the comparison is reported with no prediction. (The pilot found that the unknown word already
  matches the truth's top word in most frames, so top-word agreement is reported but not gated.)
- Every target, k, control and draw is reported, whatever it shows. Puppy is reported beside the eight, labelled as the
  piloted hook word.
- The on-screen game uses puppy's draw 0, labelled with its rate over the 20 draws ("right at 16 sentences in n of 20").

## What this can't show

- That the model "understands" the word: the vector is a position among words with similar company.
- That the folded vector is what FR would have learned had the word been in its training text, beyond the re-fold check.
- Anything about learning a word's address or role: those stay the unknown word's. Only its word vector is learned.
- Generalisation beyond TinyStories, or to words whose company is unlike any common word's.

## Amendment 1 (2026-12-10, before any result was produced)

The first confirmation run stopped with an error in the first target's control C1, before printing or writing anything:
when the hidden word appears within two words of itself, one occurrence is the other's context, and `foldin.py` passed
that context's id (−1) to a count. The new word has no column in the training basis, so that context is now dropped,
as contexts unseen in training already were. Nothing else changes. `FROZEN-E7.sha256` is recomputed for `e7/foldin.py`
and this file; the first freeze is commit 525a003.
