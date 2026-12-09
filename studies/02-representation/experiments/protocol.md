# EXPLAINER-REPRESENTATION-002 · protocol for E1 (at scale) and E2

**Status: FROZEN 2026-12-09, before any run.** Changes after this point make a new protocol version with a stated reason; earlier results are kept. Hashes: `FROZEN.sha256`.

## Pins

| Item | Value |
|---|---|
| Model | published `fr` ("the model now"), loaded with `qlm.load("fr")` |
| Engines | every run records `qlm.ENGINE_REVISION`. Development runs: released `qlm-engine` 0.2.2 and a main build at 28bb9ed. **Pinned run: main e955b97** (owner's version rule), then the release |
| Inputs | `e2/pairs.json` (sentences, jobs, E1 words); all words checked present in FR's vocabulary before freezing, with no model output looked at |

## E1 at scale: who am I?

The toy recipe (`python/embeddings.py`: counts, PPMI, SVD) is the one FR's word vectors are built with, at the scale of 100,000 TinyStories sentences. For each word in `e1_scale_words`, report the five nearest words by cosine of `model.embed(word)` over FR's whole vocabulary. Every word listed is reported; the script may show a subset, labelled as chosen.

Gate for the toy (teaching) code: deterministic; `tests/test_embeddings.py` checks the nearest neighbour of cat (dog), lily (tom), ball (kite) and mat (rug), and that each wins by a margin.

## E2: same word, two jobs

For each of the six pre-chosen words, three sentences ending on the word: A and B give it different jobs; A and C give it the same job after a different left context.

Measured per sentence, at the next-word position:
- the word vector `model.embed(word)` (identical across sentences by construction: cosine 1.000);
- the occurrence role `model.role_columns(text)[0]`;
- the top 3 next-word predictions.

Reported per word: word-vector cosine for (A, B); role cosine for (A, B) and (A, C); next words for A, B and C.

**Gate:** the role cosine is lower for the different-job pair (A, B) than for the same-job control (A, C) for at least 4 of the 6 words. Every word is reported whatever its result. No sentence is replaced after the run; a replacement would be a new protocol version, and both results would be kept.

Not claimed either way: that the role "is" part of speech. The role is an HMM forward posterior over hidden states, fitted by Baum–Welch; the jobs in `pairs.json` are our labels.
