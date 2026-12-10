# EXPLAINER-REPRESENTATION-002 · E4 protocol (DRAFT v2, not frozen)

**Status: DRAFT v2, 2026-12-10.** The GPT-2 residual-stream investigation. v2 takes in the LARQL review of v1: six design holes (H1–H6) and changes to every reading. It is frozen (hashes, commit) after the discovery set has fixed the heads and the layer Lq, and **before** the held-out run. Nothing here is a result. Earlier single-sentence pilots (n = 1 each) shaped the design only.

## Why, and the questions (owner, 2026-12-09)

Q-LM fails to recall a name. Its attention rarely lands on the name, and the name's vector holds name-specific information that the readout doesn't use (study 02, E3 and E6: *represented ≠ used*). GPT-2 small does recall names. E4 asks how, in the same terms:

| | Question |
|---|---|
| Q1 | Where does the contextual distinction ("named" vs "called" before the name) first become measurable, and where is it first *used*? |
| Q2 | Does the name's identity stay recoverable across layers, and is it used? |
| Q3 | Do changes to representations change recall in the direction predicted? |
| Q4 | Is what recall needs spread over several positions and heads, or concentrated? |

We don't force a single-vector explanation: Q4 is a registered reading, not an assumption. Every claim is about "this write, at this position". There is no path patching, so a patch changes every later reader.

## Instrument

LARQL, GPT-2 small (`models/gpt2.vindex3`, as in episode one), reference backend. A harness drives `larql lql --json` (one JSON record per statement, full precision) and never scrapes printed tables. Statements: `COMPARE RESIDUAL` (sites `embedding`, `post_attention`, `residual`, `attention.write`, `ffn.write`, and `attention.head_write`, the residual-space write of one head: ctx_h · W_O[h]), `PREVIOUS TOKEN`, `LENS`, `CAPTURE RESIDUAL` / `WITH RESIDUAL`, `CAPTURE HEAD OUTPUT` / `WITH OUTPUT` / `WITH ZERO HEAD`, and 0.5.0's `CAPTURE KEYS|VALUES`, `INFER … PROBE … WATCH`. Every frozen-run number comes from the LARQL **release** build, each statement matching `vindex3 observe` bit for bit, with captures round-tripping through `EXPORT` / `IMPORT` to a bit-identical p.

## Sentences

Every variant starts with `<|endoftext|>` at position 0 (H5: GPT-2's first position is an attention sink; fixing it keeps every variant's sink the same). Template, all single GPT-2 tokens so positions match across every variant:

> `<|endoftext|>Once there was a girl named {A} and a girl called {B}. Every day, the girl named`

Positions: a = A's, b = B's; a − 1 holds A's predecessor, b − 1 B's.

- **Base:** as above; the target is A. Counterbalanced: half the pairs put the `called {B}` clause first. A check query `… the girl called` targets B, to show it's the predecessor match, not "named" itself.
- **Donor:** `named` and `called` swapped in both clauses. Base and donor differ at **two** positions, a − 1 and b − 1 (H1).
- **Far floor:** only the opening token changed (`Once` → `Then`).
- **Near floor:** an irrelevant change next to the name's clause, at a − 2 (`a girl` → `one girl`, tokenisation checked) (H5). Q1 reads against the near floor.
- **Identity run (Q2):** base with A replaced by another name A′, same context.
- **Names:** single-token capitalised girls' names, the pool fixed and each tokenisation checked by the generator before freezing. Pairs (A, B) are drawn by a fixed seed: **discovery** 50 pairs (seed 1000), **held-out** 50 pairs (seed 2000, sealed until the plan is frozen). The pairs are disjoint between the sets. **Names may repeat** (a pool of about 30). That's fine for choosing heads; it's stated here, and every bootstrap resamples pairs.

## Outcome and statistics (H6)

- Outcome per run: D = log p(A) − log p(B) at the final position (`INFER … PROBE`), plus every chosen induction head's weight on A and on B (`WATCH`).
- **Share** of an intervention = Σ(D_base − D_patched) / Σ(D_base − D_donor) over pairs: a ratio of means, never a mean of per-pair ratios. 95% intervals by bootstrap over pairs (10,000 resamples, seed fixed in the frozen plan).
- Reported twice: over all pairs, and over the subset where base prefers A and donor prefers B. Shares outside [0, 1] are reported as they are, never clipped.

## Discovery (fixes what the frozen plan names)

- The induction heads (`INDUCTION`, and weight on A in base), expected to include L5H5, L5H1, L6H9, L7H10, L7H2.
- The previous-token heads (`PREVIOUS TOKEN` on random tokens and on these sentences), expected to include L4H11 and L2H2 (Wang et al. 2022: 4.11, 2.2).
- The duplicate-token head(s) at layer 0, if any (pilot: L0H1).
- **Lq**, the Q4 layer: the layer before the first chosen induction head. Patches "after Lq" feed that head (expected Lq = 4).

## Arms (Q3, Q4)

Every patch comes from the donor, and every arm is run on the A side and the B side (H2):

1. Residual at a, and at b, after each layer 0–7.
2. Residual at a − 1, and at b − 1, after each layer 0–11.
3. Layer-0 keys and values at a − 1 and b − 1: all heads, then the duplicate-token head alone.
4. **Positive control (H1):** every differing position (a − 1 and b − 1), with layer-0 K/V plus the residual after L0. It must reproduce the donor exactly (share 1.000) or the harness is wrong.
5. The previous-token heads' outputs at a and at b (`WITH OUTPUT` from the donor; and `WITH ZERO HEAD`).
6. **Joint at Lq:** residual at a and b together, after Lq.

Controls, all with a seed fixed in the frozen plan:
- the same patch at a random other position before the query, at the same layer, for every arm;
- a **late** control: the same patch after L8 (after the induction heads have read), expected ≈ 0;
- random heads, the same count as arm 5.

## Primary arms and registered predictions (Q3)

There are about 40 arm × layer cells. These four are primary, with a Holm correction across them; the rest are descriptive.

| | Arm | Prediction |
|---|---|---|
| P1 | residual at a after Lq | 0 < share < 1 |
| P2 | joint at Lq (a and b) | share > P1's |
| P3 | layer-0 K/V at a − 1 and b − 1, all heads | share > 0 |
| P4 | previous-token head outputs at a and b, from the donor | share > 0 |

## Readings (to freeze with the plan)

- **Q1, represented against used, on one axis:** per site and layer, median ‖base − donor‖ at a, divided by the median near floor, plotted against arm 1's share at that layer.
  - *First measurable* = the first layer above 2 × the near floor.
  - *First used* = the first layer whose arm-1 share interval excludes 0.
  - A gap between them is a finding.
  - `attention.head_write` names the heads that write the difference.
  - Raw residual cosine is never the headline (GPT-2's outlier dimensions keep it ≥ 0.99).
- **Q2, identity (H4):**
  - *Represented at layer l:* a nearest-neighbour test with `COMPARE` only. Is d(base, donor) < d(base, identity) at a? The donor is the same name in a different context; the identity run is a different name in the same context. Reported as the fraction of pairs per layer, with a bootstrap interval.
  - *Used at layer l:* patch the residual at a from the identity run (A → A′) after l, and measure the shift in log p(A′) − log p(A).
  - *LENS rank* of A at a: a third, weaker reading. With tied embeddings it shows the input token early, so a poor rank means "not aligned with the unembedding", not "not there". It's labelled that way.
- **Q3:** a primary arm "moves recall as predicted" if its Holm-adjusted interval agrees with its registered prediction, and both its random-position and late controls stay near 0.
- **Q4 (H3):** the family is the positions before the query (a − 1, a, b − 1, b, and one random control position), patched after Lq.
  - *Concentrated:* one position reaches ≥ 0.8 of the joint's share.
  - *Distributed:* no single position reaches 0.5 while the joint reaches ≥ 0.8.
  - Otherwise *mixed*.
  - Interaction: the joint against the sum of the single-position shares. Joint ≈ sum means additive; joint > sum means both are needed.
- Every arm is reported, whatever it shows. The on-screen example is labelled as selected, with its rate ("k of 50").

## What this can't measure

- No path patching: one head's effect through only a specific downstream head.
- `CAPTURE HEAD OUTPUT` is ctx_h before W_O. Residual-space head writes come from the `attention.head_write` site only.

## Release work this needs (LARQL)

1. The `lql/residual-statements` work reviewed, committed and merged.
2. `LENS <prompt> AT POSITION <n> [LAYERS …] [PROBE (…)]`: final norm plus tied unembedding, matching observe's lens.
3. `larql lql --json`, structured records for every statement E4 uses; any other statement is refused in JSON mode.
4. The `attention.head_write` site in `COMPARE RESIDUAL`.
5. Parity tests: LENS against observe; JSON values equal to the text values; EXPORT → IMPORT → WITH round-trips giving a bit-identical p.
6. Release binaries (macOS arm64, Linux, Windows); `larql/gpt2` unchanged. Cut when the owner says, after the held-out run is pinned on the release build.

Credit on screen: Elhage et al. 2021 (the circuits framework), Olsson et al. 2022 (induction heads), Wang et al. 2022 (previous-token and duplicate-token heads in GPT-2 small).
