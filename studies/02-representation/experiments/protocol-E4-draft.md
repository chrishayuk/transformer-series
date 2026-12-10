# EXPLAINER-REPRESENTATION-002 · E4 protocol (DRAFT v3, not frozen)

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

**The binary is pinned before the held-out run.** The frozen plan records the qualified binary's sha256, `larql --version`, the commit it was built from, the platform, and the sha256 of every model file it reads. The harness refuses to run the held-out set on any other binary. When the release is cut, its binary for the same platform is checked against the pin. If the sha256 differs (a rebuild), the positive control and 5 held-out pairs are re-run on the release binary: every JSON value must be bit-identical to the pinned run. If any differs, the held-out run is repeated on the release binary and both are reported. `larql --version` reports the declared source commit and target (set at build time from `LARQL_BUILD_COMMIT`, never read from the working tree), and that string is part of the pin. Local and CI builds are not expected to be byte-identical, which is why the re-run rule exists. **Preferred, if the owner agrees:** qualify the CI-built binary itself, from a pre-release tag, and run the held-out set on that exact artifact, so there is no rebuild to check. Multi-position patches must fire exactly as declared (the four-position joint: declared = fired = 4), or the run is dropped and counted.

## Sentences

Every variant starts with `<|endoftext|>` at position 0 (H5: GPT-2's first position is an attention sink; fixing it keeps every variant's sink the same). Template, all single GPT-2 tokens so positions match across every variant:

> `<|endoftext|>Once there was a girl named {A} and a girl called {B}. Every day, the girl named`

Positions: a = A's, b = B's; a − 1 holds A's predecessor, b − 1 B's.

- **Base:** as above; the target is A. Counterbalanced: half the pairs put the `called {B}` clause first. A check query `… the girl called` targets B, to show it's the predecessor match, not "named" itself.
- **Donor:** `named` and `called` swapped in both clauses. Base and donor differ at **two** positions, a − 1 and b − 1 (H1).
- **Far floor:** only the opening token changed (`Once` → `Then`).
- **Near floor:** an irrelevant change next to the name's clause, at a − 2 (`a girl` → `one girl`, tokenisation checked) (H5). Q1 reads against the near floor.
- **Identity run (Q2):** base with A replaced by another name A′, same context.
- **Names:** single-token capitalised girls' names, the pool fixed and each tokenisation checked by the generator before freezing. Pairs (A, B) are drawn by a fixed seed: **discovery** 50 pairs (seed 1000), **held-out** 50 pairs (seed 2000, sealed until the plan is frozen). The pairs are disjoint between the sets. **Names may repeat** (a pool of 57). That's fine for choosing heads; it's stated here, and every bootstrap resamples pairs.

## Outcome and statistics (H6)

- Outcome per run: D = log p(A) − log p(B) at the final position (`INFER … PROBE`), plus every chosen induction head's weight on A and on B (`WATCH`).
- **Share** of an intervention = Σ(D_base − D_patched) / Σ(D_base − D_donor) over pairs: a ratio of means, never a mean of per-pair ratios. 95% intervals by bootstrap over pairs (10,000 resamples, seed fixed in the frozen plan).
- Reported twice: over all pairs, and over the subset where base prefers A and donor prefers B. Shares outside [0, 1] are reported as they are, never clipped.
- **Every bootstrap resamples pairs once, and the same resamples serve every arm,** so differences between arms (P2 against P1, the joint against the sum) have paired intervals.
- **Denominator stability.** Δ = mean over pairs of (D_base − D_donor), in nats. If Δ's 95% interval has a lower bound below **0.5 nats**, or fewer than **60%** of pairs have D_base − D_donor > 0, every share in that set is reported as **inconclusive** (the context change doesn't move recall enough to divide by). The subset reading needs at least **20** pairs, otherwise it's inconclusive too. Δ, its interval, and the fraction of pairs are reported first, before any share.

## Discovery (fixes what the frozen plan names)

Discovery runs on the 50 discovery pairs only. The **rules** below are frozen now, before discovery. The heads and layer they pick are then written into the frozen plan, before the held-out set is opened. Ties are broken by (layer, head), ascending. Every score is computed from `--json` records, never from printed tables.

- **Target-attending heads** (the protocol's induction-head candidates; the rule selects by attention, not by function). `INFER` base `WATCH` all 144 heads, at the final position. A head's score is the median over pairs of its weight on position a (the token after the earlier `named`). Heads in layer 0 are excluded. Choose every head with score ≥ 0.30, keeping at most 5, the highest first. If none reaches 0.30, take the top 3 and say so. Expected: L5H5, L5H1, L6H9, L7H10, L7H2. (`INDUCTION` has no JSON form, so it's used only as a printed cross-check.) A selected head is called *target-attending* in every result. It is called an induction head only where its functional role is shown separately: by the `INDUCTION` cross-check on repeated random tokens, or by its place in the arms (it reads what the previous-token heads write). Late selected heads may instead be name movers (Wang et al. 2022).
- **Previous-token heads.** `PREVIOUS TOKEN` on 50 random-token sequences (seed 3000) and on the base sentences. A head's score is its mean weight on the previous position, over both. Only layers below the lowest chosen target-attending head count. Choose every head with score ≥ 0.50, at most 3, the highest first. Expected: L4H11, L2H2 (Wang et al. 2022: 4.11, 2.2).
- **Duplicate-token head.** In layer 0 only, a head's score is the median over pairs of the final `named`'s weight on position a − 1 (the earlier `named`). Choose the highest head if its score is ≥ 0.30; otherwise there is none, and arm 3's single-head part is reported as "none found" (pilot: L0H1).
- **Lq**, the Q4 layer: the layer before the lowest chosen target-attending head. Patches "after Lq" feed that head (expected Lq = 4).
- **Random heads** (arm 5's control): the same number as the chosen previous-token heads, drawn with seed 4000 from the heads not chosen above, in the same layers.
- **Random positions:** one per pair, drawn by `pairs.py` with the set's own seed (1000 or 2000), from positions 1 to the last but one, never 0, a − 1, a, b − 1 or b, and recorded in the pairs file.

## Arms (Q3, Q4)

Every patch comes from the donor, and every arm is run on the A side and the B side (H2):

1. Residual at a, and at b, after each layer 0–7.
2. Residual at a − 1, and at b − 1, after each layer 0–11.
3. Layer-0 keys and values at a − 1 and b − 1: all heads, then the duplicate-token head alone.
4. **Positive control (H1):** every differing position (a − 1 and b − 1), with layer-0 K/V plus the residual after L0. It must reproduce the donor exactly (share 1.000) or the harness is wrong.
5. The previous-token heads' outputs at a and at b (`WITH OUTPUT` from the donor; and `WITH ZERO HEAD`).
6. **Joints at Lq:** residual at a and b together, after Lq (P2); and at all four of a − 1, a, b − 1, b together, after Lq (Q4's J).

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
- **Near zero, numerically.** A control is *near zero* when its share's 95% interval lies entirely inside **[−0.10, +0.10]**. It is *not near zero* when the interval excludes 0. Otherwise (it includes 0 but reaches outside ±0.10) it is *inconclusive*. The positive control must give share 1.000 to within 10⁻⁶, or the harness is wrong and nothing is read.
- **Q3:** a primary arm "moves recall as predicted" if its Holm-adjusted interval agrees with its registered prediction, **and** both its random-position and late controls are near zero. If either control is inconclusive, the arm's reading is inconclusive; if either is not near zero, the arm is not read as moving recall.
- **Q4 (H3):** the family is the positions before the query (a − 1, a, b − 1, b, and one random control position), patched after Lq.
  - J is the four-position joint's share (arm 6). m is the largest single-position share among a − 1, a, b − 1, b. r = m / J.
  - First, J's interval must have a lower bound ≥ 0.5. If not, the family isn't classified: "these positions, patched together, carry less than half the effect".
  - Then exactly one class, by r's point estimate: *concentrated* if r ≥ 0.8; *mixed* if 0.5 ≤ r < 0.8; *distributed* if r < 0.5. The bands don't overlap, so the classes can't.
  - Stability: the class is also computed in each bootstrap resample. The share of resamples in the reported class is given; below 0.8, the class is labelled *unstable*.
  - Interaction: I = J − (sum of the single-position shares), with a paired bootstrap interval. *Additive* if the interval lies inside [−0.10, +0.10]; *super-additive* if its lower bound is above +0.10; *sub-additive* if its upper bound is below −0.10; otherwise *inconclusive*.
  - A super-additive result shows that the positions interact under these interventions. It is not proof that each position is necessary, or that the model uses them together in any other sentence.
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

## Discovery, run 2026-12-10 (selections to be written into the frozen plan)

On the 50 discovery pairs, LARQL built from f04bba3eb (`larql 0.5.0 (commit f04bba3eba30966939c223151c28428fc103aca4, aarch64-apple-darwin)`, sha256 304efd3f…bde), by the rules above:
- target-attending heads: L5H5 (0.549), L5H1 (0.418), L10H6 (0.377), L9H9 (0.366), L9H6 (0.357); so **Lq = 4**;
- previous-token heads: L4H11 (0.992), L2H2 (0.530);
- duplicate-token head: L0H5 (0.597; L0H1, the pilot's, 0.448);
- random heads: L4H10, L4H2.

L5H5 and L5H1 match the induction heads expected; L10H6, L9H9 and L9H6 are reported as target-attending, function not established. The held-out run uses the CI-built pre-release binary (owner, as relayed by the LARQL session, 2026-12-10), once LARQL #918 and #919 are merged.
