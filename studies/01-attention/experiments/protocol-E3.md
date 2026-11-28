# EXPLAINER-ATTENTION-001 · E3 protocol: separating FIND from READ by intervention in GPT-2 small

**Status: FROZEN 2026-11-28, before any E3 run.** The 1-sequence pilot in brief §11 informed
the arm set. It is not part of E3 and is not reused. Amendments follow the owner review of
2026-11-28: arms A–D, local vs baseline invariance, natural-word arm with absent donors,
margins and switches, and no retrospective selection.

## 1. Pins

| Item | Value |
|---|---|
| Instrument | LARQL `larql-gpt2` branch `vindex3/intervene-3-source-value` @ `ec01ca93a`, V3-INTERVENE-3 (VP1–VP5 recorded in `docs/v3-intervene-3-source-value.md`); binary sha256 in the log below |
| Backend | `reference` |
| Container, HF parity stack | as E2 (`protocol-E2.md` §1) |
| Heads (from E2's frozen `selection.json`, discovery only) | Induction set **I** = L5H5, L5H1, L6H9, L7H10, L7H2; previous-token head **P** = L4H11 |

## 2. Data (`e3/make_sets.py`, deterministic; hashes in the log)

**R, random tokens (50 sequences, seeds 5000–5049).**
- Generated as in E2: BOS + x₁..x₅₀ + x₁..x₅₀, ids drawn without replacement from [1000, 50000).
- Truncate at destination d = 50 + j, with j uniform in 5..49 (seeded).
- The correct next token is x_{j+1}, held at source **s = j + 1**.
- Donor token: uniform from [1000, 50000), **not in the prompt**.

**W, natural words (50 sequences, seeds 6000–6049).**
- Words come from `e3_word_pool.json`: 96 words GPT-2 encodes as one token each, with a
  leading space.
- Draw 8 distinct words w₁..w₈ and k uniform in 1..6.
- Prompt: BOS + w₁..w₈ + w₁..w_k (space-separated words, no punctuation).
- The correct next token is w_{k+1}, at source **s = k + 1**.
- Donor: a pool word **not in the prompt**.

## 3. Runs per sequence

Every run uses `--heads --heads-top-k N --logprobs-out`.
- `base`: the prompt.
- `donor_s`: the prompt with the token at s replaced by the donor; captures the V rows at s
  for every head named below.
- `donor_s2`: the same at a control position s′, uniform over first-copy positions excluding
  {s−1, s, s+1} and BOS.

Value-row arms (V3-INTERVENE-3, at source s unless stated). Transplant replaces a head's row
with `donor_s`'s row; zero zeroes it.

| Arm | Heads | Kinds |
|---|---|---|
| A | L5H5 | transplant, zero |
| B | L5H5, L5H1 (same layer) | transplant, zero |
| C | all of I | transplant, zero |
| D_A / D_B / D_C | matched controls: per sequence, a seeded random sample of heads not in I ∪ {P} with the same per-layer counts as A / B / C | transplant, zero |
| C_pos | the heads of I at s′, rows from `donor_s2` | transplant |
| E3c | P's row at **s−1** (what the previous-token head reads when it builds s's key) | zero |
| E3c_ctrl | a seeded random layer-4 head with discovery previous-token score < 0.3, at s−1 | zero |

E3c is an **upstream circuit intervention**, not a K-only edit. It changes what P writes at s,
which forms the keys of later layers at s, and anything else that reads those positions.

## 4. Measures (final position d)

- **Margin** M = logp(correct) − max_{t ≠ correct} logp(t); **ΔM = M_base − M_arm**, so
  positive means the arm hurt the correct answer.
- logp(correct), logp(donor), and top-1 (correct / donor / other).
- **Switch:** top-1 = donor.
- **Addressing:** L5H5's weight from d to s.
- **Local invariance (integrity):** max |Δ| between arm and base weights, over all heads and
  positions at layers ≤ the lowest intervened layer (4 for E3c, 5 otherwise).
- **Baseline invariance (descriptive):** the same at layers above it, *including the
  intervened heads in layers 6–7 for arm C*. These may move; that is not a failure.
- **HF parity:** every intervened run repeated in HF (cache overwrite, `e3/vp4_hf_value_row.py`
  logic), max |Δlogp| over the vocabulary.

## 5. Gates

All gates are on set R. Set W is a replication on natural text and is reported against the
same criteria, but it does not gate.

| Gate | Pass if |
|---|---|
| G3 integrity (instrument) | local-invariance max \|Δ\| = 0 exactly on every arm run, and each run's receipt shows every declared value row fired |
| G4 causality | arm C transplant mean ΔM ≥ 2.0 nats |
| G5 specificity | arm C transplant mean ΔM > mean ΔM of D_C transplant and of C_pos, and ΔM_C > ΔM_DC in ≥ 40/50 sequences and ΔM_C > ΔM_Cpos in ≥ 40/50 |
| G6 addressing dissociation | E3c lowers L5H5's weight d→s by a mean ≥ 0.20, and its drop exceeds E3c_ctrl's in ≥ 40/50. Arms A–C leave it unchanged (by construction; reported as integrity) |
| G7 reproducibility | every intervened run's HF parity max \|Δlogp\| ≤ 1e-3 (more than 5 failures in R fails the instrument) |

E3 passes when G3–G7 all pass.

Reported regardless, with no gate:
- every arm's mean and median ΔM, switch rate and top-1 breakdown, for both kinds and both
  sets;
- A and B against D_A and D_B;
- transplant against zero;
- baseline accuracy;
- the W results.

**Illustrative examples for the video** may be chosen only after all of E3 is analysed, only
from W or R runs as recorded, and must be labelled as selected examples, alongside the
population numbers.

## 6. Order

1. Generate the sets.
2. Run R and W.
3. Analyse each once.
4. Report every gate, pass or fail.

## Log

- 2026-11-28 protocol frozen.
- 2026-11-28 pins: LARQL `ec01ca93a`, release `larql` sha256 `bf684976f41c9d128d46551b962ea3497f7a218eca5046031be21c5a22189b31`. Sets R sha256 `e1616ec6fcbe3f95c9c7c1df7b147186f39e5ea90ae5ae8c69d3ae00e0355913`, W `8f7734ca920d2feab81174d14beca6d7598802d549c09bc025a61d363fa9df78`. Frozen file hashes in `e3/FROZEN.sha256`. The driver was tested on a throwaway set T (seeds 9999/9998, not part of E3): local invariance 0, HF ≤ 4.9e-4, all declared rows fired.
- 2026-11-28 E3 R and W launched.
- 2026-11-28 `e3/analyse.py` written and hashed into `e3/FROZEN.sha256` while E3 was running, before any R or W result was read (smoke-tested on throwaway set T only).
- 2026-11-28 R and W complete (50 + 50 items, 1,500 intervened runs, 0 failures). Analysed once each with the hashed `e3/analyse.py`. Results: `e3/results-R.json` sha256 `245bd36c…`, `e3/results-W.json` sha256 `0c6b6ba1…`.

## E3 results (MEASURED, 2026-11-28)

**E3 FAILS as pre-registered: G6 fails. G3, G4, G5 and G7 pass.**

| Gate (set R) | Measured | Threshold | |
|---|---|---|---|
| G3 integrity | local-invariance max \|Δ\| **0.0** on all 750 runs; every declared row fired; no refusals | = 0 | PASS |
| G4 causality | arm C transplant mean ΔM **16.52 nats** (median 18.18) | ≥ 2.0 | PASS |
| G5 specificity | C 16.52 vs D_C 0.06 vs C_pos −0.01; C > D_C in **49/50**, C > C_pos in **49/50** | ≥ 40/50 | PASS |
| G6 addressing | E3c lowers L5H5 d→s weight by a mean of **0.031** (median 0.014; > 0.2 in 2/50); exceeds its control in 41/50 | mean ≥ 0.20 | **FAIL** |
| G7 reproducibility | HF max \|Δlogp\| **8e-4** over 750 runs, 0 over 1e-3, 0 top-1 disagreements | ≤ 5 over | PASS |

**Arm outcomes on R** (baseline: 50/50 correct, mean margin 6.08 nats, L5H5 d→s weight 0.957):

| Arm | mean ΔM | switch to donor | still correct |
|---|---|---|---|
| A transplant (L5H5) | 0.10 | 0 | 50 |
| B transplant (L5H5 + L5H1) | 0.55 | 0 | 50 |
| **C transplant (5 induction heads)** | **16.52** | **32** | **4** (14 other) |
| C zero | 3.93 | 0 | 35 |
| D_A / D_B / D_C transplant | 0.02 / 0.04 / 0.06 | 0 | 50 |
| C_pos transplant (wrong position) | −0.01 | 0 | 50 |
| E3c (zero L4H11 at s−1) / control | 0.04 / 0.01 | 0 | 50 |

**Replication on W (natural words, does not gate)** (baseline 46/50 correct, mean margin 2.36):
- C transplant ΔM 3.05; switch 8/50; still correct 19; other 23.
- C zero ΔM 1.78.
- A 0.13; B 0.38; all controls ≤ 0.06.
- G3, G4, G5, G7 criteria met; G6 not met (E3c drop 0.004).

**Baseline invariance in arm C (descriptive):** the intervened layer-5 heads' rows are unchanged (0.0). The intervened layer 6–7 heads' rows at d do move. The mean per-head max change is 0.02–0.05 on R and 0.04–0.10 on W, with single rows up to 0.38 and 0.39. For arm C, "same attention" is exact only at layer 5.

**Reading, kept to what was measured:**
1. **READ is causal and specific, but distributed.** Replacing what one source position supplies to the five induction heads moves the answer on R (64% to a donor token absent from the prompt). The same change to five random heads, or at the wrong position, does nothing. One head (A) or the two layer-5 heads (B) never changed a top-1.
2. **Replacing beats removing.** C zero (3.9 nats, 0 switches) is far weaker than C transplant (16.5). The heads' read is not just necessary signal; its content steers the answer.
3. **FIND was not disrupted by this intervention.** Removing what the strongest previous-token head reads at s−1 left L5H5's addressing almost intact. The pre-registered upstream route was not enough to show the other half of the dissociation. Not established: whether addressing is redundant across previous-token heads, carried by other features of s's key, or needs a direct K intervention.
4. **Natural text is harder to redirect** (W switch rate 16% vs 64% on R, with smaller baseline margins and stronger priors).
- 2026-11-28 **commit-hash map (history rewrite, no code change).** Before PR #906 the LARQL branch's commit messages were rewritten to drop attribution trailers; the tree is identical (`git diff` empty). `ec01ca93a` → `e3ccf15bc` (V3-INTERVENE-3) and `3d0f66a2f` → `49f664f9f` (V3-INTERVENE-4). The pinned binary sha256s above are unchanged and remain the authoritative pins.
