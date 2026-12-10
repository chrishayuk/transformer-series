# EXPLAINER-REPRESENTATION-002 · protocol for E3 (name recall) and E6 (is the name's identity in its vector?)

**Status: FROZEN 2026-12-09, before any run of these scripts.** Hashes: `FROZEN-E3-E6.sha256`. Public wording (2026-12-10): references to unpublished internal results were removed from this file and the name list's source note; the measurement definitions, scripts and figures are unchanged from the version frozen before the run.

Model pins as `protocol.md`: `bc` and `fr` through the `qlm` Python package, engine revision recorded per run (pinned: e955b97). Inference only.

## E3 · the 54-name test, as a saved script

Design: Q-LM's NAME-RECALL-001 (frozen 2026-11-30), unchanged: the 54 names and five frames in `data/name-recall-001.json`. For each checkpoint (bc, fr), each arm, each frame f and name N:

- **A0 (as fitted):** `model.logit_parts(text, names)`.
- **A2 (attention forced onto X):** the same with `attend=` X's position. This is the best any key could do with the model's values and readout.

Quantities:
- S(N) = read(N) − mean read(other names), averaged over frames; mean over names with a 95% bootstrap interval (10,000 resamples, seed 0);
- top(f, N) = N has the highest full logit among the 54 names; **swap** = share of names that are top in ≥ 3 of 5 frames;
- for A0, the attention weight on X (`model.attention(text)`), median and mean over the 270 frames;
- for A2, the median gap between N's full logit and the best other name's.

**What it must reproduce** (earlier runs of the same test on the same published checkpoints): fr A0 S +0.017 [−0.101, +0.138], swap 1/54, median attention on X 0.027; fr A2 top name 0/54, S ≈ +0.49, median gap ≈ 3.3 logits. Any difference beyond print precision is reported, not explained away.

## E6 · is the name's identity in its vector, or just not used?

What attention reads of an earlier word is its value row, which in fr equals its word vector (`model.values(w) == model.embed(w)`, checked). The readout is linear in the read. So for each name N, the read's push on every word is W·e(N), computed as `readout(state(c, e(N), roles)) − readout(state(c, 0, roles))` (independent of c and roles by linearity; checked against `logit_parts(..., attend=)`).

Write e(N) = μ + r(N), where μ is the mean of the 54 name vectors (the shared "a name" part) and r(N) the name's own part.

- **I1 (present):** (a) the rank of the 54 × 64 matrix of name vectors, and of the centred r's; (b) for each N, cos(e(N), μ) and ‖r(N)‖ / ‖e(N)‖; (c) descriptive: for each N, the other name whose r is nearest by cosine. Linearly distinct vectors are the necessary condition for any linear readout to tell the names apart.
- **I2 (used, whole vector):** for each N, among the 54 names, is N the top of W·e(N)? Count; and S_W(N) = (W·e(N))_N − mean over M ≠ N of (W·e(N))_M.
- **I3 (used, identity part only):** the same with W·r(N): count of names that are top, and mean S over names with a bootstrap interval as E3.
- **I4 (scale):** the spread, over names M, of (W·μ)_M (the shared push, which favours common names) against the mean self-push of I3.

**Registered readings:**
- *Identity present* if the rank of the r's is 53 (the most it can be after centring 54 vectors) and every ‖r(N)‖ / ‖e(N)‖ is above 0.1 (at least a tenth of the vector is name-specific).
- *Identity used* if, in I3, N is the top name for ≥ 50% of names, and the I3 interval excludes 0.
- Expected (registered before running): present, not used: the readout rewards the shared "a name" direction and its per-name prior, not the name-specific part.

Not claimed: what a different readout *would* do. "Present" here means linearly distinct in the vector, the necessary condition for any readout; it is not a decoding experiment on unseen names.
