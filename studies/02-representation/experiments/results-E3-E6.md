# EXPLAINER-REPRESENTATION-002 · E3 and E6 results

Run 2026-12-09 under `protocol-E3-E6.md` (frozen at commit 9269fc5, before any run). Engine e955b97. Raw output: `e3/out/`, `e6/out/`.

## E3 · the 54-name test (NAME-RECALL-001, unchanged)

| Checkpoint, arm | S [95% CI] | name is top (of 270 frames) | swap (top in ≥ 3 of 5 frames) | median gap to best other name | attention on the name (median / mean) |
|---|---|---|---|---|---|
| bc, as fitted | +0.028 [−0.078, +0.137] | 2.2% | 1 / 54 | −3.98 | 0.060 / 0.070 |
| bc, attention forced onto the name | +0.437 [+0.004, +0.905] | 5.6% | 3 / 54 | −4.35 | (1, forced) |
| fr, as fitted | +0.017 [−0.101, +0.138] | 1.9% | 1 / 54 | −3.55 | 0.027 / 0.041 |
| fr, attention forced onto the name | +0.491 [+0.193, +0.808] | **0%** | **0 / 54** | −3.31 | (1, forced) |

**Reproduces** every registered figure: NAME-RECALL-001's bc S (+0.028 [−0.078, +0.137]) and top rate (2.2%); the earlier figures for fr (S +0.017 [−0.101, +0.138], swap 1/54, median attention 0.027); and for forced fr (0/54, S +0.49, median gap 3.3). Neither model recalls which name. Forcing attention onto the name helps (S rises) but doesn't make it the answer.

## E6 · is the name's identity in its vector, or just not used?

What attention reads of an earlier word is its word vector (checked: `values == embed`), and fr's readout is linear in the read (checked against `logit_parts`).

| Reading | Result |
|---|---|
| I1 · rank of the 54 name vectors / of their deviations from the average name | 54 / **53** (the maximum) |
| I1 · cosine of each name vector to the mean name (min / median) | 0.44 / 0.91 |
| I1 · the deviation's share of each vector's length (min / median / max¹) | **0.29 / 0.41** / 1.00 (teddy) |
| I2 · whole vector through the readout: name is top / S | 0 / 54; +0.49 [+0.19, +0.81] |
| I3 · the deviation alone: name is top / S | 3 / 54; **+0.49 [+0.33, +0.67]** |
| I4 · shared "a name" push: spread over names (SD) / largest | **0.94** logits / max +2.75, jill +2.43, sue +2.31, sammy +2.25, timmy +1.95 |

¹ The maximum is not in the frozen script's output. It was computed afterwards with the same definition (‖E − mean‖ / ‖E‖, engine e955b97); lily's is 0.39. It is a ratio of vector norms, not a share of information.

**Registered readings:** identity present: **yes**. Identity used (name top for ≥ 50% and the CI excludes 0): **no**.

What it shows:
1. **High similarity is not missing identity.** Names sit close together (median cosine to the mean name 0.91), but removing the average name leaves a sizeable deviation in every vector: its length is at least 0.29 of the vector's (median 0.41, maximum 1.00 for teddy; a ratio of norms, not a share of information). The 54 centred vectors span 53 independent directions, the maximum possible after centring (they sum to zero). A readout *could* tell all 54 apart. The deviation is name-specific information, not necessarily a pure identity code.
2. **The readout hears it, faintly.** The deviation pushes its own name up by +0.49 logits on average, an interval clear of 0. So it isn't ignored.
3. **The shared part shouts over it.** The "a name comes next" push varies by 0.94 logits from name to name (common names like max are favoured by up to +2.75). That's about twice the identity push, so the right name comes out top for 3 of 54 even when only the deviation is read.
4. **Represented is not used well.** The name-specific information is used, in that it contributes a real push (point 2), but that contribution is overwhelmed. The ranks here are the read's push ranked among the 54 names, not the model's full next-word prediction. This is a contributing mechanism, not a full account of name recall. The Lily failure has two layers: attention seldom lands on her (E3, 0.027), and when it does, the readout's per-name preferences drown the half-logit that says "Lily".

Not claimed: what a differently trained readout would do (no readout refit was run here); anything about GPT-2.

Note: in I2 and I3 the mean S is identical by construction (the shared push cancels in S averaged over names); they differ in the per-name values, the interval and the top count. I2's S equals E3's forced-fr S, as it must (forced attention reads exactly the word vector).
