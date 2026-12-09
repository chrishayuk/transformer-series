# EXPLAINER-REPRESENTATION-002 · E4 protocol (DRAFT, not frozen)

**Status: DRAFT 2026-12-09.** Scope for the GPT-2 residual-stream investigation. It is frozen (hashes, commit) after the discovery set has fixed the heads and layers, and **before** the held-out confirmation run. Nothing here is a result. Earlier single-sentence pilots (n = 1 each) shaped the design only; they are not results.

## Questions (owner, 2026-12-09)

| | Question | Main measurement |
|---|---|---|
| Q1 | Where does the contextual distinction ("named" vs "called" before the name) first become measurable? | `COMPARE RESIDUAL` at the name's position, layer by layer, against a noise floor |
| Q2 | Does the name's identity stay recoverable across layers? | the same position with a different name (Lily vs Mary, same context); a per-layer lens (needs `LENS`) |
| Q3 | Do changes to representations cause predictable changes in recall? | patches from a matched donor, each reported as a share of the full donor effect |
| Q4 | Is what's needed to recall the name spread over several positions and heads? | the share table over positions × layers × heads, with a positive control that recovers 100% |

We don't force a single-vector explanation: Q4 is a registered reading, not an assumption.

## Instrument

LARQL, GPT-2 small (`models/gpt2.vindex3`, as episode one), reference backend, one `larql lql` session per pair driven by a harness. Statements (branch `lql/residual-statements`, not yet merged or released): `COMPARE RESIDUAL`, `PREVIOUS TOKEN`, `CAPTURE RESIDUAL` / `WITH RESIDUAL`, `CAPTURE HEAD OUTPUT` / `WITH OUTPUT` / `WITH ZERO HEAD`, and 0.5.0's `CAPTURE KEYS|VALUES`, `INFER … PROBE … WATCH`. Every number in the frozen run comes from the LARQL **release** build, each statement checked bit for bit against `vindex3 observe`.

## Sentences

Two girls, one cue. Template (all single GPT-2 tokens, so positions match across every variant):

> `Once there was a girl named {A} and a girl called {B}. Every day, the girl named`

- **Target** A (the name after the matching predecessor). Counterbalanced: half the pairs put the `called {B}` clause first. A second query, `… the girl called`, targets B: a check that it's the predecessor match, not "named" itself.
- **Donor** for every patch: the same sentence with `named` and `called` swapped in the clauses, so A's predecessor becomes "called". Same tokens elsewhere, same positions.
- **Floor:** the same sentence with only the opening token changed (`Once` → `Then`), far from the name.
- **Identity pair (Q2):** the same sentence with A replaced by another name.
- **Names:** single-token capitalised girls' names (pilot: Lily, Mary, Anna, Emma, Sarah, Kate; the pool is extended and each name's tokenisation checked by the generator before freezing). Pairs (A, B) drawn without replacement by a fixed seed: **discovery** 50 pairs (seed 1000), **held-out** 50 disjoint pairs (seed 2000, sealed until the frozen plan exists).

## Measurements per pair

- p(A) and log p(A) − log p(B) at the final position (`INFER … PROBE`).
- Induction heads' weight on A (`WATCH (…) SOURCE`): the heads are chosen on the discovery set (`INDUCTION`), expected to include episode one's L5H5, L5H1, L6H9, L7H10, L7H2.
- Q1: `COMPARE RESIDUAL base, donor AT POSITION a` (a = A's position), sites `residual`, `attention.write`, `ffn.write`, all layers: ‖a − b‖ and cosine. The same for base vs floor. **Raw residual cosine is never the headline** (GPT-2's outlier dimensions keep it ≥ 0.99).
- Q2: `COMPARE RESIDUAL base, identity AT POSITION a`; with `LENS` (when built), the rank of A's token at A's position and at the final position, per layer.
- Q3 arms, each as the share of the full effect, share = (base − patched) / (base − donor) on log p(A) − log p(B):
  1. residual at A's position from the donor, after each layer 0–6;
  2. residual at the predecessor's position (a − 1), after each layer 0–11;
  3. layer-0 keys and values at a − 1 (all heads; then the duplicate-token head alone, chosen on discovery);
  4. 2 + 3 together after layer 0 (**positive control: must reproduce the donor exactly**, share 1.000);
  5. previous-token heads' outputs at A's position (`WITH OUTPUT` from the donor; and `WITH ZERO HEAD`), heads chosen on discovery with `PREVIOUS TOKEN` on random tokens and on these sentences (pilot: L4H11, L2H2).
- **Controls** (positions and heads drawn by the harness with a seed fixed in the frozen plan): the same patch at a random other position; the same patch after layer 8 (after the induction heads have read); random heads, the same count as arm 5.

## Readings (to freeze with the plan)

- **Q1:** the first layer at which the median (over pairs) ‖base − donor‖ at A's position exceeds 2 × the median floor, for each site.
- **Q2:** identity is recoverable at layer l if ‖base − identity‖ at A's position stays above 2 × the floor at l (and, with `LENS`, A's rank at A's position).
- **Q3:** an arm "moves recall" if its share's 95% bootstrap interval over the 50 held-out pairs excludes 0 and its random-position and random-head controls' intervals don't exceed it.
- **Q4:** "distributed" if no single position × layer arm reaches a share of 0.5 while the positive control reaches 1.000; "concentrated" if one arm alone reaches ≥ 0.8. Otherwise "mixed", reported as such.
- Every arm reported, whatever it shows. The on-screen example is labelled as selected, with its rate ("k of 50").

## Release work this needs (LARQL)

1. The `lql/residual-statements` work (in progress) reviewed and merged.
2. `LENS <prompt> AT POSITION <n> [PROBE …]` (Q2 and the per-layer answer view). Not built.
3. A JSON output mode for `larql lql`, so the harness never scrapes printed tables. Not built.
4. Parity tests: each statement against `vindex3 observe`, bit for bit; captures round-trip through `EXPORT`/`IMPORT`.
5. Release binaries (macOS arm64, Linux, Windows); `larql/gpt2` unchanged. Cut when the owner says, after the held-out run is pinned on the release build.

A centred cosine is not needed: the readings use ‖a − b‖ and the write sites.
