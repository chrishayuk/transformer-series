# EXPLAINER-ATTENTION-001 · E4 protocol: direct addressing intervention (FIND)

**Status: FROZEN 2026-11-28, before any E4 run.** E4 is a separate follow-up registered
after E3 failed G6. E3's verdict stands and is not amended (`protocol-E3.md`).

**Objective:** change *where* an induction head retrieves from by changing only cached keys,
with the value rows at the intervened layer as computed. Then measure the addressing change
and, separately, the downstream prediction.

## 1. Pins

| Item | Value |
|---|---|
| Instrument | LARQL V3-INTERVENE-4 (`docs/v3-intervene-4-source-key.md`), commit and binary sha256 in the log |
| Backend, container, HF stack | as E2/E3 |
| Heads | from E2's frozen selection: L5H5 (primary), L5H1 (same layer), induction set I = {L5H5, L5H1, L6H9, L7H10, L7H2} |

## 2. Data (`e4/make_sets.py`, deterministic)

**R4: 50 random-token items, seeds 7000–7049, generated as E3's R.**
- Prompt: BOS + x₁..x₅₀ + x₁..x_j, j uniform in 5..49.
- d = 50 + j holds x_j. Source **s = j + 1** holds the correct next token x_{j+1}; its key
  says "the previous token was x_j".
- **Decoy s\*:** uniform over first-copy positions 2..50, excluding s−1, s, s+1.
  Its token x_{s\*} is the **decoy answer**.
- **Control position s\*\*:** the same rule, also excluding s\* and s\*±1.
- r₁ and r₂: tokens drawn from [1000, 50000) absent from the prompt.

**Key donors.** Each changes the token *before* a position, so that position's own key
changes. The capture is at that same position, per K3.
- `donor_erase`: token at s−1 ← r₁. The key at s no longer says "previous token x_j".
- `donor_redirect`: token at s\*−1 ← x_j. The key at s\* now says "previous token x_j".
- `donor_wrong`: token at s\*\*−1 ← r₂. A key change of the same kind, not pointing to x_j.

## 3. Arms (all `row: key`, `kind: replace`)

| Arm | Heads | Key rows replaced |
|---|---|---|
| A_erase | L5H5 | s ← donor_erase |
| A_redirect | L5H5 | s\* ← donor_redirect |
| **A_move** | L5H5 | both of the above |
| A_wrong (control) | L5H5 | s\*\* ← donor_wrong |
| B_move | L5H5, L5H1 | both, per head |
| C_move (multi-layer, descriptive) | I | both, per head |
| D_move (matched-head control) | a seeded random layer-5 head not in I | both |

## 4. Measures (at d)

- L5H5 weights **w(d→s)**, **w(d→s\*)**, **w(d→s\*\*)**; for B and C, the same for every
  intervened head.
- Margin M of the correct token x_{j+1} and ΔM = M_base − M_arm. logp of the decoy answer
  x_{s\*}. **Decoy switch:** top-1 = x_{s\*}.
- **Local invariance:** max |Δ| of weights at layers < 5, and of the layer-5 heads not
  intervened, vs base.
- **HF parity:** cached-key overwrite in HF (GPT-2's cached key is the projection, with no
  rotary encoding).

## 5. Gates (R4)

| Gate | Pass if |
|---|---|
| G1 integrity | local invariance max \|Δ\| = 0 exactly on every run; every declared row fired; no refusals |
| G2 addressing | A_move: L5H5 w(d→s\*) > w(d→s) in ≥ 40/50, and mean drop in w(d→s) ≥ 0.50 |
| G3 specificity | A_wrong: mean \|Δ w(d→s)\| < 0.05 and mean rise in w(d→s\*\*) < 0.05 |
| G4 reproducibility | HF max \|Δlogp\| ≤ 1e-3 on all intervened runs (≤ 5 failures) |

**E4 passes when G1–G4 pass.**

Reported regardless, with no gate:
- every arm's weights at s, s\* and s\*\*;
- ΔM, decoy switch rate and the top-1 breakdown;
- the A_erase / A_redirect decomposition;
- B and C per-head addressing;
- D_move.

A top-1 switch is **not** required for E4 to pass. The pre-registered claim is about
addressing; prediction effects are measured and reported as found.

## 6. Order

1. Instrument acceptance first (KP1–KP5 on GPT-2).
2. Generate R4.
3. Run.
4. Analyse once with the hashed `e4/analyse.py`.

## Log

- 2026-11-28 protocol frozen.
- 2026-11-28 pins:
  - LARQL `vindex3/intervene-3-source-value` @ `3d0f66a2f` (V3-INTERVENE-4, KP1–KP5 recorded); release `larql` sha256 `fbe4b6709068a88b696b8d31bdf90d0b2de096afcfa0d519028f46a4b01a8129`.
  - R4 sha256 `fbd841c8effe39cb2ebe0fe3d1a79496329cd3a4b991f5d172229526673c319c`.
  - Driver and analysis tested on a throwaway item T4 (seed 9997, not part of E4) only: HF ≤ 4.7e-4, local invariance 0.
  - `run.py`, `analyse.py` and the set are hashed in `e4/FROZEN.sha256` before launch.
- 2026-11-28 E4 R4 launched.
- 2026-11-28 **analysis amendment 1 (before any result was read).** The hashed `e4/analyse.py` raised a KeyError before printing or writing anything. It averaged per-head weights over the head set of the first item, but each item's seeded D head differs. Fix: average only heads present in every item. No gate, threshold or measure changed. The new hash is appended to `e4/FROZEN.sha256`; the original hash is kept above it.
- 2026-11-28 R4 complete (50 items, 350 intervened runs). Analysed once with amended `e4/analyse.py`. `e4/results-R4.json` sha256 `53b42f2a…`.

## E4 results (MEASURED, 2026-11-28)

**E4 PASSES: G1–G4.**

| Gate | Measured | Threshold | |
|---|---|---|---|
| G1 integrity | local invariance (layers < 5 and non-intervened layer-5 heads) max \|Δ\| **0.0** on all 350 runs; all rows fired; no refusals | = 0 | PASS |
| G2 addressing | A_move: L5H5 w(d→s\*) > w(d→s) in **50/50**; mean drop in w(d→s) **0.94** (0.951 → 0.010); mean w(d→s\*) 0.77 (from 0.000) | ≥ 40/50, ≥ 0.50 | PASS |
| G3 specificity | A_wrong: mean \|Δ w(d→s)\| **0.002**; mean rise at s\*\* **−0.0005** | < 0.05 | PASS |
| G4 reproducibility | HF max \|Δlogp\| **7e-4** over 350 runs, 0 over 1e-3, 0 top-1 disagreements | ≤ 5 over | PASS |

**All arms** (baseline: 50/50 correct, M 5.97; L5H5 weights s 0.951, s\* 0.000, s\*\* 0.001):

| Arm | ΔM | decoy top-1 | correct | other | L5H5 weight s / s\* / s\*\* |
|---|---|---|---|---|---|
| A_erase | 0.04 | 0 | 50 | 0 | 0.02 / 0.01 / 0.01 |
| A_redirect | 0.06 | 0 | 50 | 0 | 0.79 / 0.17 / 0.00 |
| **A_move** | **0.22** | **0** | **50** | 0 | **0.01 / 0.77 / 0.00** |
| A_wrong (control) | −0.00 | 0 | 50 | 0 | 0.95 / 0.00 / 0.00 |
| B_move (L5H5 + L5H1) | 1.32 | 0 | 50 | 0 | L5H1: 0.01 / 0.22 / 0.00 |
| C_move (5 heads, multi-layer, descriptive) | 9.96 | **17** | 15 | 18 | L6H9 0.01/0.72; L7H10 0.03/0.56; L7H2 0.08/0.25 |
| D_move (matched head) | 0.04 | 0 | 50 | 0 | 0.95 / 0.00 / 0.00 |

**Reading, kept to what was measured:**
1. **FIND is directly controllable through keys alone.** Swapping two cached keys moves L5H5's attention from the answer's position to a chosen decoy, in every item. The values at that layer are untouched, and every other layer-5 head is bit-identical. The same kind of key change at an unrelated position does nothing.
2. **Moving one head's attention does not move the answer.** A_move relocates 94% of L5H5's attention and the correct answer survives in 50/50 (ΔM 0.22). The two layer-5 heads together give 1.32 nats and still no top-1 change. This mirrors E3's value result: one head looking elsewhere, or reading something else, is not enough.
3. **Redirecting the induction set's addressing moves the answer to the decoy in 17/50** (C_move, descriptive; multi-layer, so layer 6–7 queries also see changed residuals).
4. **Erase and redirect differ.** Erasing s's key empties L5H5's attention from s but does not send it to s\* (0.01). Adding a matching key at s\* alone captures 0.17 while s keeps 0.79. The two compete; only both together move it.
- 2026-11-28 **commit-hash map (history rewrite, no code change).** Before PR #906 the LARQL branch's commit messages were rewritten to drop attribution trailers; the tree is identical (`git diff` empty). `ec01ca93a` → `e3ccf15bc` (V3-INTERVENE-3) and `3d0f66a2f` → `49f664f9f` (V3-INTERVENE-4). The pinned binary sha256s above are unchanged and remain the authoritative pins.
