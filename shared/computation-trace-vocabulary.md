# A shared vocabulary for computation traces (Q-LM and LARQL)

**Status:** proposal from the transformer series, 2026-11-28. Owner direction (2026-11-28):
- **Presentation and analysis vocabulary only.** It is not an architectural primitive for
  either engine. Q-LM's architecture is decided by its research, not by this series.
- **Native traces first, adapters downstream.** Each engine records the full truth of its own
  computation in its own terms. A separate adapter translates into this vocabulary for
  visualisation, and loses nothing from the native record. Q-LM's discrete successor read
  and GPT-2's weighted value mix are both "read" here; they are different computations
  and the native traces must keep that visible.

## Why

The series puts the same computational question to two engines:
- **Q-LM** is the construction lab: how could this be built?
- **LARQL** is the dissection lab: how does a trained transformer do it?

The visualisations, the interactive studies on chrishayuk.com and Creator OS's animation
need one structured format to read from both.

## Five operations

| Operation | Meaning | Q-LM (graph engine) | LARQL (transformer) |
|---|---|---|---|
| **address** | which earlier positions are selected, and how strongly | an operation's (q, k) match over earlier nodes, with lift or weight | a head's softmax weights over sources (`head_write.sources`) |
| **read** | what is taken from the selected positions | the operation's value type (`w`, `succ`, …) and the value read | the head's mixed value ctx_h, and per-source V rows |
| **transform** | a change of representation with no reference to other positions | conjunctions, class maps, decoders' feature maps | FFN, projections |
| **write** | what is added to the shared state, and where | a feature written into the working graph | `carrier_write` (the residual add) |
| **decode** | turning the state into a next-token distribution | identity, signed and mixture decoders | final norm + LM head (lens readout) |

Rules (from qlm DESIGN's observability rules, which apply to both):
- recording never changes computation;
- **activity is not contribution**; contribution needs a controlled intervention;
- events carry ids and positions, not prose.

## Event shape (JSON lines)

```json
{"engine":"qlm","run":"…","position":9,"op":"address","by":"w:w:succ",
 "query":{"token":"named"},"matches":[{"position":2,"token":"named","weight":0.97}]}
{"engine":"qlm","run":"…","position":9,"op":"read","by":"w:w:succ",
 "value_type":"succ","from":[{"position":2,"value":"Lily","weight":0.97}]}
{"engine":"qlm","run":"…","position":9,"op":"decode","by":"identity",
 "top":[{"token":"Lily","p":0.41}]}
```

LARQL already emits the transformer side:
- `head_write` → **address** (`sources`) and **read** (`norm`, `projection`);
- `carrier_write` → **write**;
- `readout` / `logits` → **decode**;
- `cache_row_intervened` marks an intervention on what a position is found by (`row: key`)
  or what it supplies (`row: value`).

A converter can emit this vocabulary from a LARQL record without changing LARQL.

## The golden trace the video needs (Q-LM side)

**Corrected 2026-11-28.** The first version used `… . the girl named`, querying from the
word "named". That is an induction-style self-match, which is **not** what Q-LM's records
show. Per WG-002 plan rev. 2: "At a sentence start, (w, w) addresses earlier 'named' nodes
and writes 'named'". The WG-001 rev. 2 results also say self-pairs alone add nothing.

Input: `a girl named Lily saw a cat .`, traced at the **start of the next sentence** (the
position after `.`, where WG-001's query is the sentence-start state). Two configurations
of the same (w, w) operation:

1. **Value = the addressed word (`w`), WG-001's write:** address finds the earlier
   "named" → the graph is written **named**.
2. **Value = the successor (`succ`), WG-002's first value projection:** the same address
   → the graph is written **Lily**.

The owner may substitute a real TinyStories sentence that shows the same behaviour. What
matters is that it is the recorded mechanism, not this wording. E1 part 2's toy
(`… the girl named` with previous-token keys) remains the transformer-side illustration and
is deliberately different.

This is the Q-LM counterpart of E1 part 2 (`EXPLAINER-ATTENTION-001/e1/reference.json`),
where keying by the previous token reads "Lily". The trace must come from a **pinned qlm
revision**, with the parity contract it passed, so the video shows a recorded run, not a
mock-up.

## First milestone for the qlm engine (folded into its planned `Trace` level; its owner schedules it)

The event shape above is the *adapter's* output, not a required native format.

1. Trace the actual working-graph addressing and retrieval: matched positions, weights,
   value type and retrieved content. Record decoder output where applicable.
2. Tracing must not change computation (qlm's own observability rule).
3. Deterministic, reproducible JSON output.
4. Trace correctness verified against the Python reference.
5. A pinned revision suitable for the video.

Out of scope for now:
- interrupting current modelling experiments;
- a comprehensive visualisation system;
- the shared framework as a prerequisite for publishing video 1, where one verified
  golden trace is enough.

Later: the companion interactive study lets the viewer switch the same example between
Q-LM, toy attention (E1) and GPT-2 (LARQL), each from verified traces.

Only verified capabilities are used on screen. No contextual HMM, signed decoder or later
transformations unless they are verified by the time of the script.
