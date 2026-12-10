# 02 · Representation: a word is not its representation

Episode two of the transformer series ("Why AI Needs More Than Word Embeddings"). A static word vector says who a word is; a contextual representation adds what it is doing here. This study builds word vectors from co-occurrence counts, measures Q-LM's context-dependent role, and (to come) follows a word's representation through GPT-2's layers with LARQL.

| Part | Where | Status |
|---|---|---|
| E1 · word vectors from the company a word keeps | `python/embeddings.py` (toy, typed in the video), `experiments/e1/` (FR's word vectors) | done |
| E2 · same word, two jobs | `experiments/e2/` | done: gate passed, 6 of 6 |
| E3 · the 54-name test on bc and fr, as fitted and with attention forced onto the name | `experiments/e3/` | done: reproduces NAME-RECALL-001; neither recalls which name |
| E6 · is a name's identity in its vector? | `experiments/e6/` | done: name-specific information is present (the deviation from the average name), contributes +0.49 logits to the right name, overwhelmed by a shared name prior (spread 0.94) |
| E4 · GPT-2 residual stream | LARQL | protocol draft (`experiments/protocol-E4-draft.md`); needs a LARQL release |
| Interactive study | `web/` | four panels (below) |

## The interactive study (`web/`)

Open `web/index.html` through any static server (`python3 -m http.server -d web`). `?panel=` picks panels.

| Panel | What runs |
|---|---|
| 01 `company` · the company a word keeps | **Live.** `python/embeddings.py`'s recipe (counts, PPMI, SVD) in JavaScript (`web/compute.js`), on sentences you can edit |
| 02 `learned` · what my model learned | **Live.** Nearest neighbours over Q-LM FR's real word vectors (`web/fr-embed.f32`), any word in its vocabulary |
| 03 `play` · same word, different job | **Recorded** from FR: E2's sentences, role vectors and next words; similarities recomputed in the page |
| 04 `identity` · similarity is not identity | **Recorded** from FR: E6's per-name parts and readout pushes |

`python3 web/export.py` writes `web/data.json` and `web/fr-embed.f32` from the model; `tests/verify.mjs` checks the page's arithmetic against Python's numbers.

Protocols: `experiments/protocol.md` (frozen before running; hashes in `experiments/FROZEN.sha256`). Results: `experiments/results.md`, `experiments/results-E3-E6.md`.

Run the tests with `tests/run.sh`. The E1 and E2 experiments need `qlm` (the Python package of chrishayuk/qlm) and the published `fr` checkpoint:

```sh
python3 experiments/e2/run.py
python3 experiments/e1/fr_neighbours.py
```
