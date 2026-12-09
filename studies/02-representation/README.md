# 02 · Representation: a word is not its representation

Episode two of the transformer series ("Why AI Needs More Than Word Embeddings"). A static word vector says who a word is; a contextual representation adds what it is doing here. This study builds word vectors from co-occurrence counts, measures Q-LM's context-dependent role, and (to come) follows a word's representation through GPT-2's layers with LARQL.

| Part | Where | Status |
|---|---|---|
| E1 · word vectors from the company a word keeps | `python/embeddings.py` (toy, typed in the video), `experiments/e1/` (FR's word vectors) | done |
| E2 · same word, two jobs | `experiments/e2/` | done: gate passed, 6 of 6 |
| E3 · the 54-name test on FR | Q-LM's NAME-RECALL-001 | pending |
| E4 · GPT-2 residual stream | LARQL | pending a LARQL release |
| Interactive panel | `web/` | pending |

Protocol: `experiments/protocol.md` (frozen before running; hashes in `experiments/FROZEN.sha256`). Results: `experiments/results.md`.

Run the tests with `tests/run.sh`. The E1 and E2 experiments need `qlm` (the Python package of chrishayuk/qlm) and the published `fr` checkpoint:

```sh
python3 experiments/e2/run.py
python3 experiments/e1/fr_neighbours.py
```
