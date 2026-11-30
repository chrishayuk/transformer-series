# Data in this folder

| File | What | Terms |
|---|---|---|
| `qlm-model.json` | Q-LM's WG-001 (w, w) model: an 8,526-word vocabulary, 256 word classes, unigram probabilities and a learned lift table of 40,182 pairs, exported by `python/export_qlm_model.py` with qlm's Python bindings from the same data and settings as the published golden trace | Derived from **TinyStories** (Eldan & Li, 2023, `roneneldan/TinyStories`), licensed **CDLA-Sharing-1.0**; this derived data is shared under the same licence, with this attribution. The SHA-256 of every source data file is recorded inside the file. |
| `qlm-golden-find-not-read.json` | The native Q-LM trace published with qlm release `trace-golden-v1` (https://github.com/chrishayuk/qlm/releases/tag/trace-golden-v1) | As published with qlm (Apache-2.0); it embeds values derived from TinyStories (CDLA-Sharing-1.0). |
| `qlm-bc-dev-select.txt` | 2,000 TinyStories sentences: lines 1001–3000 of Q-LM's prepared dev split (`data-ts/dev.txt`, sha256 `f15607e5…`), on which panel 05's parity with the `qlm` command is measured (`qlm-bc-parity.json`). **Changed** from the source, as the file's first lines also say: lower-cased, split into sentences and tokens (q-lm `tools/ts_prep.py`), sentences of 2 to 40 tokens kept, words outside the 8,525-word vocabulary written `<unk>` | From **TinyStories** (Ronen Eldan and Yuanzhi Li, 2023, https://huggingface.co/datasets/roneneldan/TinyStories, arXiv:2305.07759), licensed **CDLA-Sharing-1.0**; published here under the same, unmodified agreement, with this attribution. |

**CDLA-Sharing-1.0** (Community Data License Agreement – Sharing, Version 1.0): https://cdla.dev/sharing-1-0/. Data in this folder that came from TinyStories is published under that agreement, unmodified and with no further restrictions. Its section 3.1 asks that changed data files carry prominent notices of the change and that credit to the data provider be preserved; section 3.3 asks for the agreement's name and/or a hyperlink to it. This file and the notice lines at the top of `qlm-bc-dev-select.txt` do both.

The code in this repository is Apache-2.0 (`LICENSE`).
