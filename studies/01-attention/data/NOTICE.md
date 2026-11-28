# Data in this folder

| File | What | Terms |
|---|---|---|
| `qlm-model.json` | Q-LM's WG-001 (w, w) model: an 8,526-word vocabulary, 256 word classes, unigram probabilities and a learned lift table of 40,182 pairs, exported by `python/export_qlm_model.py` with qlm's Python bindings from the same data and settings as the published golden trace | Derived from **TinyStories** (Eldan & Li, 2023, `roneneldan/TinyStories`), licensed **CDLA-Sharing-1.0**; this derived data is shared under the same licence, with this attribution. The SHA-256 of every source data file is recorded inside the file. |
| `qlm-golden-find-not-read.json` | The native Q-LM trace published with qlm release `trace-golden-v1` (https://github.com/chrishayuk/qlm/releases/tag/trace-golden-v1) | As published with qlm (Apache-2.0); it embeds values derived from TinyStories (CDLA-Sharing-1.0). |

The code in this repository is Apache-2.0 (`LICENSE`).
