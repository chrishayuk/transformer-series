# transformer-series

Executable studies for a video series that asks one question:

**Can we reproduce the computational capabilities of modern language models without conventional neural-network architectures or end-to-end backpropagation?**

Each study takes one mechanism inside a transformer, builds it from first principles, runs it, and investigates how a real trained model does it. Where an alternative exists, it is built too, in [Q-LM](https://github.com/chrishayuk/qlm), a language model that learns with statistical estimation and local optimisation, one operation at a time, rather than as one network trained end to end. It is not gradient-free: its attention is fitted with a local gradient, as the first video shows. Trained models are investigated with [LARQL](https://github.com/chrishayuk/larql).

The research is public. The conclusions are provisional. The claims follow the evidence.

**Following the video *I Rebuilt AI Attention to Understand How It Works*?** Every step, with what you should see, is in [`studies/01-attention/REPLICATE.md`](studies/01-attention/REPLICATE.md), and the samples to run are in [`studies/01-attention/video/`](studies/01-attention/video/). No git needed: [download everything as a zip](https://github.com/chrishayuk/transformer-series/archive/refs/heads/main.zip).

Just want the video's code? It is also on its own, in [chrishayuk/attention-video](https://github.com/chrishayuk/attention-video).

| Study | Mechanism | Status |
|---|---|---|
| [01 · attention](studies/01-attention/) | Finding is not reading: queries and keys, values | interactive study, experiments E1–E4 |

## What lives where

| Repository | Responsibility |
|---|---|
| `chrishayuk/qlm` | the alternative language-model engine |
| `chrishayuk/larql` | transformer inference and investigation |
| `chrishayuk/transformer-series` | educational implementations, experiments and interactive studies (this repository) |
| chrishayuk.com | the published notebooks and playgrounds |

Code: Apache-2.0. Data derived from TinyStories: CDLA-Sharing-1.0 (see each study's `data/NOTICE.md`).
