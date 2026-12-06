# 01 · Attention: finding is not reading

Attention does two separate jobs. Queries scored against keys decide **where** to look; values decide **what is read** from there. This study builds that from first principles, runs Q-LM, whose explicit, separately learned operations needed the same split, and tests it inside GPT-2.

**Run everything from the video yourself:** [`REPLICATE.md`](REPLICATE.md), with the files in [`video/`](video/). The video's finished code is also on its own in [chrishayuk/attention-video](https://github.com/chrishayuk/attention-video).

## The interactive study (`web/`)

Open `web/index.html` through any static server (`python3 -m http.server -d web`), or see it on chrishayuk.com at `/demos/attention`. Five panels:

| Panel | What runs |
|---|---|
| 01 Find, then read | **Live.** `rust/src/main.rs`'s `attention` and `softmax`, compiled to WebAssembly (`findread.wasm`), on three hand-made facts |
| 02 Find by one thing, read another | **Live.** The same function on a sentence, keyed by each word or by the word before it |
| 03 Q-LM | **Live.** Q-LM's real working graph (`qlm-graph` at release `trace-golden-v1`) with WG-001's lift table (`data/qlm-model.json`), learned by counting word pairs: no gradients. Type your own sentence |
| 04 GPT-2 | **Recorded.** LARQL runs of GPT-2 small, replayed (`web/gpt2-recorded.json`): value-row and key-row interventions on five induction heads. Nothing runs GPT-2 in the browser |
| 05 Learned attention (`?panel=learned`) | **Live.** Q-LM's block engine (`qlm-block` at qlm `aa0c986`) on checkpoint ATTENTION-SCALE-001 BC-100k (f64, 14.4 MB), checked against the hashes in `web/learned.json`. Its operations are explicit and fitted separately: the attention relevance with local gradients, in alternating rounds, not end-to-end backpropagation. Generation, and one prediction stage by stage: where to look, the softmax weights, what is read, how it is used, and the prediction recomputed without the read. A sentence-level model: one sentence at a time. **The checkpoint is not published yet**, so the panel runs only where a developer has a local copy (below) |

The page shows the functions it runs, cut from the compiled source at build time (`web/source.json`).

Panel 05 answers as `qlm block generate` and `qlm block explain` do: the same engine, the command's tokenizer, splitmix64 generator and printout (`rust/src/learned.rs`). Its numbers are not bit-identical to the native command: over the 2,000 dev sentences in `data/qlm-bc-dev-select.txt` the largest per-token difference is 1.6e-14 bits (2.8e-15 in probability), and on 383 explain prefixes and 100 generation runs every printout was the same (`data/qlm-bc-parity.json`). In the full page it downloads the checkpoint only when asked.

The checkpoint is not in this repository. Without it, panel 05 says the model is not published yet, and its tests are skipped. A developer who has it enables both with

```sh
QLM_BC_CKPT=/path/to/fblock-F1-100k-att-learnBC node web/build.mjs   # checks every file, copies it to web/ckpt/ (git-ignored)
```

### Q-LM from the command line

The same engine and model, as a command (qlm release `v0.1.0`):

```sh
cargo install --git https://github.com/chrishayuk/qlm --tag v0.1.0 qlm-cli
qlm trace "a girl named lily saw a cat ." --read after   # finds named, reads lily
qlm lift . named                                          # the counted lift: 9.294
```

## Build and test

```sh
rustup target add wasm32-wasip1
sh tests/run.sh       # builds native and WebAssembly, then checks:
```

- Q-LM in WebAssembly reproduces the published golden trace exactly;
- the toy reproduces experiment E1's reference weights;
- the WebAssembly and native builds answer byte for byte the same;
- the replayed GPT-2 numbers agree with a separately recorded replay;
- where the checkpoint is present (`QLM_BC_CKPT`, or the copy in `web/ckpt/`), the learned block gives the `qlm` command's pinned answers (park, lily, generation), every number panel 05 shows equals the command's printout, and the dev select split scores as the command printed. With `QLM_BIN=/path/to/qlm` it also runs the command and compares.

## Experiments (`experiments/`)

| | Question | Verdict |
|---|---|---|
| E1 | Constructed attention: change Q, K and V separately | reference outputs (`e1/reference.json`) |
| E2 | Does GPT-2 small have induction heads? | **PASS** (`protocol-E2.md`) |
| E3 | Change what induction heads read (value rows) | value-path gates pass; **formal FAIL** on the upstream addressing gate G6 (`protocol-E3.md`) |
| E4 | Change where a head looks (key rows) | **PASS** (`protocol-E4.md`) |

Protocols were frozen before each run, and held-out sets were sealed until head selection. All 1,850 intervention runs were cross-checked against an independent Hugging Face implementation, with 0 top-1 disagreements. The interventions use LARQL's V3-INTERVENE-3/4 (chrishayuk/larql PR #906). `prior-art.md` credits the established work: induction heads, QK and OV circuits, activation patching, head redundancy.

Raw per-run records (gigabytes) are not committed. Every protocol names the commands and frozen inputs that regenerate them.

## Data

See `data/NOTICE.md`: TinyStories-derived data is CDLA-Sharing-1.0.
