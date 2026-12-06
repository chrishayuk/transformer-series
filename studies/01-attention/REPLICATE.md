# Run everything from the video yourself

*I Rebuilt AI Attention to Understand How It Works*, the first video in *Understanding Transformers by Reinventing Them*.

Every result in the video comes from a command you can run. There are three steps: install two programs, get the files and models, then run the commands in the order the video does. Each command's expected output is shown under it. If yours matches, you've reproduced the video.

You need macOS on Apple Silicon, Linux on x86_64, or Windows, plus Python 3 with numpy (`pip3 install numpy`) and git.

> The video works with Q-LM in Python, through the `qlm` Python package. Install it with `pip3 install qlm-engine` (version 0.2.1 or later). The package is named `qlm-engine` on PyPI and imported as `qlm`; `pip3 install qlm` installs an unrelated program. The same numbers also come from the `qlm` command below.

## 1 · Install

**LARQL**, for looking inside GPT-2 (v0.5.0 or later):

```bash
# macOS (Apple Silicon)
curl -L https://github.com/chrishayuk/larql/releases/download/v0.5.0/larql-aarch64-apple-darwin.tar.gz | tar xz
sudo mv larql-aarch64-apple-darwin/larql* /usr/local/bin/

# Linux (x86_64). Needs OpenBLAS first: sudo apt-get install -y libopenblas0
curl -L https://github.com/chrishayuk/larql/releases/download/v0.5.0/larql-x86_64-unknown-linux-gnu.tar.gz | tar xz
sudo mv larql-x86_64-unknown-linux-gnu/larql* /usr/local/bin/
```

On Windows, download `larql-x86_64-pc-windows-msvc.zip` from the [v0.5.0 release](https://github.com/chrishayuk/larql/releases/tag/v0.5.0).

```bash
larql --version        # larql 0.5.0
```

**qlm**, the language model in the video (v0.2.0 or later):

```bash
# macOS (Apple Silicon)
curl -LsSf https://github.com/chrishayuk/qlm/releases/download/v0.2.0/qlm-aarch64-apple-darwin.tar.gz | tar xz
sudo mv qlm /usr/local/bin/

# Linux (x86_64)
curl -LsSf https://github.com/chrishayuk/qlm/releases/download/v0.2.0/qlm-x86_64-unknown-linux-gnu.tar.gz | tar xz
sudo mv qlm /usr/local/bin/
```

On Windows, download `qlm-x86_64-pc-windows-msvc.zip` from the [v0.2.0 release](https://github.com/chrishayuk/qlm/releases/tag/v0.2.0). With Rust installed you can build it instead: `cargo install --git https://github.com/chrishayuk/qlm --tag v0.2.0 qlm-cli`.

```bash
qlm --version          # qlm 0.2.0
```

## 2 · Get the files and the models

```bash
git clone https://github.com/chrishayuk/transformer-series
cd transformer-series/studies/01-attention/video
```

Every command below is run in this folder. The two pulls print `bc: checkpoint 43e608f2… verified at bc` and `fr: checkpoint 5082d7da… verified at fr`, and put the models in `./bc` and `./fr`.

```bash
larql pull larql/gpt2                  # GPT-2 small, about 500 MB, once
qlm pull bc                            # the first version of the model
qlm pull fr                            # the model now, shown at the start and end
```

## 3 · Run it, in the video's order

### Part 1 · Change where it looks

```bash
qlm block explain fr "the dog wanted to play with the cat , so the dog ran to the" --top 3
qlm block explain fr "the dog wanted to play with the cat , so the dog ran to the" --top 3 --attend 12
```

The first predicts `park` at `11.01%`. The second forces all of attention onto word 12, "dog" (words count from 1), and the top word becomes `cat` at `21.59%`. The `without read` column is the prediction recomputed with what attention read taken away: park drops to `0.24%`.

### Part 2 · Attention by hand

Nothing to install. Open the [study page](https://chrishayuk.com/demos/attention?panel=toy):
- panel 01, three facts: [`?panel=toy`](https://chrishayuk.com/demos/attention?panel=toy);
- panel 02, a sentence: [`?panel=lily`](https://chrishayuk.com/demos/attention?panel=lily).

(The video then builds attention in Python, Part 3. The parts below follow the video's order.)

### Part 3 · Build attention in Python

The video types one file, a block at a time. Type it yourself as you watch, or run the finished file:

```bash
python3 attention_by_hand.py
```

```text
scores  [0 4 0]
weights [0.018 0.965 0.018]
  dog   0.018
  Lily  0.965
  brown 0.018
  Max   0.000
attention reads Lily
weights [0.33 0.33 0.33]
p(park) 0.58
usefulness [-0.83  0.83  0.42]  credit [-0.32  0.23  0.09]
round 0  weights [0.33 0.33 0.33]  p(park) 0.58
...
round 5  weights [0.06 0.71 0.23]  p(park) 0.82
```

To try the video's changes: change `np.eye(4)[[0, 1, 2]]` to `np.eye(4)[[0, 3, 2]]` (the second fact now holds Max, and you read Max), or the third key `[0, 0, 2]` to `[0, 2, 0]` (two keys match, and the weight splits in half). `python3 test_by_hand.py` checks the numbers against [experiment E1](experiments/e1/) and the learning rule against a numerical gradient.

The learning example is made up, three words and a two-word table, to show the rule. The real model's attention, in [chrishayuk/qlm](https://github.com/chrishayuk/qlm), uses the same rule over thousands of sentences: `crates/qlm-block/src/address.rs` (scores), `attention.rs` (softmax), `read.rs` (read), `readout/mod.rs` (prediction), `fit/attention.rs` (learning).

### Parts 4 and 5 · The first version, and the name it didn't copy

```bash
qlm block explain bc "the dog wanted to play with the cat , so the dog ran to the" --top 3
qlm block explain bc "the girl named lily had a red ball , and every day the girl named" --top 3
```

The first: attention mostly on ran `33.4%`, to `31.0%` and dog `20.3%`; the read's closest words `ran 0.61, hopped 0.59`; park `9.88%`, and `0.07%` without the read. The second: lily `24.93%`, with a read of `+2.594`, nearly the same as for tim (`+2.601`); lily itself got `5.4%` of the attention.

### Part 7 · GPT-2

Part 7 is one LQL session, the statements typed in the video, in [`video/gpt2.lql`](video/gpt2.lql). It needs larql 0.5.0 or later. From `video/`, run it in one go:

```bash
larql lql "$(cat gpt2.lql)"
```

or start `larql repl` and type the statements one at a time, as in the video. Names made by `LET` and `CAPTURE` last for the session, so keep it open from start to end.

**Does GPT-2 notice the repeat?** `INFER words TOP 3;` puts `1.  snake  (96.68%)` on top. The `<|endoftext|>` at the front is how GPT-2 starts a text. Without it, snake gets 91.38%.

**Find the heads that copy.** `INDUCTION repeat TOP 5;` reads 50 random tokens, then the same 50 again, from [`video/repeat.tokens`](video/repeat.tokens). It prints `second time through   0.86` and the five heads: `L6H9   0.941`, `L5H5   0.936`, `L7H10  0.920`, `L5H1   0.911`, `L7H2   0.852`.

**Change what they read, and where one looks.**
- `ATTENTION words HEAD L5H5;` shows the head looking from the last silver to snake, at position 5 (`0.688`).
- `CAPTURE VALUES` takes what the five heads would read at position 5 if the word were red.
- The two `INFER ... WITH VALUES` lines swap that into one head (`p(" snake") 0.964`), then into all five (`p(" snake") 0.018   p(" red") 0.214`, `generated: " red wine white"`). Layer 5 head 5 still looks exactly where it did.
- `CAPTURE KEYS` takes two keys for one head: snake's from a list where stone came before it, and rice's from a list where silver came before rice. With both swapped in, the head looks at rice (`7 " rice" 0.823`, `5 " snake" 0.002`), and GPT-2 still says ` snake glass rice`.

`SHOW CAPTURES;` lists what was captured, and `EXPORT CAPTURE red_values TO "red.json";` writes one out, so you can see exactly what's swapped.

## The experiments behind the charts

The charts come from experiments with protocols frozen before they ran, including the ones that didn't go the way I expected:
- **Parts 4, 5, 6 and 8 (Q-LM):** [github.com/chrishayuk/q-lm](https://github.com/chrishayuk/q-lm): protocols in `docs/`, results in `docs/results/`, tables in `docs/tables/`. For example ATTENTION-SCALE-001 (Part 4), GENERATION-001 (Part 5), NAME-RECALL-001 and 002 (Part 6), COOP-ATTN-001 and `docs/results/day-2026-12-03.md` (Part 8).
- **Part 7 (GPT-2):** [`experiments/`](experiments/) here, E2 to E4. [`README.md`](README.md) lists them with their verdicts.

## Licences

GPT-2: MIT (OpenAI). The qlm models are trained on TinyStories (Eldan & Li, 2023), CDLA-Sharing-1.0. See [`data/NOTICE.md`](data/NOTICE.md).
