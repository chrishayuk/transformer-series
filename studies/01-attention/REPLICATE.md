# Run everything from the video yourself

*I Rebuilt AI Attention to Understand How It Works*, the first video in *Understanding Transformers by Reinventing Them*.

Every result in the video comes from a command you can run. There are three steps: install two programs, get the files and models, then run the commands in the order the video does. Each command's expected output is shown under it. If yours matches, you've reproduced the video.

You need macOS on Apple Silicon, Linux on x86_64, or Windows, plus Python 3 with numpy (`pip3 install numpy`) and git.

> **Draft.** Steps marked **(not released yet)** depend on qlm v0.2.0 and its two models, which are being prepared. Everything else works today.

## 1 · Install

**LARQL**, for looking inside GPT-2 (v0.4.0 or later):

```bash
# macOS (Apple Silicon)
curl -L https://github.com/chrishayuk/larql/releases/download/v0.4.0/larql-aarch64-apple-darwin.tar.gz | tar xz
sudo mv larql-aarch64-apple-darwin/larql* /usr/local/bin/

# Linux (x86_64). Needs OpenBLAS first: sudo apt-get install -y libopenblas0
curl -L https://github.com/chrishayuk/larql/releases/download/v0.4.0/larql-x86_64-unknown-linux-gnu.tar.gz | tar xz
sudo mv larql-x86_64-unknown-linux-gnu/larql* /usr/local/bin/
```

On Windows, download `larql-x86_64-pc-windows-msvc.zip` from the [v0.4.0 release](https://github.com/chrishayuk/larql/releases/tag/v0.4.0).

```bash
larql --version        # larql 0.4.0
```

**qlm**, the language model built in the video **(not released yet)**:

```bash
# TODO: the one-line install from the qlm v0.2.0 release
qlm --version          # qlm 0.2.0
```

## 2 · Get the files and the models

```bash
git clone https://github.com/chrishayuk/transformer-series
cd transformer-series/studies/01-attention/video
```

Every command below is run in this folder.

```bash
larql pull larql/gpt2                  # GPT-2 small, about 500 MB, once
qlm pull bc                            # the first version of the model (not released yet)
qlm pull fr                            # the current version, shown at the start and end (not released yet)
```

## 3 · Run it, in the video's order

### Part 1 · The model as it is now (not released yet)

```bash
qlm block generate fr --prompt "once upon a time" --seed 1 --samples 3
qlm block predict fr "the dog wanted to play with the cat , so the dog ran to the" --top 3
qlm block explain fr "the dog wanted to play with the cat , so the dog ran to the" --top 3
```

You should see `reads    ran (0.413), to (0.383), dog (0.174)` and `11.01%  park`. In the `explain` output, park drops to `0.24%` in the `without read` column: that's the prediction recomputed with what attention read taken away.

### Part 2 · Attention by hand

Nothing to install. Open the [study page](https://chrishayuk.com/demos/attention?panel=toy):
- panel 01, three facts: [`?panel=toy`](https://chrishayuk.com/demos/attention?panel=toy);
- panel 02, a sentence: [`?panel=lily`](https://chrishayuk.com/demos/attention?panel=lily).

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
round 0  weights [0.33 0.33 0.33]  p(park) 0.58
...
round 5  weights [0.06 0.71 0.23]  p(park) 0.82
```

To try the video's changes, edit `values = np.array([dog, lily, brown])` to hold `max_` instead of `lily` (you read Max), or `keys = np.array([animal, name, colour])` to end in `name` (the weight splits in half). `python3 test_by_hand.py` checks the numbers against [experiment E1](experiments/e1/) and the learning rule against a numerical gradient.

The learning example is made up, three words and a two-word table, to show the rule. The real model's attention, in [chrishayuk/qlm](https://github.com/chrishayuk/qlm), uses the same rule over thousands of sentences: `crates/qlm-block/src/address.rs` (scores), `attention.rs` (softmax), `read.rs` (read), `readout/mod.rs` (prediction), `fit/attention.rs` (learning).

### Parts 4 and 6 · Where the first version looks, and the name it didn't copy (not released yet)

```bash
qlm block explain bc "the dog wanted to play with the cat , so the dog ran to the" --top 3
qlm block explain bc "the girl named lily had a red ball , and every day the girl named" --top 3
```

The first: park `9.88%`, and `0.07%` without the read. The second: lily `24.93%`, with a read of `+2.594`, nearly the same as for tim (`+2.601`).

### Part 7 · GPT-2

```bash
source env.sh          # token lists only; on Windows, set them from the .tokens files by hand
```

**Does GPT-2 notice the repeat?**

```bash
larql lql 'USE "larql/gpt2"; INFER " honey tiger milk silver snake glass rice mango honey tiger milk silver" TOP 3;'
```

The top line is `1.  snake  (91.38%)`.

**Find the heads that copy:**

```bash
larql vindex3 observe larql/gpt2 --tokens "$REPEAT" --lens-tokens "$REPEAT" --lens-layers 11 --heads --heads-top-k 101 --record repeat.jsonl
python3 surprise.py repeat.jsonl
python3 induction.py repeat.jsonl
```

`second time through: 0.86`. Five heads: `L6H9 0.941`, `L5H5 0.936`, `L7H10 0.920`, `L5H1 0.911`, `L7H2 0.852`.

**Change what they read, and where one looks.** First, capture what the heads would read and key on in three slightly different lists:

```bash
larql vindex3 observe larql/gpt2 --tokens "$SNAKE_RED" --capture-values 5:5:5,5:1:5,6:9:5,7:10:5,7:2:5 --capture-values-out red.json --record /dev/null
larql vindex3 observe larql/gpt2 --tokens "$SNAKE_STONE" --capture-keys 5:5:5 --capture-keys-out stone.json --record /dev/null
larql vindex3 observe larql/gpt2 --tokens "$SNAKE_SILVER" --capture-keys 5:5:7 --capture-keys-out silver.json --record /dev/null
```

Then run the list four ways: unchanged, one head reading red, five heads reading red, and one head's keys swapped:

```bash
larql vindex3 observe larql/gpt2 --tokens "$SNAKE" --lens-tokens 17522,2266 --lens-layers 11 --heads --heads-top-k 13 --top-k 0 --generate 3 --record base.jsonl
larql vindex3 observe larql/gpt2 --tokens "$SNAKE" --lens-tokens 17522,2266 --lens-layers 11 --heads --heads-top-k 13 --top-k 0 --generate 3 --intervene value-one.json --record one.jsonl
larql vindex3 observe larql/gpt2 --tokens "$SNAKE" --lens-tokens 17522,2266 --lens-layers 11 --heads --heads-top-k 13 --top-k 0 --generate 3 --intervene value-five.json --record five.jsonl
larql vindex3 observe larql/gpt2 --tokens "$SNAKE" --lens-tokens 17522,2266 --lens-layers 11 --heads --heads-top-k 13 --top-k 0 --generate 3 --intervene key-one.json --record keys.jsonl
python3 look.py base.jsonl one.jsonl five.jsonl keys.jsonl
```

```text
base.jsonl  p(snake) 0.967  p(red) 0.000   L5H5 looks at snake 0.688, rice 0.008
one.jsonl   p(snake) 0.964  p(red) 0.000   L5H5 looks at snake 0.688, rice 0.008
five.jsonl  p(snake) 0.018  p(red) 0.214   L5H5 looks at snake 0.688, rice 0.008
keys.jsonl  p(snake) 0.965  p(red) 0.000   L5H5 looks at snake 0.002, rice 0.823
```

Five heads reading red make GPT-2 say ` red wine white`, though red is nowhere in the prompt, and layer 5 head 5 still looks exactly where it did. Swapping one head's keys moves its attention almost entirely to rice, and GPT-2 still says snake.

`value-one.json`, `value-five.json` and `key-one.json` are the changes, written out in full: open them to see exactly what's swapped.

## The experiments behind the charts

The charts come from experiments with protocols frozen before they ran, including the ones that didn't go the way I expected:
- **Parts 4, 5, 6 and 8 (Q-LM):** [github.com/chrishayuk/q-lm](https://github.com/chrishayuk/q-lm): protocols in `docs/`, results in `docs/results/`, tables in `docs/tables/`. For example ATTENTION-SCALE-001 (Part 4), GENERATION-001 (Part 5), NAME-RECALL-001 and 002 (Part 6), COOP-ATTN-001 and `docs/results/day-2026-12-03.md` (Part 8).
- **Part 7 (GPT-2):** [`experiments/`](experiments/) here, E2 to E4. [`README.md`](README.md) lists them with their verdicts.

## Licences

GPT-2: MIT (OpenAI). The qlm models are trained on TinyStories (Eldan & Li, 2023), CDLA-Sharing-1.0. See [`data/NOTICE.md`](data/NOTICE.md).
