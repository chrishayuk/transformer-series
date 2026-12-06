# Run everything from the video yourself

*I Rebuilt AI Attention to Understand How It Works*, the first video in *Understanding Transformers by Reinventing Them*.

Every result in the video comes from something you can run. Each step's expected output is shown under it. If yours matches, you've reproduced the video.

## Quick start

The model from the video, in three lines. You need Python 3.11 or later, on macOS (Apple Silicon), Linux (x86_64) or Windows.

```bash
pip3 install numpy qlm-engine==0.2.1
python3
```

```python
>>> import qlm
>>> model = qlm.load("fr")
>>> model.predict("the dog wanted to play with the cat , so the dog ran to the", top=3)
park 11.01%  store 3.49%  kitchen 2.46%
```

The package is named `qlm-engine` on PyPI and imported as `qlm`. (`pip3 install qlm` installs an unrelated program.) The first `qlm.load` downloads the model (about 50 MB), checks it against its published hash, prints what it verified, and keeps it in `~/.cache/qlm`.

The rest of this page is everything else in the video, in order.

## 1 · Install

**Q-LM**, the language model in the video (the Python package, version 0.2.1):

```bash
pip3 install numpy qlm-engine==0.2.1
python3 -c "import qlm; print(qlm.__version__)"        # 0.2.1
```

If your Python is managed by your system and refuses the install, make an environment first: `python3 -m venv .venv && source .venv/bin/activate`.

**LARQL**, for looking inside GPT-2 (version 0.5.0):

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

## 2 · Get the files and the models

```bash
git clone https://github.com/chrishayuk/transformer-series
cd transformer-series/studies/01-attention/video
```

Only want the finished code from the video? The same samples are in a small repository of their own, [chrishayuk/attention-video](https://github.com/chrishayuk/attention-video) (there the teaching file is named `attention.py`, as on camera).

No git? [Download the repository as a zip](https://github.com/chrishayuk/transformer-series/archive/refs/heads/main.zip), unzip it, and `cd` into `studies/01-attention/video` inside it.

Every command below is run in this folder. The samples in it:

| File | Part of the video | Run it |
| --- | --- | --- |
| `qlm_now.py` | 1, the model now: park, then cat | `python3 qlm_now.py` |
| `attention_by_hand.py` | 3, attention built in Python, and made to learn | `python3 attention_by_hand.py` |
| `change_value_and_key.py` | 2, the browser's two changes, in code | `python3 change_value_and_key.py` |
| `qlm_first_version.py` | 4 and 5, the first version taken apart | `python3 qlm_first_version.py` |
| `gpt2.lql` | 7, GPT-2 | `larql lql "$(cat gpt2.lql)"` |
| `test_by_hand.py` | checks the Python samples' numbers | `python3 test_by_hand.py` |

```bash
larql pull larql/gpt2                                        # GPT-2 small, about 500 MB, once
python3 -c "import qlm; qlm.load('bc'); qlm.load('fr')"      # both versions of the model, once
```

The second line prints `qlm: bc: checkpoint 43e608f2… verified` and `qlm: fr: checkpoint 5082d7da… verified`. `bc` is the first version of the model (Parts 4 and 5); `fr` is the model now, shown at the start and end.

## 3 · Run it, in the video's order

### Part 1 · Change where it looks

Start `python3` and type what the video types. Each result is shown under the line that prints it. (`qlm.load` also prints two lines of its own: the checkpoint it verified, and the model's licence.)

```python
>>> import qlm
>>> model = qlm.load("fr")
>>> text = "the dog wanted to play with the cat , so the dog ran to the"
>>> model.predict(text, top=3)
park 11.01%  store 3.49%  kitchen 2.46%
>>> model.predict(text, top=3, attend="dog")
cat 21.59%  dog 8.68%  little 3.55%
```

The second `predict` forces all of attention onto "dog" (its last occurrence, word 12): weight 1 there and 0 everywhere else. Nothing else changes, and the top word becomes `cat`.

### Part 2 · Play with attention

Nothing to install. Open the [study page](https://chrishayuk.com/demos/attention?panel=toy):
- panel 01, three pieces of information: [`?panel=toy`](https://chrishayuk.com/demos/attention?panel=toy);
- panel 02, a sentence: [`?panel=lily`](https://chrishayuk.com/demos/attention?panel=lily).

In panel 01, the buttons set the query: what you are looking for. `name` reads back Lily, with `96.5%` of the weight; `animal` reads dog; `colour` reads brown. Then the two changes:
- click the value `Lily` on the second card. It becomes `Max`. The three weights don't move, and you read Max. Click it again to put Lily back;
- click the key `colour` on the third card. It becomes `name`. Two keys match, the weights become `0.9%`, `49.5%`, `49.5%`, and you read a blend of Lily and brown.

`Reset` puts everything back. "View implementation" shows the sums and the Rust that runs them.

The same two changes in code:

```bash
python3 change_value_and_key.py
```

```text
As it starts
  weights [0.018 0.965 0.018]
  read    dog 1.8%  Lily 96.5%  brown 1.8%
Change a value: Lily becomes Max
  weights [0.018 0.965 0.018]
  read    dog 1.8%  brown 1.8%  Max 96.5%
Change a key: the third key becomes name
  weights [0.009 0.495 0.495]
  read    dog 0.9%  Lily 49.5%  brown 49.5%
```

### Part 3 · Build attention in Python

The video types one file, a block at a time. Type it yourself as you watch, or run the finished file:

```bash
python3 attention_by_hand.py
```

```text
scores  [0 4 0]
weights [0.018 0.965 0.018]
  dog   1.8%
  Lily  96.5%
  brown 1.8%
attention reads Lily
weights [0.33 0.33 0.33]
p(park) 0.58
usefulness [-0.83  0.83  0.42]  credit [-0.32  0.23  0.09]
round 0  weights [0.33 0.33 0.33]  p(park) 0.58
...
round 5  weights [0.06 0.71 0.23]  p(park) 0.82
```

The first six lines are find, weigh and read on the three facts, then the same thing as one function. The rest is learning: three earlier words, "dog ran to", with one score each that starts at zero, and a small table I wrote that turns what was read into a chance of "park". Each round asks which word would have helped, and moves the scores that way. `python3 test_by_hand.py` checks the numbers against [experiment E1](experiments/e1/) and the learning rule against a numerical gradient.

The learning example is made up, three words and a two-word table, to show the rule. The real model's attention, in [chrishayuk/qlm](https://github.com/chrishayuk/qlm), uses the same rule over thousands of sentences: `crates/qlm-block/src/address.rs` (scores), `attention.rs` (softmax), `read.rs` (read), `readout/mod.rs` (prediction), `fit/attention.rs` (learning).

### Part 4 · The same thing, at scale

In `python3` again (a new session is fine), or all at once with `python3 qlm_first_version.py`. This is the first version of the model, `bc`, with the names Part 3 used: a query, keys and values, then find, weigh, read.

```python
>>> import qlm
>>> model = qlm.load("bc")
>>> text = "the dog wanted to play with the cat , so the dog ran to the"
>>> ctx = model.context(text)
>>> query = model.query(ctx.current)
>>> keys = model.keys(ctx.words)
>>> values = model.values(ctx.words)
>>> scores = model.content_scores(query, keys)
>>> scores += model.distance_scores(ctx.distances)
>>> scores += model.query_distance_scores(query, ctx.distances)
>>> weights = qlm.softmax(scores)
>>> read = weights @ values
>>> model.top(weights, ctx.words, 3)
ran 33.41%  to 30.98%  dog 20.30%
```

The score has three parts: how well each word matches what the current word is looking for, how far back it is, and how far back this current word prefers to look. The last two lines before `top` are Part 3's weigh and read.

What it read, and what the prediction is with and without it:

```python
>>> model.nearest(read, 5)
ran 0.61  hopped 0.59  to 0.59  could 0.58  walked 0.58
>>> model.predict(text, top=3)
park 9.88%  boat 2.57%  store 2.50%
>>> model.predict(text, top=3, read=False)
little 8.39%  bird 3.34%  end 3.07%
```

`read=False` recomputes the prediction with the read set to zero. Park falls from `9.88%` to `0.07%`.

### Part 5 · Why can't it remember a name?

In the same session as Part 4:

```python
>>> text = "the girl named lily had a red ball , and every day the girl named"
>>> model.predict(text, top=3)
lily 24.93%  tim 10.03%  timmy 8.23%
>>> model.attention(text).row("lily")
{'word': 'lily', 'position': 4, 'distance': 11, 'content': -0.171, 'distance_score': -1.162, 'by_query': 0.097, 'score': -1.236, 'weight': 0.054}
>>> names = ["lily", "tim", "timmy"]
>>> [round(part["read"], 2) for part in model.logit_parts(text, names)]
[2.59, 2.6, 2.51]
```

Lily has the best content score of the earlier words (`-0.171`), but she is 11 words back, and gets `5.4%` of the attention. And the read pushes lily (`2.59`) no more than it pushes tim (`2.6`), a name that isn't in the sentence.

### The same numbers from the command line

The package is a thin layer over the engine, and the engine's own account gives the same numbers. This is optional. Install the `qlm` command (v0.2.1):

```bash
# macOS (Apple Silicon)
curl -LsSf https://github.com/chrishayuk/qlm/releases/download/v0.2.1/qlm-aarch64-apple-darwin.tar.gz | tar xz
sudo mv qlm /usr/local/bin/

# Linux (x86_64)
curl -LsSf https://github.com/chrishayuk/qlm/releases/download/v0.2.1/qlm-x86_64-unknown-linux-gnu.tar.gz | tar xz
sudo mv qlm /usr/local/bin/
```

On Windows, download `qlm-x86_64-pc-windows-msvc.zip` from the [v0.2.1 release](https://github.com/chrishayuk/qlm/releases/tag/v0.2.1). With Rust installed you can build it instead: `cargo install --git https://github.com/chrishayuk/qlm --tag v0.2.1 qlm-cli`.

```bash
qlm --version          # qlm 0.2.1
qlm pull bc            # puts the model in ./bc
qlm pull fr
qlm block explain fr "the dog wanted to play with the cat , so the dog ran to the" --top 3
qlm block explain fr "the dog wanted to play with the cat , so the dog ran to the" --top 3 --attend 12
qlm block explain bc "the dog wanted to play with the cat , so the dog ran to the" --top 3
qlm block explain bc "the girl named lily had a red ball , and every day the girl named" --top 3
```

In order: park `11.01%`; cat `21.59%` with attention forced onto word 12; ran `33.4%` and park `9.88%` (`0.07%` without the read); lily `24.93%` with a read of `+2.594`, against `+2.601` for tim.

### Part 7 · GPT-2

Part 7 is one LQL session, the statements typed in the video, in [`video/gpt2.lql`](video/gpt2.lql). It needs larql 0.5.0. From `video/`, run it in one go:

```bash
larql lql "$(cat gpt2.lql)"
```

or start `larql repl` and type the statements one at a time, as in the video. Names made by `LET` and `CAPTURE` last for the session, so keep it open from start to end.

**Does GPT-2 notice the repeat?** `INFER words TOP 3;` puts `1.  snake  (96.68%)` on top. The `<|endoftext|>` at the front is how GPT-2 starts a text. Without it, snake gets 91.38%.

**Find the heads that copy.** `INDUCTION repeat TOP 5;` reads 50 random tokens, then the same 50 again, from [`video/repeat.tokens`](video/repeat.tokens). It prints `second time through   0.86` and the five heads: `L6H9   0.941`, `L5H5   0.936`, `L7H10  0.920`, `L5H1   0.911`, `L7H2   0.852`.

**Change what they read, and where one looks.**
- `ATTENTION words HEAD L5H5;` shows the head looking from the last silver to snake, at position 5 (`0.688`), before anything is changed.
- `CAPTURE VALUES` takes what the five heads would read at position 5 if the word were red.
- The two `INFER ... WITH VALUES` lines swap that into one head (`p(" snake") 0.964`; the video shows this one as a small on-screen control and doesn't type it), then into all five (`p(" snake") 0.018   p(" red") 0.214`, `generated: " red wine white"`). Layer 5 head 5 still looks exactly where it did.
- `CAPTURE KEYS` takes two keys for one head: snake's from a list where stone came before it, and rice's from a list where silver came before rice. With both swapped in, the head looks at rice (`7 " rice" 0.823`, `5 " snake" 0.002`), and GPT-2 still says ` snake glass rice`.

`SHOW CAPTURES;` lists what was captured, and `EXPORT CAPTURE red_values TO "red.json";` writes one out, so you can see exactly what's swapped.

## The experiments behind the charts

The charts come from experiments with protocols frozen before they ran, including the ones that didn't go the way I expected:
- **Parts 4, 5, 6 and 8 (Q-LM):** [github.com/chrishayuk/q-lm](https://github.com/chrishayuk/q-lm): protocols in `docs/`, results in `docs/results/`, tables in `docs/tables/`. For example ATTENTION-SCALE-001 (Part 4), NAME-RECALL-001 and 002 (Part 5), GENERATION-001 (Part 6), COOP-ATTN-001 and `docs/results/day-2026-12-03.md` (Part 8).
- **Part 7 (GPT-2):** [`experiments/`](experiments/) here, E2 to E4. [`README.md`](README.md) lists them with their verdicts.

## Licences

GPT-2: MIT (OpenAI). The qlm models are trained on TinyStories (Eldan & Li, 2023), CDLA-Sharing-1.0. See [`data/NOTICE.md`](data/NOTICE.md).
