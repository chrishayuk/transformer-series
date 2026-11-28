"""Export the Q-LM model the attention playground runs: exactly what the golden trace uses.

    cd ~/chris-source/qlm && QLM_RESEARCH=../esoteric/q-lm .venv/bin/python \
        <this repo>/studies/01-attention/python/export_qlm_model.py > <this repo>/studies/01-attention/data/qlm-model.json

The setup is qlm's python/bin/qlm_trace.py, line for line: TinyStories data-ts, the first 10,000
training sentences, 256 classes, the unigram, and WG-001's (w, w) lift table counted natively on
the first 300 stories of the first 90% (asserted equal to the Python reference's count).
"""
import collections, hashlib, json, os, sys
import numpy as np

ENGINE = os.getcwd()
RESEARCH = os.path.abspath(os.environ["QLM_RESEARCH"])
sys.path.insert(0, os.path.join(RESEARCH, "v2")); sys.path.insert(0, os.path.join(RESEARCH, "v4"))
import core, wgraph  # noqa: E402
import qlm  # noqa: E402

N, LIFT_STORIES = 10000, 300
DATA = os.path.join(RESEARCH, "data-ts")
core.setup(DATA, N)
hard, _, _ = core.learn(np.arange(core.V), 256, 1)
cls_list = [int(x) for x in hard]
cls = lambda w: cls_list[w] if w < len(cls_list) else -1
END, wid = core.END, core.wid
inv = {i: w for w, i in wid.items()}; inv[END] = "END"
uni = collections.Counter(w for s in core.enc for w in s + [END])
NT = sum(uni.values())
p_uni = [(uni[w] + 0.01) / (NT + 0.01 * (core.V + 1)) for w in range(core.V + 1)]
ids = [int(x) for x in open(os.path.join(DATA, "train.txt.story"))][:N]
cut = int(0.9 * len(core.enc))
lift_st = wgraph.stories_of(core.enc[:cut], ids[:cut])[:LIFT_STORIES]
lift = qlm.count_lift(lift_st, [], [], "w", "w", cls_list, END)
ref = wgraph.count_lift(lift_st, [], [], "w", "w", cls, END)
assert list(lift.to_dict().items()) == list(ref.items()), "lift table differs from the reference"
entries = [[int(q), int(k), float(l)] for (q, k), l in lift.to_dict().items()]
vocab = [inv.get(i, "") for i in range(core.V + 1)]
out = {"what": "Q-LM WG-001 (w, w) model for the attention playground; values identical to the golden trace's",
       "end": int(END), "vocab": vocab, "classes": cls_list, "p_uni": p_uni, "lift": entries,
       "data": {"training_sentences": N, "lift_stories": LIFT_STORIES,
                # only the files this model is built from: core.setup reads train, dev and vocab
                "files": {f: hashlib.sha256(open(os.path.join(DATA, f), "rb").read()).hexdigest()
                          for f in ["train.txt", "train.txt.story", "dev.txt", "vocab.txt"]}}}
json.dump(out, sys.stdout, separators=(",", ":"))
