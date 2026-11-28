"""E1: constructed attention (brief §3). Hand-built vectors, no trained model.

Demonstrates the PRINCIPLE only. Property 3 (changing V leaves the weights alone) holds by
construction, since softmax(QK^T) never sees V, and is not evidence about trained models.

Writes e1/reference.json: every number shown, so an interactive version can be checked
against it (the site's house standard).

    python e1/constructed_attention.py
"""
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SCALE = 4.0  # a sharpness chosen for legibility, playing the role of 1/sqrt(d_k) times learned norms


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def attend(q, K, V):
    scores = SCALE * (K @ q)
    w = softmax(scores)
    return scores, w, w @ V


def onehot(i, n):
    v = np.zeros(n)
    v[i] = 1.0
    return v


def readout(vec, names):
    return names[int(np.argmax(vec))], {n: round(float(x), 4) for n, x in zip(names, vec)}


# ---- Part 1: a memory of three facts -------------------------------------------------
ADDRESSES = ["animal", "name", "colour"]
CONTENTS = ["dog", "Lily", "brown", "Max"]
A = lambda a: onehot(ADDRESSES.index(a), len(ADDRESSES))
C = lambda c: onehot(CONTENTS.index(c), len(CONTENTS))

K = np.stack([A("animal"), A("name"), A("colour")])
V = np.stack([C("dog"), C("Lily"), C("brown")])


def case(label, q, K, V):
    scores, w, out = attend(q, K, V)
    top, dist = readout(out, CONTENTS)
    return {"label": label, "scores": scores.round(4).tolist(), "weights": w.round(4).tolist(),
            "output": dist, "reads": top}


part1 = [
    case("baseline: query 'name'", A("name"), K, V),
    case("property 1, change Q: query 'colour'", A("colour"), K, V),
    case("property 2, change K: entry 3's key now also looks like 'name'",
         A("name"), np.stack([A("animal"), A("name"), A("name")]), V),
    case("property 3, change V: entry 2 now holds 'Max'", A("name"),
         K, np.stack([C("dog"), C("Max"), C("brown")])),
]
assert part1[0]["weights"] == part1[3]["weights"], "V never enters the weights"

# ---- Part 2: 'named -> Lily', find by what came before, read what is here ------------
SENTENCE = "a girl named Lily saw a cat . the girl named".split()
VOCAB = sorted(set(SENTENCE))
E = lambda t: onehot(VOCAB.index(t), len(VOCAB))
query_token = SENTENCE[-1]                      # the last word, 'named'
past = SENTENCE[:-1]                            # positions it may read
q = E(query_token)
V2 = np.stack([E(t) for t in past])             # value = the token at that position


def sequence_case(label, keys):
    scores, w, out = attend(q, np.stack(keys), V2)
    top, _ = readout(out, VOCAB)
    found = past[int(np.argmax(w))]
    return {"label": label, "tokens": past, "weights": w.round(4).tolist(),
            "finds_position": int(np.argmax(w)), "finds_token": found, "reads": top}


same_token_keys = [E(t) for t in past]                                    # key = this token
previous_token_keys = [np.zeros(len(VOCAB))] + [E(t) for t in past[:-1]]  # key = the token before
part2 = [
    sequence_case("key = the token itself (finds 'named', reads 'named')", same_token_keys),
    sequence_case("key = the previous token (finds the word after 'named', reads 'Lily')", previous_token_keys),
]
assert part2[0]["reads"] == "named" and part2[1]["reads"] == "Lily"

reference = {"scale": SCALE, "part1": part1, "part2": part2,
             "note": "Constructed vectors. Illustrates the principle; not a measurement of any trained model."}
(HERE / "reference.json").write_text(json.dumps(reference, indent=1))

for c in part1:
    print(f"{c['label']:62s} weights {c['weights']}  reads {c['reads']}")
for c in part2:
    print(f"{c['label']:62s} finds #{c['finds_position']} '{c['finds_token']}'  reads {c['reads']}")
