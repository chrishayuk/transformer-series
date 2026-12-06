"""Checks attention_by_hand.py, the code built on camera.

    python3 test_by_hand.py

1. The toy gives experiment E1's reference numbers (../experiments/e1/reference.json): the
   baseline, a changed value, and a changed key, exactly as study panel 01 shows them.
2. The learning step's credit is minus the gradient of the prediction loss with respect to the
   scores (checked against finite differences). It is the same rule as the engine's attention
   step, ds = a (u - sum(a u)), in qlm's crates/qlm-block/src/fit/attention.rs. In the file each
   word sits at its own distance, so the credit goes straight into that distance's score; in the
   engine it flows into the content matrix and the distance scores of many sentences.
3. attention_by_hand.py itself prints what the video shows, and change_value_and_key.py prints
   the two changes the video makes in the browser.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REF = json.loads((HERE.parent / "experiments" / "e1" / "reference.json").read_text())["part1"]

animal, name, colour = np.array([2, 0, 0]), np.array([0, 2, 0]), np.array([0, 0, 2])
dog, lily, brown, max_ = np.eye(4, dtype=int)


def attend(query, keys, values):
    scores = keys @ query
    weights = np.exp(scores) / np.exp(scores).sum()
    return scores, weights, weights @ values


def check(label, keys, values):
    want = next(r for r in REF if r["label"].startswith(label))
    scores, weights, read = attend(name, np.array(keys), np.array(values))
    assert np.allclose(scores, want["scores"]), (label, scores)
    assert np.allclose(weights.round(4), want["weights"]), (label, weights)
    assert np.allclose(read.round(4), list(want["output"].values())), (label, read)
    print(f"PASS toy: {label}  weights {weights.round(3)}")


check("baseline", [animal, name, colour], [dog, lily, brown])
check("property 2, change K", [animal, name, name], [dog, lily, brown])
check("property 3, change V", [animal, name, colour], [dog, max_, brown])

# The learning step: credit = -dLoss/dscores.
vectors = np.eye(3)
table = np.array([[0.0, 2.0], [2.0, 0.0], [1.0, 0.0]])
park = 0


def loss(scores):
    weights = np.exp(scores) / np.exp(scores).sum()
    logits = (weights @ vectors) @ table
    return -(logits[park] - np.log(np.exp(logits).sum()))


rng = np.random.default_rng(0)
for _ in range(20):
    scores = rng.normal(size=3)
    weights = np.exp(scores) / np.exp(scores).sum()
    logits = (weights @ vectors) @ table
    guess = np.exp(logits) / np.exp(logits).sum()
    error = guess.copy()
    error[park] -= 1
    usefulness = -(vectors @ table @ error)
    credit = weights * (usefulness - weights @ usefulness)
    h = 1e-6
    numeric = np.array([(loss(scores + h * e) - loss(scores - h * e)) / (2 * h) for e in np.eye(3)])
    assert np.allclose(credit, -numeric, atol=1e-8), (credit, -numeric)
print("PASS learning: credit equals minus the loss gradient (20 random points, finite differences)")

out = subprocess.run([sys.executable, str(HERE / "attention_by_hand.py")], capture_output=True, text=True, check=True).stdout
for line in ["scores  [0 4 0]", "weights [0.018 0.965 0.018]", "  Lily  96.5%", "attention reads Lily", "weights [0.33 0.33 0.33]",
             "p(park) 0.58", "usefulness [-0.83  0.83  0.42]  credit [-0.32  0.23  0.09]",
             "round 0  weights [0.33 0.33 0.33]  p(park) 0.58", "round 5  weights [0.06 0.71 0.23]  p(park) 0.82"]:
    assert line in out.splitlines(), line
print("PASS attention_by_hand.py prints what the video shows")

out = subprocess.run([sys.executable, str(HERE / "change_value_and_key.py")], capture_output=True, text=True, check=True).stdout
for line in ["  weights [0.018 0.965 0.018]", "  read    dog 1.8%  Lily 96.5%  brown 1.8%", "  read    dog 1.8%  brown 1.8%  Max 96.5%",
             "  weights [0.009 0.495 0.495]", "  read    dog 0.9%  Lily 49.5%  brown 49.5%"]:
    assert line in out.splitlines(), line
print("PASS change_value_and_key.py prints the browser's two changes")
