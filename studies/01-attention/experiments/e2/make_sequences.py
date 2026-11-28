"""Generate the frozen E2 sequence sets. Deterministic; writes e2/sequences/*.json and prints sha256s.

Rules (protocol-E2.md §2):
- token ids drawn uniformly WITHOUT replacement from [1000, 50000) (no special tokens; GPT-2 EOS/BOS is 50256)
- every sequence starts with BOS = 50256
- T = 50
- repeated   : BOS + x(1..T) + x(1..T)
- nonrepeat  : BOS + 2T distinct tokens (no repeat)
- shuffled   : BOS + x(1..T) + a permutation of x(1..T) that preserves no adjacent pair of copy 1
               (rejection sampling), so copy 1's successor is never copy 2's successor
"""
import hashlib, json, random
from pathlib import Path

BOS, T, LO, HI = 50256, 50, 1000, 50000
OUT = Path(__file__).parent / "sequences"
SETS = {  # name: (kind, first seed)
    "discovery": ("repeated", 1000),
    "heldout": ("repeated", 2000),
    "control_nonrepeat": ("nonrepeat", 3000),
    "control_shuffled": ("shuffled", 4000),
}
N_PER_SET = 50


def make(kind, seed):
    r = random.Random(seed)
    if kind == "nonrepeat":
        return [BOS] + r.sample(range(LO, HI), 2 * T)
    x = r.sample(range(LO, HI), T)
    if kind == "repeated":
        return [BOS] + x + x
    pairs = set(zip(x, x[1:]))
    while True:
        y = x[:]
        r.shuffle(y)
        if not (set(zip(y, y[1:])) & pairs) and y[0] != x[0]:
            return [BOS] + x + y


OUT.mkdir(exist_ok=True)
for name, (kind, s0) in SETS.items():
    seqs = [{"seed": s0 + i, "kind": kind, "tokens": make(kind, s0 + i)} for i in range(N_PER_SET)]
    for s in seqs:
        body = s["tokens"][1:]
        assert len(s["tokens"]) == 2 * T + 1
        assert len(set(body[:T])) == T  # no collisions within a copy
    p = OUT / f"{name}.json"
    p.write_text(json.dumps({"set": name, "kind": kind, "T": T, "sequences": seqs}))
    print(f"{name:18s} {kind:10s} seeds {s0}..{s0 + N_PER_SET - 1}  sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
