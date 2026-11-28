"""Generate the frozen E3 sets (protocol-E3.md §2-3). Deterministic; writes e3/sets/{R,W}.json.

Each item carries everything the runner needs, all drawn here so nothing is chosen later:
prompt tokens, d, s, correct, donor, s2 (control position), and the seeded control heads.
"""
import hashlib, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOS, T, LO, HI = 50256, 50, 1000, 50000
INDUCTION = [(5, 5), (5, 1), (6, 9), (7, 10), (7, 2)]
PREV = (4, 11)
ARM_HEADS = {"A": [(5, 5)], "B": [(5, 5), (5, 1)], "C": INDUCTION}
POOL = json.loads((HERE.parent / "e3_word_pool.json").read_text())
PREV_SCORE_MAX = 0.3


def prev_scores_l4():
    import sys
    import numpy as np
    sys.path.insert(0, str(HERE.parent / "e2"))
    import analyse as a
    kind, rows = a.load("discovery")
    prev = np.mean([a.prev_token(z) for _, _, z in rows], 0)
    return [h for h in range(12) if (4, h) != PREV and prev[4, h] < PREV_SCORE_MAX]


L4_CANDIDATES = prev_scores_l4()


def controls(r):
    """Matched non-induction heads per arm, same per-layer counts (§3)."""
    out = {}
    for arm, heads in ARM_HEADS.items():
        chosen = []
        for layer in sorted({l for l, _ in heads}):
            n = sum(1 for l, _ in heads if l == layer)
            pool = [h for h in range(12) if (layer, h) not in INDUCTION and (layer, h) != PREV]
            chosen += [(layer, h) for h in sorted(r.sample(pool, n))]
        out["D_" + arm] = chosen
    out["E3c_ctrl"] = [(4, r.choice(L4_CANDIDATES))]
    return out


def control_position(r, s, first_copy):
    return r.choice([p for p in first_copy if p not in (s - 1, s, s + 1)])


def make_R(seed):
    r = random.Random(seed)
    x = r.sample(range(LO, HI), T)
    j = r.randint(5, T - 1)
    tokens = [BOS] + x + x[:j]
    d, s = len(tokens) - 1, j + 1
    donor = r.choice([t for t in range(LO, HI) if t not in set(tokens)])
    s2 = control_position(r, s, range(1, T + 1))
    return {"seed": seed, "set": "R", "tokens": tokens, "d": d, "s": s, "s2": s2,
            "correct": tokens[s], "donor": donor, "heads": controls(r)}


def make_W(seed):
    r = random.Random(seed)
    idx = r.sample(range(len(POOL["ids"])), 8)
    k = r.randint(1, 6)
    words = [POOL["ids"][i] for i in idx]
    tokens = [BOS] + words + words[:k]
    d, s = len(tokens) - 1, k + 1
    donor_i = r.choice([i for i in range(len(POOL["ids"])) if i not in idx])
    s2 = control_position(r, s, range(1, 9))
    return {"seed": seed, "set": "W", "tokens": tokens, "d": d, "s": s, "s2": s2,
            "correct": tokens[s], "donor": POOL["ids"][donor_i],
            "words": [POOL["words"][i] for i in idx], "donor_word": POOL["words"][donor_i],
            "heads": controls(r)}


if __name__ == "__main__":
    (HERE / "sets").mkdir(exist_ok=True)
    for name, fn, s0 in (("R", make_R, 5000), ("W", make_W, 6000)):
        items = [fn(s0 + i) for i in range(50)]
        for it in items:
            assert it["tokens"][it["d"] - (it["d"] - it["s"])] == it["correct"]
            assert it["donor"] not in it["tokens"]
        p = HERE / "sets" / f"{name}.json"
        p.write_text(json.dumps({"set": name, "items": items}))
        print(f"{name}: 50 items, seeds {s0}..{s0 + 49}, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
    print("L4 control candidates:", L4_CANDIDATES)
