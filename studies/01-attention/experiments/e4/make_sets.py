"""Generate the frozen E4 set R4 (protocol-E4.md §2). Deterministic; writes e4/sets/R4.json."""
import hashlib, json, random
from pathlib import Path

HERE = Path(__file__).resolve().parent
BOS, T, LO, HI = 50256, 50, 1000, 50000
INDUCTION = [(5, 5), (5, 1), (6, 9), (7, 10), (7, 2)]
PREV = (4, 11)


def make(seed):
    r = random.Random(seed)
    x = r.sample(range(LO, HI), T)
    j = r.randint(5, T - 1)
    tokens = [BOS] + x + x[:j]
    d, s = len(tokens) - 1, j + 1
    near = lambda p: {p - 1, p, p + 1}
    s_star = r.choice([p for p in range(2, T + 1) if p not in near(s)])
    s_ctrl = r.choice([p for p in range(2, T + 1) if p not in near(s) | near(s_star)])
    absent = [t for t in range(LO, HI) if t not in set(tokens)]
    r1, r2 = r.sample(absent, 2)
    d_head = (5, r.choice([h for h in range(12) if (5, h) not in INDUCTION]))
    return {"seed": seed, "tokens": tokens, "d": d, "s": s, "s_star": s_star, "s_ctrl": s_ctrl,
            "current": tokens[d], "correct": tokens[s], "decoy": tokens[s_star], "r1": r1, "r2": r2,
            "D_head": d_head}


if __name__ == "__main__":
    (HERE / "sets").mkdir(exist_ok=True)
    items = [make(7000 + i) for i in range(50)]
    for it in items:
        assert it["tokens"][it["s"] - 1] == it["current"], "s's previous token is the current token"
    p = HERE / "sets" / "R4.json"
    p.write_text(json.dumps({"set": "R4", "items": items}))
    print(f"R4: 50 items, seeds 7000..7049, sha256 {hashlib.sha256(p.read_bytes()).hexdigest()}")
