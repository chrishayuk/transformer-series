"""E4 sentences (protocol-E4-draft.md): name pool, tokenisation checks, the variants of every pair, as GPT-2 token ids.

    python3 pairs.py            writes pairs-discovery.json and pairs-heldout.json

Every variant has the same length, and differs from base only where the protocol says. The checks are asserts:
a pair that breaks one is a bug here, never silently dropped.
"""
import json, pathlib, random
from tokenizers import Tokenizer

here = pathlib.Path(__file__).parent
TOK = Tokenizer.from_file(str(here.parents[3] / "models" / "gpt2.vindex3" / "tokenizer.json"))
BOS = 50256

# Candidate girls' names; only those that are one GPT-2 token with a leading space are kept.
CANDIDATES = """Lily Mary Anna Emma Sarah Kate Lucy Amy Jane Alice Rose Grace Ella Mia Sophie Laura Emily Julia Clara
Helen Ruth Susan Linda Karen Nancy Lisa Anne Jessica Rachel Hannah Leah Megan Olivia Chloe Zoe Ava Ivy Ruby Eva Nora
Molly Holly Jenny Sally Betty Lucy Diana Fiona Tina Nina Wendy Daisy Maria Sara Ellie Beth Jill Joan Kim Amber""".split()


def ids(text):
    return TOK.encode(text, add_special_tokens=False).ids


def one_token(word):
    t = ids(" " + word)
    return t[0] if len(t) == 1 else None


POOL = sorted({n for n in CANDIDATES if one_token(n) is not None})

WORDS = {w: one_token(w) for w in ("named", "called", "Once", "Then", "a", "one", "girl")}
assert all(WORDS.values()), WORDS


def sentence(first, second, opening="Once", article="a", query="named"):
    """first/second: (predecessor, name) for the two clauses, in order."""
    (p1, n1), (p2, n2) = first, second
    text = f"{opening} there was {article} girl {p1} {n1} and a girl {p2} {n2}. Every day, the girl {query}"
    return [BOS] + ids(text)


def variants(A, B, Aprime, a_first):
    """Base targets A (after "named"); donor swaps named/called in both clauses."""
    def build(nameA, predA, predB, **kw):
        clauses = [(predA, nameA), (predB, B)] if a_first else [(predB, B), (predA, nameA)]
        return sentence(*clauses, **kw)
    v = {
        "base": build(A, "named", "called"),
        "donor": build(A, "called", "named"),
        "far_floor": build(A, "named", "called", opening="Then"),
        "identity": build(Aprime, "named", "called"),
        "check_called": build(A, "named", "called", query="called"),
    }
    # near floor: "a girl" -> "one girl" in A's clause only (a - 2)
    base = v["base"]
    a = base.index(one_token(A))
    near = list(base)
    assert near[a - 3] == WORDS["a"] and near[a - 2] == WORDS["girl"], "template drifted"
    near[a - 3] = WORDS["one"]
    v["near_floor"] = near
    return v


def positions(v, A, B):
    base = v["base"]
    a, b = base.index(one_token(A)), base.index(one_token(B))
    return {"a": a, "b": b, "a_pred": a - 1, "b_pred": b - 1, "a_article": a - 3, "last": len(base) - 1}


def check(v, pos, A, B, Aprime):
    n = len(v["base"])
    assert all(len(x) == n for x in v.values()), "variants differ in length"
    assert v["base"][0] == BOS
    diff = lambda x: [i for i in range(n) if v["base"][i] != v[x][i]]
    assert diff("donor") == sorted([pos["a_pred"], pos["b_pred"]]), diff("donor")
    assert diff("far_floor") == [1], diff("far_floor")
    assert diff("near_floor") == [pos["a_article"]], diff("near_floor")
    assert diff("identity") == [pos["a"]], diff("identity")
    assert diff("check_called") == [pos["last"]]
    assert v["base"][pos["a_pred"]] == WORDS["named"] and v["base"][pos["b_pred"]] == WORDS["called"]
    assert v["donor"][pos["a_pred"]] == WORDS["called"] and v["donor"][pos["b_pred"]] == WORDS["named"]
    assert v["base"][-1] == WORDS["named"]


def make(seed, n, exclude=frozenset()):
    rng = random.Random(seed)
    out, seen = [], set(exclude)
    while len(out) < n:
        A, B, Aprime = rng.sample(POOL, 3)
        a_first = len(out) % 2 == 0          # counterbalanced: half put the "called" clause first
        key = (A, B, a_first)
        if key in seen:
            continue
        seen.add(key)
        v = variants(A, B, Aprime, a_first)
        pos = positions(v, A, B)
        check(v, pos, A, B, Aprime)
        # a random control position before the query, not one of a-1, a, b-1, b, and not BOS
        others = [i for i in range(1, pos["last"]) if i not in (pos["a_pred"], pos["a"], pos["b_pred"], pos["b"])]
        out.append({"A": A, "B": B, "A_prime": Aprime, "a_first": a_first, "positions": pos,
                    "random_position": rng.choice(others), "ids": v,
                    "probe": {"A": " " + A, "B": " " + B, "A_prime": " " + Aprime}})
    return out, seen


if __name__ == "__main__":
    print(f"pool: {len(POOL)} single-token names: {' '.join(POOL)}")
    disc, seen = make(1000, 50)
    held, _ = make(2000, 50, exclude=seen)
    for name, ps in (("discovery", disc), ("heldout", held)):
        (here / f"pairs-{name}.json").write_text(json.dumps({"seed": 1000 if name == "discovery" else 2000, "pool": POOL, "pairs": ps}, indent=1) + "\n")
    shared = {p["A"] for p in disc} & {p["A"] for p in held}
    print(f"discovery 50, heldout 50 pairs (disjoint as pairs); target names shared between sets: {len(shared)}")
    print("example:", TOK.decode(disc[0]["ids"]["base"]), "| positions", disc[0]["positions"])
