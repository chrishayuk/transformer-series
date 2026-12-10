"""E7 (protocol-E7.md): the hidden word. Fold a made-up word into FR's word vectors from k unseen sentences and ask
whether the model recovers the word it replaced (represented) and whether its predictions move towards the real
word's (used). Writes out/e7-<engine>.json.

    python3 -I e7/run.py
"""
import json, os, random, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import foldin as F  # noqa: E402
import predict as P  # noqa: E402
import qlm  # noqa: E402

KS = [1, 2, 4, 8, 16, 32, 64]
DRAWS = 20
HOOK = "puppy"
NEW = "wug"
m = P.m

lines = [l.split() for l in open(f"{F.D}/train.txt")]
train, unseen = lines[:F.N], lines[F.N:]
freq = np.zeros(len(F.vocab))
for s in train:
    for w in s:
        freq[F.wid[w]] += 1
common = np.array([i for i, w in enumerate(F.vocab) if w.isalpha() and freq[i] >= 100])
common_pos = {int(i): j for j, i in enumerate(common)}
E = np.stack([np.asarray(m.embed(w)) for w in F.vocab])[common]
with_word = {}
for s in unseen:
    for w in set(s):
        with_word.setdefault(w, []).append(s)

# The re-fold check: an existing word folded from its own training counts gives its own vector.
for w in ("dog", "bird", "play"):
    v, _ = F.vector([[NEW if t == w else t for t in s] for s in train if w in s], NEW)
    c = float(v @ np.asarray(m.embed(w)))
    assert c >= 0.9999, f"re-fold {w}: cosine {c}"

cands = sorted(w for w in F.vocab if w.isalpha() and w != HOOK and 300 <= freq[F.wid[w]] <= 3000
               and len(with_word.get(w, [])) >= 300)
targets = random.Random(7000).sample(cands, 8)


def hide(sentences, word):
    return [[NEW if t == word else t for t in s] for s in sentences]


def rank(v, word):
    s = E @ v
    return int((s > s[common_pos[F.wid[word]]]).sum()) + 1


def guess(v):
    return F.vocab[int(common[int(np.argmax(E @ v))])]


def draw(word, d):
    pool = list(with_word[word])
    random.Random(7100 + d).shuffle(pool)
    return pool[:64], pool[64:]


def js(p, q):
    mm = (p + q) / 2
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log(a / b), 0.0)))
    return 0.5 * kl(p, mm) + 0.5 * kl(q, mm)


def study(word, other):
    out = {"word": word, "control_word": other, "unseen_sentences": len(with_word[word]), "k": {}}
    draws = [draw(word, d) for d in range(DRAWS)]
    others = [draw(other, d)[0] for d in range(DRAWS)]
    plain = [s for s in unseen if len(s) >= 3]
    for k in KS:
        r_t, r_c1, r_c2 = [], [], []
        for d in range(DRAWS):
            r_t.append(rank(F.vector(hide(draws[d][0][:k], word), NEW)[0], word))
            r_c1.append(rank(F.vector(hide(others[d][:k], other), NEW)[0], word))
            rng = random.Random(7200 + d)
            rs = [list(s) for s in rng.sample(plain, k)]
            for s in rs:
                s[rng.randrange(len(s))] = NEW
            r_c2.append(rank(F.vector(rs, NEW)[0], word))
        out["k"][k] = {"rank_median": float(np.median(r_t)), "rank1": sum(r == 1 for r in r_t), "rank_le5": sum(r <= 5 for r in r_t),
                       "ranks": r_t, "c1_rank_median": float(np.median(r_c1)), "c2_rank_median": float(np.median(r_c2))}
    # M2 on draw 0's held-apart sentences
    frames = []
    for s in draws[0][1]:
        i = s.index(word)
        if 1 <= i <= 25:
            frames.append(s[:i + 1])
        if len(frames) == 60:
            break
    truth = [P.predict(" ".join(f))[1] for f in frames]
    unk = [P.predict(" ".join(hide([f], word)[0]))[1] for f in frames]
    top = lambda p: int(np.argmax(p))
    out["m2"] = {"frames": len(frames), "unknown": {"js_median": float(np.median([js(u, t) for u, t in zip(unk, truth)])),
                                                    "top_match": sum(top(u) == top(t) for u, t in zip(unk, truth))}}
    for k in KS:
        v = F.vector(hide(draws[0][0][:k], word), NEW)[0]
        taught = [P.predict(" ".join(hide([f], word)[0]), {NEW: v})[1] for f in frames]
        out["m2"][k] = {"js_median": float(np.median([js(a, t) for a, t in zip(taught, truth)])),
                        "top_match": sum(top(a) == top(t) for a, t in zip(taught, truth))}
    # the game: draw 0, one sentence at a time
    out["game"] = [{"k": k, "sentence": " ".join(hide([draws[0][0][k - 1]], word)[0]),
                    "guess": guess(F.vector(hide(draws[0][0][:k], word), NEW)[0])} for k in range(1, 17)]
    return out


if __name__ == "__main__":
    res = {"engine_revision": qlm.ENGINE_REVISION, "targets": targets, "common_words": int(len(common)), "candidates": len(cands),
           "results": [study(w, targets[(i + 1) % len(targets)]) for i, w in enumerate(targets)]}
    res["hook"] = study(HOOK, targets[0])
    r16 = [r["k"][16] for r in res["results"]]
    m64 = [(r["m2"][64]["js_median"], r["m2"]["unknown"]["js_median"]) for r in res["results"]]
    res["readings"] = {
        "represented": {"targets_rank_le10_at16": sum(x["rank_median"] <= 10 for x in r16),
                        "controls_all_gt100_at16": all(x["c1_rank_median"] > 100 and x["c2_rank_median"] > 100 for x in r16)},
        "used": {"targets_js_below_unknown_at64": sum(a < b for a, b in m64)}}
    res["readings"]["represented"]["pass"] = (res["readings"]["represented"]["targets_rank_le10_at16"] >= 6
                                              and res["readings"]["represented"]["controls_all_gt100_at16"])
    res["readings"]["used"]["pass"] = res["readings"]["used"]["targets_js_below_unknown_at64"] >= 6
    os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"), exist_ok=True)
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"e7-{qlm.ENGINE_REVISION[:7]}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("targets:", targets)
    for r in res["results"] + [res["hook"]]:
        k16 = r["k"][16]
        print(f"{r['word']:>10}: k=16 median rank {k16['rank_median']:>5} (rank 1 in {k16['rank1']}/20), "
              f"C1 {k16['c1_rank_median']}, C2 {k16['c2_rank_median']}; JS@64 {r['m2'][64]['js_median']:.3f} vs unknown {r['m2']['unknown']['js_median']:.3f}")
    print("readings:", json.dumps(res["readings"]))
