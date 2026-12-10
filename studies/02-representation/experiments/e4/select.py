"""E4 discovery: apply the selection rules of protocol-E4-draft.md (v3, "Discovery") to the 50 discovery pairs.

Writes out/discovery/records-NN.json (every labelled record, as LARQL returned it) and out/discovery/selection.json
(every head's score, the rules' choices, and the binary that produced them). Reads only pairs-discovery.json; the
held-out pairs are never opened here.

    LARQL=/path/to/larql python3 -I select.py
"""
import hashlib, json, pathlib, random, statistics, subprocess, sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import lql  # noqa: E402

HERE = pathlib.Path(__file__).parent
OUT = HERE / "out" / "discovery"
BOS, VOCAB, RAND_LEN = 50256, 50257, 20

# The rules (protocol v3); changing any of these after discovery has run is a protocol change.
INDUCTION_MIN, INDUCTION_MAX, INDUCTION_FALLBACK = 0.30, 5, 3
PREV_MIN, PREV_MAX = 0.50, 3
DUP_MIN = 0.30
RANDOM_TOKENS_SEED, RANDOM_HEADS_SEED = 3000, 4000


def layer(h):
    return int(h[1:h.index("H")])


def order(scores, keep):
    """Heads by score, highest first; ties by (layer, head)."""
    hs = [h for h in scores if keep(h)]
    return sorted(hs, key=lambda h: (-scores[h], layer(h), int(h[h.index("H") + 1:])))


def prev_scores(record):
    """{head: score} from a PREVIOUS TOKEN record (schema checked on first use)."""
    data = record["data"]
    rows = data.get("heads", data) if isinstance(data, dict) else data
    out = {}
    for r in rows:
        out[r["head"] if "head" in r else f"L{r['layer']}H{r['index']}"] = float(r["score"])
    assert len(out) == 144, f"PREVIOUS TOKEN gave {len(out)} heads"
    return out


def main():
    pairs = json.loads((HERE / "pairs-discovery.json").read_text())["pairs"]
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(RANDOM_TOKENS_SEED)
    rand_seqs = [[BOS] + [rng.randrange(VOCAB - 1) for _ in range(RAND_LEN)] for _ in pairs]

    on_a, on_apred, prev = {h: [] for h in lql.ALL_HEADS}, {h: [] for h in lql.ALL_HEADS}, {h: [] for h in lql.ALL_HEADS}
    for i, (pair, rs) in enumerate(zip(pairs, rand_seqs)):
        recs = lql.run(lql.select_program(pair, rs))
        (OUT / f"records-{i:02d}.json").write_text(json.dumps(recs) + "\n")
        runs = recs["select.base"]["data"]["runs"]
        assert len(runs) == 1
        pos = pair["positions"]
        wa, wp = lql.watch_on(runs[0], pos["a"]), lql.watch_on(runs[0], pos["a_pred"])
        assert len(wa) == 144
        for h in lql.ALL_HEADS:
            on_a[h].append(wa[h]); on_apred[h].append(wp[h])
        ps, pr = prev_scores(recs["select.prev_sentence"]), prev_scores(recs["select.prev_random"])
        for h in lql.ALL_HEADS:
            prev[h] += [ps[h], pr[h]]
        print(f"pair {i:02d} done", flush=True)

    ind = {h: statistics.median(v) for h, v in on_a.items()}
    dup = {h: statistics.median(v) for h, v in on_apred.items()}
    prv = {h: statistics.fmean(v) for h, v in prev.items()}

    induction = [h for h in order(ind, lambda h: layer(h) > 0) if ind[h] >= INDUCTION_MIN][:INDUCTION_MAX]
    induction_fallback = not induction
    if induction_fallback:
        induction = order(ind, lambda h: layer(h) > 0)[:INDUCTION_FALLBACK]
    first = min(layer(h) for h in induction)
    previous = [h for h in order(prv, lambda h: layer(h) < first) if prv[h] >= PREV_MIN][:PREV_MAX]
    dup_best = order(dup, lambda h: layer(h) == 0)[0]
    duplicate = [dup_best] if dup[dup_best] >= DUP_MIN else []
    Lq = first - 1
    pool = sorted(h for h in lql.ALL_HEADS if h not in set(induction) | set(previous) | set(duplicate)
                  and layer(h) in {layer(p) for p in previous})
    random_heads = sorted(random.Random(RANDOM_HEADS_SEED).sample(pool, len(previous))) if previous else []

    binary = subprocess.run([lql.LARQL, "--version"], capture_output=True, text=True).stdout.strip()
    with open(subprocess.run(["which", lql.LARQL], capture_output=True, text=True).stdout.strip() or lql.LARQL, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    sel = {
        "rules": {"induction": [INDUCTION_MIN, INDUCTION_MAX, INDUCTION_FALLBACK], "previous_token": [PREV_MIN, PREV_MAX],
                  "duplicate": DUP_MIN, "seeds": {"random_tokens": RANDOM_TOKENS_SEED, "random_heads": RANDOM_HEADS_SEED}},
        "chosen": {"induction_heads": induction, "induction_heads_label": "target-attending (selected by attention to the target; function not established)", "induction_fallback": induction_fallback, "previous_token_heads": previous,
                   "duplicate_heads": duplicate, "Lq": Lq, "random_heads": random_heads},
        "top_scores": {"induction": [(h, round(ind[h], 4)) for h in order(ind, lambda h: layer(h) > 0)[:10]],
                       "previous_token": [(h, round(prv[h], 4)) for h in order(prv, lambda h: True)[:10]],
                       "duplicate_L0": [(h, round(dup[h], 4)) for h in order(dup, lambda h: layer(h) == 0)[:5]]},
        "scores": {"induction": ind, "previous_token": prv, "duplicate": dup},
        "binary": {"version": binary, "sha256": sha, "path": lql.LARQL}, "model": lql.MODEL, "pairs": len(pairs),
    }
    (OUT / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    print(json.dumps(sel["chosen"]), "\n", json.dumps(sel["top_scores"], indent=1))


if __name__ == "__main__":
    main()
