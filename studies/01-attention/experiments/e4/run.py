"""Run E4 (protocol-E4.md) on a set: .venv/bin/python e4/run.py R4 [--workers 12]

Per item writes e4/out/<set>/<seed>.json with every run's measures (§4).
"""
import argparse, json, os, subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LARQL = "/Users/christopherhay/chris-source/larql-gpt2/target/release/larql"
CONTAINER = str(HERE.parent.parent.parent / "models" / "gpt2.vindex3")
INDUCTION = [(5, 5), (5, 1), (6, 9), (7, 10), (7, 2)]
L = H = 12
_model = None


def hf():
    global _model
    if _model is None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import GPT2LMHeadModel
        torch.set_num_threads(1)
        _model = GPT2LMHeadModel.from_pretrained("openai-community/gpt2", attn_implementation="eager").eval()
    return _model


def hf_logprobs(tokens, rows):
    """Independent implementation: decode with a cache; overwrite cached K rows after their position is appended."""
    import torch
    from transformers import DynamicCache
    cache = DynamicCache()
    with torch.no_grad():
        for p, t in enumerate(tokens):
            out = hf()(torch.tensor([[t]]), cache=cache, use_cache=True)
            for (l, h, s), vec in rows.items():
                if s == p:
                    cache.layers[l].keys[0, h, s, :] = torch.from_numpy(vec)
    return torch.log_softmax(out.logits[0, -1].double(), -1).numpy()


def observe(work, name, tokens, extra):
    rec = work / f"{name}.jsonl"
    cmd = [LARQL, "vindex3", "observe", CONTAINER, "--backend", "reference",
           "--tokens", ",".join(map(str, tokens)), "--record", str(rec), "--run-id", name] + extra
    subprocess.run(cmd, check=True, capture_output=True)
    return rec


def parse(rec):
    A, receipt, rows = None, None, []
    for line in open(rec):
        e = json.loads(line)
        if e.get("kind") == "head_write":
            rows.append(e)
        elif "receipt" in e:
            receipt = e["receipt"]
        elif "header" in e:
            n = len(e["header"]["identity"]["tokens"])
            A = np.zeros((L, H, n, n), dtype=np.float32)
    for e in rows:
        for s in e["sources"]:
            A[e["layer"], e["head"], e["position"], s["position"]] = s["weight"]
    return A, receipt


def run_item(args):
    set_name, it = args
    out = HERE / "out" / set_name
    dst = out / f"{it['seed']}.json"
    if dst.exists():
        return it["seed"], "cached"
    work = out / f"work-{it['seed']}"
    work.mkdir(parents=True, exist_ok=True)
    toks, d, s, s_star, s_ctrl = it["tokens"], it["d"], it["s"], it["s_star"], it["s_ctrl"]
    n = len(toks)
    heads_flags = ["--heads", "--heads-top-k", str(n)]
    every = sorted(set(INDUCTION) | {tuple(it["D_head"])})

    rec = observe(work, "base", toks, heads_flags + ["--logprobs-out", str(work / "base_lp.json")])
    A0, _ = parse(rec)
    rec.unlink()
    lp0 = np.array(json.loads((work / "base_lp.json").read_text())["logprobs"])

    donors = {"erase": (s - 1, it["r1"], s), "redirect": (s_star - 1, it["current"], s_star),
              "wrong": (s_ctrl - 1, it["r2"], s_ctrl)}
    captured = {}
    for name, (at, token, key_pos) in donors.items():
        t = list(toks); t[at] = token
        observe(work, f"donor_{name}", t, ["--capture-keys", ",".join(f"{l}:{h}:{key_pos}" for l, h in every),
                                           "--capture-keys-out", str(work / f"donor_{name}.json")])
        (work / f"donor_{name}.jsonl").unlink()
        for c in json.loads((work / f"donor_{name}.json").read_text())["captures"]:
            captured[(name, c["layer"], c["kv_head"], c["position"])] = np.array(c["values"], dtype=np.float32)

    def entries(heads, which):
        return [(l, h, donors[w][2], w) for l, h in heads for w in which]

    arms = {
        "A_erase": entries([(5, 5)], ["erase"]),
        "A_redirect": entries([(5, 5)], ["redirect"]),
        "A_move": entries([(5, 5)], ["erase", "redirect"]),
        "A_wrong": entries([(5, 5)], ["wrong"]),
        "B_move": entries([(5, 5), (5, 1)], ["erase", "redirect"]),
        "C_move": entries(INDUCTION, ["erase", "redirect"]),
        "D_move": entries([tuple(it["D_head"])], ["erase", "redirect"]),
    }

    def measures(lp):
        others = np.delete(lp, it["correct"])
        top = int(np.argmax(lp))
        return {"M": float(lp[it["correct"]] - others.max()), "lp_correct": float(lp[it["correct"]]),
                "lp_decoy": float(lp[it["decoy"]]), "top1": top,
                "top1_is": "correct" if top == it["correct"] else "decoy" if top == it["decoy"] else "other"}

    def weights(A, heads):
        return {f"L{l}H{h}": {"s": float(A[l, h, d, s]), "s_star": float(A[l, h, d, s_star]),
                              "s_ctrl": float(A[l, h, d, s_ctrl])} for l, h in heads}

    tracked = sorted(set(INDUCTION) | {tuple(it["D_head"])})
    result = {"seed": it["seed"], "d": d, "s": s, "s_star": s_star, "s_ctrl": s_ctrl, "n": n,
              "base": {**measures(lp0), "weights": weights(A0, tracked)}, "arms": {}}
    for name, ents in arms.items():
        decl = {"interventions": [
            {"layer": l, "kv_head": h, "row": "key", "positions": [p], "kind": "replace",
             "vector": {"file": f"donor_{w}.json", "layer": l, "kv_head": h, "position": p, "row": "key"}}
            for l, h, p, w in ents]}
        (work / f"{name}.decl.json").write_text(json.dumps(decl))
        rec = observe(work, name, toks, heads_flags + ["--intervene", str(work / f"{name}.decl.json"),
                                                       "--logprobs-out", str(work / f"{name}_lp.json")])
        A, receipt = parse(rec)
        rec.unlink()
        lp = np.array(json.loads((work / f"{name}_lp.json").read_text())["logprobs"])
        (work / f"{name}_lp.json").unlink()
        heads_here = {(l, h) for l, h, *_ in ents}
        others_l5 = [h for h in range(H) if (5, h) not in heads_here]
        local = max(float(np.abs(A[:5] - A0[:5]).max()), float(np.abs(A[5, others_l5] - A0[5, others_l5]).max()))
        rows = {(l, h, p): captured[(w, l, h, p)] for l, h, p, w in ents}
        hf_lp = hf_logprobs(toks, rows)
        m = measures(lp)
        result["arms"][name] = {
            **m, "dM": result["base"]["M"] - m["M"], "weights": weights(A, tracked),
            "local_invariance_max": local,
            "declared": receipt["cache_row_interventions_declared"],
            "applied": receipt["cache_row_interventions_applied"],
            "refusal": receipt.get("cache_row_intervention_refusal"),
            "hf_max_abs": float(np.abs(hf_lp - lp).max()), "hf_top1": int(np.argmax(hf_lp)),
        }
    dst.write_text(json.dumps(result))
    a = result["arms"]["A_move"]["weights"]["L5H5"]
    return it["seed"], {"A_move L5H5 s/s*": (round(a["s"], 3), round(a["s_star"], 3)),
                        "C_move": result["arms"]["C_move"]["top1_is"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    items = json.loads((HERE / "sets" / f"{a.set}.json").read_text())["items"]
    (HERE / "out" / a.set).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for seed, r in ex.map(run_item, [(a.set, it) for it in items]):
            print(seed, r, flush=True)


if __name__ == "__main__":
    main()
