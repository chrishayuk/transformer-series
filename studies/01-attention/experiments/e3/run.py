"""Run E3 (protocol-E3.md) for one set: .venv/bin/python e3/run.py R|W [--workers 8]

Per item writes e3/out/<set>/<seed>.json with every run's measures (§4), and keeps the raw
records (gzipped) for base, C_transplant and E3c only.
"""
import argparse, gzip, json, os, shutil, subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LARQL = "/Users/christopherhay/chris-source/larql-gpt2/target/release/larql"
CONTAINER = str(HERE.parent.parent.parent / "models" / "gpt2.vindex3")
INDUCTION = [(5, 5), (5, 1), (6, 9), (7, 10), (7, 2)]
PREV = (4, 11)
ARMS = {"A": [(5, 5)], "B": [(5, 5), (5, 1)], "C": INDUCTION}
KEEP_RAW = {"base", "C_transplant", "E3c"}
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
    """Independent implementation: decode with a cache, overwrite V rows after their source is appended."""
    import torch
    from transformers import DynamicCache
    cache = DynamicCache()
    with torch.no_grad():
        for p, t in enumerate(tokens):
            out = hf()(torch.tensor([[t]]), cache=cache, use_cache=True)
            for (l, h, s), vec in rows.items():
                if s == p:
                    cache.layers[l].values[0, h, s, :] = torch.from_numpy(vec)
    return torch.log_softmax(out.logits[0, -1].double(), -1).numpy()


def observe(work, name, tokens, extra):
    rec = work / f"{name}.jsonl"
    cmd = [LARQL, "vindex3", "observe", CONTAINER, "--backend", "reference",
           "--tokens", ",".join(map(str, tokens)), "--record", str(rec), "--run-id", name] + extra
    subprocess.run(cmd, check=True, capture_output=True)
    return rec


def parse(rec):
    """Full attention A[l,h,dest,src] and the receipt."""
    A, receipt = None, None
    rows = []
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
    toks, d, s, s2 = it["tokens"], it["d"], it["s"], it["s2"]
    n = len(toks)
    heads_flags = ["--heads", "--heads-top-k", str(n)]

    # Base and donors.
    rec = observe(work, "base", toks, heads_flags + ["--logprobs-out", str(work / "base_lp.json")])
    A0, _ = parse(rec)
    lp0 = np.array(json.loads((work / "base_lp.json").read_text())["logprobs"])
    every = sorted(set(INDUCTION) | {tuple(h) for k in ("D_A", "D_B", "D_C") for h in it["heads"][k]})
    donor_s = list(toks); donor_s[s] = it["donor"]
    observe(work, "donor_s", donor_s, ["--capture-values", ",".join(f"{l}:{h}:{s}" for l, h in every),
                                       "--capture-values-out", str(work / "donor_s.json")])
    donor_s2 = list(toks); donor_s2[s2] = it["donor"]
    observe(work, "donor_s2", donor_s2, ["--capture-values", ",".join(f"{l}:{h}:{s2}" for l, h in INDUCTION),
                                         "--capture-values-out", str(work / "donor_s2.json")])
    captured = {}
    for f in ("donor_s", "donor_s2"):
        for c in json.loads((work / f"{f}.json").read_text())["captures"]:
            captured[(f, c["layer"], c["kv_head"], c["position"])] = np.array(c["values"], dtype=np.float32)

    # Arms: name -> list of (layer, head, position, kind, capture file or None)
    arms = {}
    for arm, heads in list(ARMS.items()) + [(k, [tuple(h) for h in it["heads"][k]]) for k in ("D_A", "D_B", "D_C")]:
        for kind in ("transplant", "zero"):
            arms[f"{arm}_{kind}"] = [(l, h, s, kind, "donor_s") for l, h in heads]
    arms["C_pos_transplant"] = [(l, h, s2, "transplant", "donor_s2") for l, h in INDUCTION]
    arms["E3c"] = [(PREV[0], PREV[1], s - 1, "zero", None)]
    arms["E3c_ctrl"] = [(l, h, s - 1, "zero", None) for l, h in it["heads"]["E3c_ctrl"]]

    def measures(lp):
        others = np.delete(lp, it["correct"])
        top = int(np.argmax(lp))
        return {"M": float(lp[it["correct"]] - others.max()), "lp_correct": float(lp[it["correct"]]),
                "lp_donor": float(lp[it["donor"]]), "top1": top,
                "top1_is": "correct" if top == it["correct"] else "donor" if top == it["donor"] else "other"}

    result = {"seed": it["seed"], "d": d, "s": s, "s2": s2, "n": n,
              "base": {**measures(lp0), "L5H5_ds": float(A0[5, 5, d, s])}, "arms": {}}
    for name, entries in arms.items():
        decl = {"interventions": []}
        rows = {}
        for l, h, p, kind, src in entries:
            e = {"layer": l, "kv_head": h, "positions": [p]}
            if kind == "zero":
                e["kind"] = "zero"
                rows[(l, h, p)] = np.zeros(64, dtype=np.float32)
            else:
                e["kind"] = "replace"
                e["vector"] = {"file": f"{src}.json", "layer": l, "kv_head": h, "position": p}
                rows[(l, h, p)] = captured[(src, l, h, p)]
            decl["interventions"].append(e)
        (work / f"{name}.decl.json").write_text(json.dumps(decl))
        rec = observe(work, name, toks, heads_flags + ["--intervene", str(work / f"{name}.decl.json"),
                                                       "--logprobs-out", str(work / f"{name}_lp.json")])
        A, receipt = parse(rec)
        lp = np.array(json.loads((work / f"{name}_lp.json").read_text())["logprobs"])
        (work / f"{name}_lp.json").unlink()
        lmin = min(l for l, *_ in entries)
        local = float(np.abs(A[: lmin + 1] - A0[: lmin + 1]).max())
        above = float(np.abs(A[lmin + 1:] - A0[lmin + 1:]).max()) if lmin + 1 < L else 0.0
        intervened_heads_final = {f"L{l}H{h}": float(np.abs(A[l, h, d] - A0[l, h, d]).max()) for l, h, *_ in entries}
        hf_lp = hf_logprobs(toks, rows)
        result["arms"][name] = {
            **measures(lp), "dM": result["base"]["M"] - measures(lp)["M"],
            "L5H5_ds": float(A[5, 5, d, s]),
            "local_invariance_max": local, "above_layers_max": above,
            "intervened_heads_final_row_max": intervened_heads_final,
            "declared": receipt["value_interventions_declared"], "applied": receipt["value_interventions_applied"],
            "refusal": receipt.get("value_intervention_refusal"),
            "hf_max_abs": float(np.abs(hf_lp - lp).max()), "hf_top1": int(np.argmax(hf_lp)),
        }
        if name in KEEP_RAW:
            with open(rec, "rb") as f, gzip.open(str(rec) + ".gz", "wb") as g:
                shutil.copyfileobj(f, g)
        rec.unlink()
    for keep in KEEP_RAW & {"base"}:
        p = work / f"{keep}.jsonl"
        with open(p, "rb") as f, gzip.open(str(p) + ".gz", "wb") as g:
            shutil.copyfileobj(f, g)
        p.unlink()
    for junk in ("donor_s.jsonl", "donor_s2.jsonl"):
        (work / junk).unlink(missing_ok=True)
    dst.write_text(json.dumps(result))
    return it["seed"], {k: (v["top1_is"], round(v["dM"], 2)) for k, v in result["arms"].items() if k.startswith(("C_t", "E3c"))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    items = json.loads((HERE / "sets" / f"{a.set}.json").read_text())["items"][: a.limit]
    (HERE / "out" / a.set).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex:
        for seed, r in ex.map(run_item, [(a.set, it) for it in items]):
            print(seed, r, flush=True)


if __name__ == "__main__":
    main()
