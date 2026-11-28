"""Run one E2 sequence set through LARQL (instrument) and HF transformers (parity).

Usage: .venv/bin/python e2/run.py <set> [--workers 8]
Sets: discovery | heldout | control_nonrepeat | control_shuffled
Sealed sets (everything but discovery) refuse to run until e2/selection.json exists.

Per sequence writes e2/out/<set>/<seed>.npz with:
  A      [12,12,N,N] float32  LARQL attention (layer, head, dest, src)
  lp     [N, V_seq]   float64 LARQL layer-11 lens logprobs for the sequence's own token ids
  ids    [V_seq]              those token ids
  tokens [N]
and <seed>.json with parity numbers and the LARQL receipt. Raw record kept as <seed>.jsonl.gz.
"""
import argparse, gzip, hashlib, json, os, shutil, subprocess, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
LARQL = "/Users/christopherhay/chris-source/larql-gpt2/target/release/larql"
CONTAINER = str(ROOT.parent.parent.parent / "models" / "gpt2.vindex3")
HF_ID = "openai-community/gpt2"
ATTN_TOL, LP_TOL = 1e-4, 1e-3  # per-sequence parity gates (protocol §6)
L, H = 12, 12

_model = None


def hf():
    global _model
    if _model is None:
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        from transformers import GPT2LMHeadModel
        torch.set_num_threads(1)
        _model = GPT2LMHeadModel.from_pretrained(HF_ID, attn_implementation="eager").eval()
    return _model


def run_one(args):
    set_name, seq = args
    out = ROOT / "out" / set_name
    seed, tokens = seq["seed"], seq["tokens"]
    if (out / f"{seed}.json").exists():
        return seed, "cached"
    N = len(tokens)
    ids = sorted(set(tokens[1:]))
    rec = out / f"{seed}.jsonl"
    cmd = [LARQL, "vindex3", "observe", CONTAINER, "--backend", "reference",
           "--tokens", ",".join(map(str, tokens)), "--heads", "--heads-top-k", str(N),
           "--lens-tokens", ",".join(map(str, ids)), "--lens-layers", "11", "--lens-top-k", "1",
           "--record", str(rec), "--run-id", f"e2-{set_name}-{seed}"]
    subprocess.run(cmd, check=True, capture_output=True)

    A = np.zeros((L, H, N, N), dtype=np.float32)
    lp = np.full((N, len(ids)), np.nan)
    col = {t: j for j, t in enumerate(ids)}
    receipt = None
    for line in open(rec):
        e = json.loads(line)
        k = e.get("kind")
        if k == "head_write":
            for s in e["sources"]:
                A[e["layer"], e["head"], e["position"], s["position"]] = s["weight"]
        elif k == "readout":
            for t in e["tokens"]:
                lp[e["position"], col[t["id"]]] = t["logprob"]
        elif "receipt" in e:
            receipt = e["receipt"]

    import torch
    with torch.no_grad():
        o = hf()(torch.tensor([tokens]), output_attentions=True)
    hfA = np.stack([a[0].numpy() for a in o.attentions])
    hflp = torch.log_softmax(o.logits[0].double(), -1).numpy()[:, ids]
    parity = {"attn_max_abs": float(np.abs(A - hfA).max()),
              "lp_max_abs": float(np.abs(lp - hflp).max()),
              "row_sum_min": float(A.sum(-1).min()), "row_sum_max": float(A.sum(-1).max())}
    parity["pass"] = parity["attn_max_abs"] <= ATTN_TOL and parity["lp_max_abs"] <= LP_TOL

    np.savez_compressed(out / f"{seed}.npz", A=A, lp=lp, ids=np.array(ids), tokens=np.array(tokens))
    with open(rec, "rb") as f, gzip.open(str(rec) + ".gz", "wb") as g:
        shutil.copyfileobj(f, g)
    rec.unlink()
    (out / f"{seed}.json").write_text(json.dumps({"seed": seed, "parity": parity, "receipt": receipt}))
    return seed, parity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.set != "discovery":
        sel = ROOT / "selection.json"
        if not sel.exists():
            sys.exit(f"{a.set} is sealed: run discovery and write selection.json first")
        print("selection.json sha256", hashlib.sha256(sel.read_bytes()).hexdigest())
    data = json.loads((ROOT / "sequences" / f"{a.set}.json").read_text())
    (ROOT / "out" / a.set).mkdir(parents=True, exist_ok=True)
    jobs = [(a.set, s) for s in data["sequences"]]
    with ProcessPoolExecutor(a.workers) as ex:
        for seed, r in ex.map(run_one, jobs):
            print(seed, r, flush=True)


if __name__ == "__main__":
    main()
