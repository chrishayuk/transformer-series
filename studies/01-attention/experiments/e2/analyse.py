"""E2 analysis. Definitions are protocol-E2.md §4; do not change after freeze.

  .venv/bin/python e2/analyse.py discovery          -> writes e2/selection.json (primary heads), refuses to overwrite
  .venv/bin/python e2/analyse.py heldout|control_nonrepeat|control_shuffled  -> prints metrics, writes e2/results-<set>.json
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
T = 50


def load(set_name):
    data = json.loads((ROOT / "sequences" / f"{set_name}.json").read_text())
    rows = []
    for s in data["sequences"]:
        meta = json.loads((ROOT / "out" / set_name / f"{s['seed']}.json").read_text())
        z = np.load(ROOT / "out" / set_name / f"{s['seed']}.npz")
        rows.append((s, meta, z))
    return data["kind"], rows


def next_lp(z, i):
    """logprob at position i of the token at position i+1"""
    tokens, ids = list(z["tokens"]), list(z["ids"])
    return z["lp"][i, ids.index(tokens[i + 1])]


def delta_lp(z):
    """§4.1: mean next-token logprob over copy-2 positions T+1..2T-1 minus copy-1 positions 1..T-1"""
    return np.mean([next_lp(z, i) for i in range(T + 1, 2 * T)]) - np.mean([next_lp(z, i) for i in range(1, T)])


def induction(z, kind):
    """§4.2: per-head mean attention from each copy-2 destination to its induction source -> [12,12]"""
    A, tok = z["A"], list(z["tokens"])
    if kind in ("repeated", "nonrepeat"):  # positional: dest T+j -> src j+1, j=1..T-1
        pairs = [(i, i - T + 1) for i in range(T + 1, 2 * T)]
    else:  # shuffled, token-defined: dest i holding x -> position after x's copy-1 occurrence
        first = {tok[p]: p for p in range(1, T + 1)}
        pairs = [(i, first[tok[i]] + 1) for i in range(T + 1, 2 * T + 1) if first[tok[i]] < T]
    return np.mean([A[:, :, d, s] for d, s in pairs], axis=0)


def prev_token(z):
    """§4.3: per-head mean attention from i to i-1, i = 2..2T"""
    A = z["A"]
    return np.mean([A[:, :, i, i - 1] for i in range(2, A.shape[2])], axis=0)


def ranked(m):
    return [(int(l), int(h), float(m[l, h])) for l, h in zip(*np.unravel_index(np.argsort(-m, axis=None, kind="stable"), m.shape))]


def main():
    set_name = sys.argv[1]
    kind, rows = load(set_name)
    excluded = [s["seed"] for s, meta, _ in rows if not meta["parity"]["pass"]]
    rows = [r for r in rows if r[1]["parity"]["pass"]]
    parity = {"attn_max_abs": max(r[1]["parity"]["attn_max_abs"] for r in rows),
              "lp_max_abs": max(r[1]["parity"]["lp_max_abs"] for r in rows)}
    deltas = np.array([delta_lp(z) for _, _, z in rows])
    ind = np.stack([induction(z, kind) for _, _, z in rows])  # [n,12,12]
    prev = np.stack([prev_token(z) for _, _, z in rows])
    summary = {"set": set_name, "kind": kind, "n": len(rows), "excluded_parity": excluded, "parity_worst": parity,
               "delta_lp_mean": float(deltas.mean()), "delta_lp_median": float(np.median(deltas)),
               "delta_lp_min": float(deltas.min()), "frac_delta_ge_5": float((deltas >= 5).mean()),
               "copy1_mean_lp": float(np.mean([np.mean([next_lp(z, i) for i in range(1, T)]) for _, _, z in rows])),
               "copy2_mean_lp": float(np.mean([np.mean([next_lp(z, i) for i in range(T + 1, 2 * T)]) for _, _, z in rows])),
               "induction_top10": ranked(ind.mean(0))[:10], "prev_token_top5": ranked(prev.mean(0))[:5]}

    if set_name == "discovery":
        sel_path = ROOT / "selection.json"
        if sel_path.exists():
            sys.exit("selection.json exists; selection is frozen")
        top = ranked(ind.mean(0))
        pl, ph, _ = top[0]
        prev_cands = [x for x in ranked(prev.mean(0)) if x[0] < pl]
        sel = {"primary_induction_head": {"layer": pl, "head": ph, "discovery_mean": top[0][2]},
               "secondary_induction_heads": [{"layer": l, "head": h, "discovery_mean": v} for l, h, v in top[1:5]],
               "primary_prev_token_head": {"layer": prev_cands[0][0], "head": prev_cands[0][1], "discovery_mean": prev_cands[0][2]},
               "rule": "protocol-E2.md §5: argmax discovery mean induction score; prev-token head = argmax discovery mean prev-token score in layers below the primary",
               "discovery_sha256": hashlib.sha256((ROOT / "sequences" / "discovery.json").read_bytes()).hexdigest()}
        sel_path.write_text(json.dumps(sel, indent=1))
        summary["selection"] = sel
    else:
        sel = json.loads((ROOT / "selection.json").read_text())
        p = sel["primary_induction_head"]
        per_seq = ind[:, p["layer"], p["head"]]
        summary["primary"] = {"head": f"L{p['layer']}H{p['head']}", "mean": float(per_seq.mean()), "min": float(per_seq.min()),
                              "n_ge_0.70": int((per_seq >= 0.70).sum()), "per_seq": per_seq.round(4).tolist()}
        summary["secondary"] = {f"L{s['layer']}H{s['head']}": float(ind[:, s["layer"], s["head"]].mean()) for s in sel["secondary_induction_heads"]}
        q = sel["primary_prev_token_head"]
        summary["prev_token_primary_mean"] = float(prev[:, q["layer"], q["head"]].mean())
        if kind == "repeated":
            summary["G1_pass"] = bool(deltas.mean() >= 5.0)
            summary["G2_pass"] = bool(summary["primary"]["n_ge_0.70"] >= 45)
        elif kind == "nonrepeat":
            summary["C1_pass"] = bool(abs(deltas.mean()) < 1.0)
            summary["C2_pass"] = bool(per_seq.mean() < 0.10)
        else:
            summary["S1_pass"] = bool(per_seq.mean() >= 0.50)
        summary["instrument_pass"] = len(excluded) <= 5
    (ROOT / f"results-{set_name}.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "primary" or True}, indent=1)[:4000])


if __name__ == "__main__":
    main()
