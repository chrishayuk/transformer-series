"""E4 analysis (protocol-E4.md §4-5). Run once: .venv/bin/python e4/analyse.py R4"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
set_name = sys.argv[1]
items = json.loads((HERE / "sets" / f"{set_name}.json").read_text())["items"]
res = [json.loads((HERE / "out" / set_name / f"{it['seed']}.json").read_text()) for it in items]
n, arms = len(res), list(res[0]["arms"])


def w(r, arm, head, where):
    src = r["base"] if arm == "base" else r["arms"][arm]
    return src["weights"][head][where]


def col(arm, key):
    return np.array([r["arms"][arm][key] for r in res])


summary = {"set": set_name, "n": n,
           "baseline": {"top1_correct": sum(r["base"]["top1_is"] == "correct" for r in res),
                        "M_mean": float(np.mean([r["base"]["M"] for r in res])),
                        "L5H5": {k: float(np.mean([w(r, "base", "L5H5", k) for r in res])) for k in ("s", "s_star", "s_ctrl")}},
           "arms": {}}
for a in arms:
    tops = [r["arms"][a]["top1_is"] for r in res]
    heads = [h for h in res[0]["arms"][a]["weights"] if all(h in r["arms"][a]["weights"] for r in res)]  # amendment 1: per-item D heads differ
    summary["arms"][a] = {
        "dM_mean": float(col(a, "dM").mean()), "dM_median": float(np.median(col(a, "dM"))),
        "decoy_switch": tops.count("decoy"), "still_correct": tops.count("correct"), "other": tops.count("other"),
        "weights_mean": {h: {k: float(np.mean([w(r, a, h, k) for r in res])) for k in ("s", "s_star", "s_ctrl")} for h in heads},
    }

ws = np.array([w(r, "A_move", "L5H5", "s") for r in res]); wstar = np.array([w(r, "A_move", "L5H5", "s_star") for r in res])
w0s = np.array([w(r, "base", "L5H5", "s") for r in res])
wrong_s = np.array([abs(w(r, "A_wrong", "L5H5", "s") - w(r, "base", "L5H5", "s")) for r in res])
wrong_ctrl = np.array([w(r, "A_wrong", "L5H5", "s_ctrl") - w(r, "base", "L5H5", "s_ctrl") for r in res])
local = max(float(col(a, "local_invariance_max").max()) for a in arms)
fired = all(r["arms"][a]["applied"] == r["arms"][a]["declared"] and not r["arms"][a]["refusal"] for r in res for a in arms)
hf = np.array([r["arms"][a]["hf_max_abs"] for r in res for a in arms])
hf_top1 = sum(r["arms"][a]["hf_top1"] != r["arms"][a]["top1"] for r in res for a in arms)
gates = {
    "G1_integrity": {"local_invariance_max": local, "all_fired_no_refusal": fired, "pass": local == 0.0 and fired},
    "G2_addressing": {"s_star_gt_s": int((wstar > ws).sum()), "mean_drop_s": float((w0s - ws).mean()),
                      "mean_s_star": float(wstar.mean()),
                      "pass": bool((wstar > ws).sum() >= 40 and (w0s - ws).mean() >= 0.50)},
    "G3_specificity": {"wrong_mean_abs_change_s": float(wrong_s.mean()), "wrong_mean_rise_s_ctrl": float(wrong_ctrl.mean()),
                       "pass": bool(wrong_s.mean() < 0.05 and wrong_ctrl.mean() < 0.05)},
    "G4_reproducibility": {"hf_max_abs": float(hf.max()), "runs_over_1e-3": int((hf > 1e-3).sum()),
                           "hf_top1_disagreements": hf_top1, "runs": int(hf.size), "pass": bool((hf > 1e-3).sum() <= 5)},
}
gates["E4_pass"] = all(g["pass"] for g in gates.values())
summary["gates"] = gates
(HERE / f"results-{set_name}.json").write_text(json.dumps(summary, indent=1))

b = summary["baseline"]
print(f"== {set_name} n={n} baseline correct {b['top1_correct']}/{n} M {b['M_mean']:.2f} "
      f"L5H5 s {b['L5H5']['s']:.3f} s* {b['L5H5']['s_star']:.3f} s** {b['L5H5']['s_ctrl']:.3f}")
print(f"{'arm':11s} {'dM':>6s} {'decoy':>5s} {'corr':>5s} {'other':>5s}   intervened-head weights s / s* / s**")
for a, v in summary["arms"].items():
    hw = "  ".join(f"{h} {x['s']:.2f}/{x['s_star']:.2f}/{x['s_ctrl']:.2f}" for h, x in v["weights_mean"].items()
                   if h in {"L5H5"} | ({"L5H1"} if a.startswith(("B", "C")) else set()) | ({"L6H9", "L7H10", "L7H2"} if a.startswith("C") else set()))
    print(f"{a:11s} {v['dM_mean']:6.2f} {v['decoy_switch']:5d} {v['still_correct']:5d} {v['other']:5d}   {hw}")
for k, g in gates.items():
    print(k, g if not isinstance(g, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in g.items()})
