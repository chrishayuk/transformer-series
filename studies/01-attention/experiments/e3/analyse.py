"""E3 analysis (protocol-E3.md §4-5). Run once per set: .venv/bin/python e3/analyse.py R|W

Gates are evaluated on R. W reports the same quantities and gate criteria as a replication
(labelled `replication_*`), and does not gate.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
set_name = sys.argv[1]
items = json.loads((HERE / "sets" / f"{set_name}.json").read_text())["items"]
res = [json.loads((HERE / "out" / set_name / f"{it['seed']}.json").read_text()) for it in items]
n = len(res)
arms = list(res[0]["arms"])


def col(arm, key):
    return np.array([r["arms"][arm][key] for r in res])


summary = {"set": set_name, "n": n,
           "baseline": {"top1_correct": int(sum(r["base"]["top1_is"] == "correct" for r in res)),
                        "M_mean": float(np.mean([r["base"]["M"] for r in res])),
                        "M_median": float(np.median([r["base"]["M"] for r in res])),
                        "L5H5_ds_mean": float(np.mean([r["base"]["L5H5_ds"] for r in res]))},
           "arms": {}}
for a in arms:
    dM = col(a, "dM")
    tops = [r["arms"][a]["top1_is"] for r in res]
    summary["arms"][a] = {"dM_mean": float(dM.mean()), "dM_median": float(np.median(dM)),
                          "dM_min": float(dM.min()), "dM_max": float(dM.max()),
                          "switch_to_donor": tops.count("donor"), "still_correct": tops.count("correct"),
                          "other": tops.count("other"),
                          "lp_donor_mean": float(col(a, "lp_donor").mean()),
                          "L5H5_ds_mean": float(col(a, "L5H5_ds").mean()),
                          "above_layers_max_mean": float(col(a, "above_layers_max").mean())}

# Gates (§5)
base_attn = np.array([r["base"]["L5H5_ds"] for r in res])
local = max(float(col(a, "local_invariance_max").max()) for a in arms)
fired = all(r["arms"][a]["applied"] == r["arms"][a]["declared"] and not r["arms"][a]["refusal"] for r in res for a in arms)
dC, dDC, dCpos = col("C_transplant", "dM"), col("D_C_transplant", "dM"), col("C_pos_transplant", "dM")
drop_e3c = base_attn - col("E3c", "L5H5_ds")
drop_ctrl = base_attn - col("E3c_ctrl", "L5H5_ds")
abc_attn_change = max(float(np.abs(col(a, "L5H5_ds") - base_attn).max())
                      for a in arms if a.startswith(("A_", "B_", "C_t", "C_z", "D_")))
hf = np.array([r["arms"][a]["hf_max_abs"] for r in res for a in arms])
hf_top1 = sum(r["arms"][a]["hf_top1"] != r["arms"][a]["top1"] for r in res for a in arms)
gates = {
    "G3_integrity": {"local_invariance_max": local, "all_fired_no_refusal": fired,
                     "pass": local == 0.0 and fired},
    "G4_causality": {"C_transplant_dM_mean": float(dC.mean()), "pass": bool(dC.mean() >= 2.0)},
    "G5_specificity": {"C_mean": float(dC.mean()), "D_C_mean": float(dDC.mean()), "C_pos_mean": float(dCpos.mean()),
                       "C_gt_DC": int((dC > dDC).sum()), "C_gt_Cpos": int((dC > dCpos).sum()),
                       "pass": bool(dC.mean() > dDC.mean() and dC.mean() > dCpos.mean()
                                    and (dC > dDC).sum() >= 40 and (dC > dCpos).sum() >= 40)},
    "G6_addressing": {"E3c_drop_mean": float(drop_e3c.mean()), "E3c_ctrl_drop_mean": float(drop_ctrl.mean()),
                      "E3c_gt_ctrl": int((drop_e3c > drop_ctrl).sum()),
                      "arms_ABCD_L5H5_ds_max_change": abc_attn_change,
                      "pass": bool(drop_e3c.mean() >= 0.20 and (drop_e3c > drop_ctrl).sum() >= 40)},
    "G7_reproducibility": {"hf_max_abs": float(hf.max()), "runs_over_1e-3": int((hf > 1e-3).sum()),
                           "hf_top1_disagreements": hf_top1, "runs": int(hf.size),
                           "pass": bool((hf > 1e-3).sum() <= 5)},
}
gates["E3_pass"] = all(g["pass"] for g in gates.values())
summary["gates" if set_name == "R" else "replication_gates"] = gates
out = HERE / f"results-{set_name}.json"
out.write_text(json.dumps(summary, indent=1))

print(f"== {set_name}  n={n}  baseline top-1 correct {summary['baseline']['top1_correct']}/{n}  "
      f"baseline margin mean {summary['baseline']['M_mean']:.2f}")
print(f"{'arm':18s} {'dM mean':>8s} {'median':>7s} {'switch':>6s} {'correct':>7s} {'other':>5s}  L5H5(d->s)")
for a, v in summary["arms"].items():
    print(f"{a:18s} {v['dM_mean']:8.2f} {v['dM_median']:7.2f} {v['switch_to_donor']:6d} {v['still_correct']:7d} "
          f"{v['other']:5d}  {v['L5H5_ds_mean']:.3f}")
for k, g in gates.items():
    print(k, g if not isinstance(g, dict) else {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in g.items()})
