"""E6 (protocol-E3-E6.md): is a name's identity in its word vector, and does fr's readout use it?"""
import json, pathlib
import numpy as np
import qlm

here = pathlib.Path(__file__).parent
spec = json.loads((here.parent.parent / "data" / "name-recall-001.json").read_text())
NAMES = spec["names"]
m = qlm.load("fr")
V = list(m.vocab)
idx = [V.index(n) for n in NAMES]

E = np.asarray(m.values(NAMES))                     # what attention reads of each name
assert np.allclose(E, np.stack([np.asarray(m.embed(n)) for n in NAMES])), "values != embed"
mu = E.mean(0)
R = E - mu

# The readout's read block, as a function: W @ v over the whole vocabulary (linear, checked)
text = spec["frames"]["F1"].replace("X", "lily")
roles = m.role_columns(text)
base = np.asarray(m.readout(m.state("named", np.zeros(E.shape[1]), roles)))
W = lambda v: np.asarray(m.readout(m.state("named", v, roles))) - base
chk = m.logit_parts(text, ["lily"], attend=text.split().index("lily") + 1)[0]["read"]
assert abs(W(E[NAMES.index("lily")])[V.index("lily")] - chk) < 1e-9, "readout push != logit_parts read"

cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))


def used(vectors):
    S, top = [], 0
    for k, v in enumerate(vectors):
        p = W(v)[idx]
        S.append(p[k] - np.delete(p, k).mean())
        top += int(np.argmax(p) == k)
    S = np.array(S)
    b = S[np.random.default_rng(0).integers(0, len(S), (10000, len(S)))].mean(1)
    return {"top": top, "of": len(S), "S": float(S.mean()),
            "S_ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]}


nearest_r = {}
for k, n in enumerate(NAMES):
    c = [(cos(R[k], R[j]), NAMES[j]) for j in range(len(NAMES)) if j != k]
    nearest_r[n] = max(c)[1]
shared = W(mu)[idx]
out = {
    "engine_revision": qlm.ENGINE_REVISION,
    "I1": {"rank_E": int(np.linalg.matrix_rank(E)), "rank_R": int(np.linalg.matrix_rank(R)),
           "cos_to_mean": {"min": min(cos(e, mu) for e in E), "median": float(np.median([cos(e, mu) for e in E]))},
           "own_share": {"min": float((np.linalg.norm(R, axis=1) / np.linalg.norm(E, axis=1)).min()),
                         "median": float(np.median(np.linalg.norm(R, axis=1) / np.linalg.norm(E, axis=1)))},
           "lily_r_nearest": nearest_r["lily"], "nearest_r": nearest_r},
    "I2_whole_vector": used(E),
    "I3_own_part": used(R),
    "I4_shared_push": {"sd_over_names": float(shared.std()),
                       "top5": [[NAMES[i], round(float(shared[i]), 3)] for i in np.argsort(-shared)[:5]]},
}
ok = out["I1"]
out["readings"] = {
    "identity_present": ok["rank_R"] == len(NAMES) - 1 and ok["own_share"]["min"] > 0.1,
    "identity_used": out["I3_own_part"]["top"] >= len(NAMES) / 2 and out["I3_own_part"]["S_ci"][0] > 0,
}
(here / "out").mkdir(exist_ok=True)
(here / "out" / f"identity-{qlm.ENGINE_REVISION[:7]}.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps({k: v for k, v in out.items() if k != "I1"}, indent=1))
print({k: v for k, v in ok.items() if k != "nearest_r"})
