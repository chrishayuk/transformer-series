"""Exports what the study page draws, from the model and the study's own code:  python3 web/export.py

  web/data.json     the toy corpus and its Python reference; FR's vocabulary; E2's sentences with their role
                    vectors, similarities and next words; E6's per-name parts and pushes
  web/fr-embed.f32  FR's word vectors, vocabulary order, little-endian float32 (8525 x 64)

Every number the page shows is either in data.json or computed in the browser from these files; tests/verify.mjs
checks the browser's arithmetic against the references written here.
"""
import json, pathlib, sys
import numpy as np
import qlm

study = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(study / "python"))
import embeddings as toy  # noqa: E402

m = qlm.load("fr")
V = list(m.vocab)
cos = lambda a, b: float(a @ b / np.linalg.norm(a) / np.linalg.norm(b))

# Panel 01: the toy corpus, and Python's answer for every word (for verify.mjs)
toy_ref = {w: [[n, s] for n, s in toy.nearest(w, n=3)] for w in toy.words}

# Panel 02: FR's word vectors
E = np.asarray(m.values(V), dtype=np.float64)
assert np.allclose(E[V.index("lily")], np.asarray(m.embed("lily")))
E.astype("<f4").tofile(study / "web" / "fr-embed.f32")
e2spec = json.loads((study / "experiments" / "e2" / "pairs.json").read_text())
nb_ref = {}
for w in e2spec["e1_scale_words"]:
    En = E / np.where(np.linalg.norm(E, axis=1, keepdims=True) == 0, 1, np.linalg.norm(E, axis=1, keepdims=True))
    sims = En @ En[V.index(w)]
    nb_ref[w] = [[V[i], round(float(sims[i]), 4)] for i in np.argsort(-sims) if V[i] != w][:5]

# Panel 03: same word, different job (E2)
jobs = []
for p in e2spec["pairs"]:
    row = {"word": p["word"], "jobs": p["jobs"], "sentences": {}}
    roles = {}
    for k in "ABC":
        r = np.asarray(m.role_columns(p[k])[0])
        roles[k] = r
        row["sentences"][k] = {"text": p[k], "role": [round(float(x), 6) for x in r],
                               "next": [[w, round(float(q), 6)] for w, q in m.predict(p[k], top=3)]}
    row["role_cos"] = {"AB": round(cos(roles["A"], roles["B"]), 6), "AC": round(cos(roles["A"], roles["C"]), 6)}
    jobs.append(row)

# Panel 04: similarity is not identity (E6)
spec = json.loads((study / "data" / "name-recall-001.json").read_text())
NAMES = spec["names"]
idx = [V.index(n) for n in NAMES]
EN = E[idx]
mu = EN.mean(0)
R = EN - mu
text = spec["frames"]["F1"].replace("X", "lily")
roles = m.role_columns(text)
base = np.asarray(m.readout(m.state("named", np.zeros(E.shape[1]), roles)))
W = lambda v: np.asarray(m.readout(m.state("named", v, roles))) - base
shared = W(mu)[idx]
names = []
for k, n in enumerate(NAMES):
    whole, own = W(EN[k])[idx], W(R[k])[idx]
    top = lambda p: [[NAMES[i], round(float(p[i]), 4)] for i in np.argsort(-p)[:3]]
    names.append({
        "name": n,
        "cos_to_mean": round(cos(EN[k], mu), 4),
        "own_share": round(float(np.linalg.norm(R[k]) / np.linalg.norm(EN[k])), 4),
        "nearest": [[NAMES[j], round(cos(EN[k], EN[j]), 4)] for j in np.argsort([-cos(EN[k], EN[j]) for j in range(len(NAMES))]) if j != k][:3],
        "own_push": round(float(own[k] - np.delete(own, k).mean()), 4),
        "own_rank": int(1 + np.sum(own > own[k])),
        "whole_rank": int(1 + np.sum(whole > whole[k])),
        "top_own": top(own),
        "top_whole": top(whole),
    })

data = {
    "engine_revision": qlm.ENGINE_REVISION,
    "model": "fr",
    "toy": {"corpus": toy.corpus, "window": 2, "dims": 3, "reference": toy_ref},
    "vocab": V,
    "embed": {"file": "fr-embed.f32", "rows": len(V), "dims": int(E.shape[1]), "reference": nb_ref},
    "jobs": jobs,
    "identity": {"names": names, "shared_push": [[n, round(float(s), 4)] for n, s in zip(NAMES, shared)],
                 "summary": {"own_share_median": round(float(np.median([x["own_share"] for x in names])), 4),
                             "own_push_mean": round(float(np.mean([x["own_push"] for x in names])), 4),
                             "shared_push_sd": round(float(shared.std()), 4),
                             "own_top": sum(x["own_rank"] == 1 for x in names),
                             "whole_top": sum(x["whole_rank"] == 1 for x in names)}},
}
(study / "web" / "data.json").write_text(json.dumps(data, separators=(",", ":")) + "\n")
print("wrote data.json and fr-embed.f32; engine", qlm.ENGINE_REVISION[:7], data["identity"]["summary"])
