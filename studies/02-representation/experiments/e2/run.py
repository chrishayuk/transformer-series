"""E2: same word, two jobs (protocol.md). Writes e2/out/results-<engine rev>.json."""
import hashlib, json, pathlib, sys
import numpy as np
import qlm

here = pathlib.Path(__file__).parent
spec = json.loads((here / "pairs.json").read_text())
m = qlm.load("fr")
cos = lambda x, y: float(np.dot(x, y) / np.linalg.norm(x) / np.linalg.norm(y))



rows, wins = [], 0
for p in spec["pairs"]:
    role = {k: np.asarray(m.role_columns(p[k])[0]) for k in "ABC"}
    e = np.asarray(m.embed(p["word"]))
    row = {
        "word": p["word"],
        "jobs": p["jobs"],
        "word_vector_cos_AB": round(cos(e, e), 6),
        "role_cos_AB": round(cos(role["A"], role["B"]), 6),
        "role_cos_AC": round(cos(role["A"], role["C"]), 6),
        "next": {k: str(m.predict(p[k], top=3)) for k in "ABC"},
    }
    row["different_job_lower"] = row["role_cos_AB"] < row["role_cos_AC"]
    wins += row["different_job_lower"]
    rows.append(row)

rev = qlm.ENGINE_REVISION
out = {
    "engine_revision": rev,
    "pairs_sha256": hashlib.sha256((here / "pairs.json").read_bytes()).hexdigest(),
    "rows": rows,
    "gate": {"different_job_lower": wins, "of": len(rows), "pass": wins >= 4},
}
(here / "out").mkdir(exist_ok=True)
(here / "out" / f"results-{rev[:7]}.json").write_text(json.dumps(out, indent=1) + "\n")
for r in rows:
    print(f"{r['word']:6} role AB {r['role_cos_AB']:+.3f}  AC {r['role_cos_AC']:+.3f}  lower={r['different_job_lower']}")
print("gate:", out["gate"], "engine", rev[:7])
