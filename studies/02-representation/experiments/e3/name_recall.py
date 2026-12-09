"""E3 (protocol-E3-E6.md): NAME-RECALL-001 on bc and fr, as fitted (A0) and with attention forced onto X (A2)."""
import json, pathlib
import numpy as np
import qlm

here = pathlib.Path(__file__).parent
spec = json.loads((here.parent.parent / "data" / "name-recall-001.json").read_text())
NAMES, FRAMES = spec["names"], spec["frames"]


def boot(v):
    b = v[np.random.default_rng(0).integers(0, len(v), (10000, len(v)))].mean(1)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


out = {"engine_revision": qlm.ENGINE_REVISION, "arms": {}}
for ck in ("bc", "fr"):
    m = qlm.load(ck)
    for arm in ("A0", "A2"):
        S, tops, att, gaps = [], [], [], []
        for n in NAMES:
            s_, t_ = [], []
            for f, frame in FRAMES.items():
                text = frame.replace("X", n)
                pos = text.split().index(n) + 1
                parts = m.logit_parts(text, NAMES, attend=None if arm == "A0" else pos)
                rd = np.array([p["read"] for p in parts])
                full = np.array([p["logit"] for p in parts])
                i = NAMES.index(n)
                s_.append(rd[i] - np.delete(rd, i).mean())
                t_.append(int(np.argmax(full) == i))
                gaps.append(float(full[i] - np.delete(full, i).max()))
                if arm == "A0":
                    a = m.attention(text)
                    att.append(float(np.asarray(a.weights)[list(a.positions).index(pos)]))
            S.append(np.mean(s_))
            tops.append(sum(t_))
        S = np.array(S)
        r = {"S": float(S.mean()), "S_ci": boot(S),
             "top_rate": float(np.sum(tops) / (len(NAMES) * len(FRAMES))),
             "swap_names": int(sum(t >= 3 for t in tops)), "of": len(NAMES),
             "median_gap_to_best_other": float(np.median(gaps)),
             "top_frames_per_name": dict(zip(NAMES, tops))}
        if att:
            r["attention_on_X"] = {"median": float(np.median(att)), "mean": float(np.mean(att))}
        out["arms"][f"{ck}-{arm}"] = r
        print(ck, arm, {k: v for k, v in r.items() if k != "top_frames_per_name"}, flush=True)

(here / "out").mkdir(exist_ok=True)
(here / "out" / f"name-recall-{qlm.ENGINE_REVISION[:7]}.json").write_text(json.dumps(out, indent=1) + "\n")
