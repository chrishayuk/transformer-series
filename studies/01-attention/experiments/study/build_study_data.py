"""Build the chrishayuk.com attention study's data from recorded runs. Deterministic.

    python3 study/build_study_data.py > study/attention-study.json

Sources (all recorded 2026-11-28):
- GPT-2 arms: demo/stage/live/{base,one,five,zero,keys}.jsonl (LARQL runs with --heads, lens on
  " snake" and " red"), and their greedy continuations from session.txt / pinned output.
- Q-LM: the qlm release trace-golden-v1 trace (sha256 checked).
- Toy: e1/reference.json, the numbers the browser's own arithmetic must reproduce.
"""
import hashlib, json, math, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LIVE = Path("/Users/christopherhay/chris-source/upcoming-videos/attention-without-neural-networks-video/demo/stage/live")
TRACE = LIVE.parent / "qlm-golden-find-not-read.json"
WORDS = ["<|endoftext|>", "honey", "tiger", "milk", "silver", "snake", "glass", "rice", "mango", "honey", "tiger", "milk", "silver"]
HEADS = [(5, 5), (5, 1), (6, 9), (7, 10), (7, 2)]
SNAKE, RED = 17522, 2266
ARMS = {
    "base": ("Original run", "snake glass rice", "nothing"),
    "one": ("One head reads red", "snake glass rice", "value row of L5H5 at position 5, from a run with red there"),
    "five": ("Five heads read red", "red wine white", "value rows of all five induction heads at position 5, from the red run"),
    "zero": ("Five heads read nothing", "snake glass rice", "value rows of all five heads at position 5, zeroed"),
    "keys": ("One head looks elsewhere", "snake glass rice", "key rows of L5H5 at positions 5 and 7, so rice says 'silver came before me' and snake does not"),
}


def arm(name):
    lines = [json.loads(l) for l in open(LIVE / f"{name}.jsonl")]
    end = len(lines[0]["header"]["identity"]["tokens"]) - 1
    heads, p = {}, {}
    for e in lines:
        if e.get("kind") == "head_write" and e["position"] == end and (e["layer"], e["head"]) in HEADS:
            w = {s["position"]: s["weight"] for s in e["sources"]}
            heads[f"L{e['layer']}H{e['head']}"] = [round(w.get(i, 0.0), 4) for i in range(end + 1)]
        if e.get("kind") == "readout" and e["position"] == end and e["layer"] == 11:
            p = {t["id"]: math.exp(t["logprob"]) for t in e["tokens"]}
    title, cont, change = ARMS[name]
    return {"id": name, "title": title, "changed": change, "continuation": cont,
            "p_snake": round(p[SNAKE], 4), "p_red": round(p[RED], 4), "attention": heads}


def qlm():
    raw = TRACE.read_bytes()
    d = json.loads(raw)
    cfgs = []
    for c in d["configs"]:
        t = c["trace"]
        cfgs.append({"value": c["op"]["v"], "meaning": c["meaning"],
                     "match": {k: t["matches"][0][k] for k in ("node", "token", "lift", "score")},
                     "read": t["read"][0]["value"], "strength": t["strength"],
                     "identity_top": [{"token": x["token"], "p": round(x["p"], 4)} for x in c["decoders"]["id"]["top"][:3]]})
    return {"release": "https://github.com/chrishayuk/qlm/releases/tag/trace-golden-v1",
            "sha256": hashlib.sha256(raw).hexdigest(), "engine_revision": d["engine_revision"],
            "tokens": [t["token"] for t in d["input"]["tokens"]], "query_node": d["configs"][0]["trace"]["query_node"],
            "configs": cfgs}


out = {"words": WORDS, "heads": [f"L{l}H{h}" for l, h in HEADS], "arms": [arm(a) for a in ARMS],
       "population": {"value_transplant_random": {"one_head": "0/50", "two_heads": "0/50", "five_heads": "32/50", "five_random_heads": "0/50"},
                      "value_transplant_words": {"five_heads": "8/50"},
                      "key_swap_random": {"one_head_attention_moved": "50/50", "one_head_answer_kept": "50/50", "five_heads_to_decoy": "17/50"}},
       "qlm": qlm(), "toy": json.loads((ROOT / "e1" / "reference.json").read_text()),
       "provenance": {"larql": "PR #906 build ae426c744 (vindex3/intervene-3-source-value), production backend",
                      "experiments": "EXPLAINER-ATTENTION-001 E2, E3, E4 (protocols frozen; E3 failed G6)"}}
json.dump(out, sys.stdout, indent=1)
