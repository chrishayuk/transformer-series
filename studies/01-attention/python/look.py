import json, math, sys

SNAKE, RED = 17522, 2266

for path in sys.argv[1:]:
    lines = [json.loads(l) for l in open(path)]
    end = len(lines[0]["header"]["identity"]["tokens"]) - 1   # the last word of the prompt
    for e in lines:
        if e.get("kind") == "head_write" and (e["layer"], e["head"], e["position"]) == (5, 5, end):
            look = {s["position"]: s["weight"] for s in e["sources"]}
        if e.get("kind") == "readout" and e["position"] == end and e["layer"] == 11:
            p = {t["id"]: math.exp(t["logprob"]) for t in e["tokens"]}
    print(f"{path:11s} p(snake) {p[SNAKE]:.3f}  p(red) {p[RED]:.3f}   "
          f"L5H5 looks at snake {look.get(5, 0):.3f}, rice {look.get(7, 0):.3f}")
