import json, sys

A = {}
for line in open(sys.argv[1]):
    e = json.loads(line)
    if e.get("kind") == "head_write":
        A[e["layer"], e["head"], e["position"]] = {s["position"]: s["weight"] for s in e["sources"]}

score = {}
for layer in range(12):
    for head in range(12):
        looks = [A[layer, head, dest].get(dest - 49, 0) for dest in range(51, 100)]
        score[layer, head] = sum(looks) / len(looks)

for (layer, head), s in sorted(score.items(), key=lambda x: -x[1])[:6]:
    print(f"L{layer}H{head}  {s:.3f}")
