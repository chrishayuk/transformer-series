import json, math, sys

lp = {}
for line in open(sys.argv[1]):
    e = json.loads(line)
    if e.get("kind") == "readout":
        lp[e["position"]] = {t["id"]: t["logprob"] for t in e["tokens"]}
tokens = json.loads(open(sys.argv[1]).readline())["header"]["identity"]["tokens"]

def chance(positions):
    logs = [lp[i][tokens[i + 1]] for i in positions]
    return math.exp(sum(logs) / len(logs))

print(f"guessing at random:  {1 / 50257:.1e}")
print(f"first time through:  {chance(range(1, 50)):.1e}")
print(f"second time through: {chance(range(51, 100)):.2f}")
