"""E4: the LQL program for one pair, and reading `larql lql --json`'s records (schema from the LARQL session, 2026-12-10).

One `larql lql --json` call per pair, so the model loads once per pair. Every INFER is labelled; an intervention whose
`declared` count differs from `fired` is flagged and its run dropped (LARQL does not treat that as an error).
"""
import json, os, pathlib, subprocess

ROOT = pathlib.Path(__file__).resolve().parents[4]
MODEL = os.environ.get("E4_MODEL", str(ROOT / "models" / "gpt2.vindex3"))
LARQL = os.environ.get("LARQL", "larql")
LAYERS = list(range(12))
ALL_HEADS = [f"L{l}H{h}" for l in LAYERS for h in range(12)]


def heads(hs):
    return "(" + ", ".join(hs) + ")"


def positions(ps):
    return "(" + ", ".join(str(p) for p in ps) + ")"


def tokens(ids):
    return "TOKENS (" + ", ".join(str(i) for i in ids) + ")"


def quote(s):
    assert '"' not in s
    return '"' + s + '"'


class Program:
    """Statements in order, with a label for every statement that returns data."""

    def __init__(self):
        self.statements, self.labels, self.expect = [], [], {}

    def add(self, stmt, label=None, expect=None):
        """expect: interventions every run of this statement must fire, e.g. {"residual": 4}."""
        self.statements.append(stmt.rstrip(";") + ";")
        self.labels.append(label)
        if label and expect:
            self.expect[label] = expect

    def text(self):
        return "\n".join(self.statements)


def prelude(p, pair):
    p.add(f"USE {quote(MODEL)}")
    for name, ids in pair["ids"].items():
        p.add(f"LET {name} = {tokens(ids)}")


def select_program(pair, random_tokens):
    """Discovery stage 1: what chooses the heads and Lq."""
    p = Program()
    prelude(p, pair)
    pr = pair["probe"]
    p.add(f"INFER base PROBE ({quote(pr['A'])}, {quote(pr['B'])}) WATCH {heads(ALL_HEADS)}", "select.base")
    p.add(f"PREVIOUS TOKEN base TOP 144", "select.prev_sentence")
    p.add(f"LET rand = {tokens(random_tokens)}")
    p.add(f"PREVIOUS TOKEN rand TOP 144", "select.prev_random")
    return p


def arms_program(pair, cfg):
    """Every measurement and arm of the protocol for one pair. cfg: the frozen choices (heads, Lq, ...)."""
    p = Program()
    prelude(p, pair)
    pos, pr = pair["positions"], pair["probe"]
    a, b, ap, bp, r, last = pos["a"], pos["b"], pos["a_pred"], pos["b_pred"], pair["random_position"], pos["last"]
    AB = f"PROBE ({quote(pr['A'])}, {quote(pr['B'])}) WATCH {heads(cfg['induction_heads'])}"
    Lq = cfg["Lq"]
    L0 = [f"L0H{h}" for h in range(12)]

    # outcomes
    p.add(f"INFER base {AB}", "base")
    p.add(f"INFER donor {AB}", "donor")
    p.add(f"INFER check_called {AB}", "check_called")

    # Q1: represented, against the floors
    sites = "SITES (residual, attention.write, ffn.write, attention.head_write)"
    p.add(f"COMPARE RESIDUAL base, donor AT POSITION {a} LAYERS ALL {sites}", "q1.donor")
    p.add(f"COMPARE RESIDUAL base, near_floor AT POSITION {a} LAYERS ALL SITES (residual, attention.write, ffn.write)", "q1.near_floor")
    p.add(f"COMPARE RESIDUAL base, far_floor AT POSITION {a} LAYERS ALL SITES (residual, attention.write, ffn.write)", "q1.far_floor")

    # Q2: identity represented (nearest neighbour), used (A -> A' patch), and the lens
    p.add(f"COMPARE RESIDUAL base, identity AT POSITION {a} LAYERS ALL SITES (residual)", "q2.identity")
    p.add(f"CAPTURE RESIDUAL FROM identity AT POSITION {a} LAYERS {positions(LAYERS)} AS id_r")
    p.add(f"INFER base PROBE ({quote(pr['A'])}, {quote(pr['A_prime'])}) WITH RESIDUAL id_r", "q2.used")
    p.add(f"LENS base AT POSITION {a} PROBE ({quote(pr['A'])})", "q2.lens_a")
    p.add(f"LENS base AT POSITION {last} PROBE ({quote(pr['A'])}, {quote(pr['B'])})", "q2.lens_last")

    # Arms 1 and 2, and the random-position control: residual from the donor, swept over every layer
    for tag, q in (("arm1.a", a), ("arm1.b", b), ("arm2.a_pred", ap), ("arm2.b_pred", bp), ("ctrl.random", r)):
        p.add(f"CAPTURE RESIDUAL FROM donor AT POSITION {q} LAYERS {positions(LAYERS)} AS {tag.replace('.', '_')}")
        p.add(f"INFER base {AB} WITH RESIDUAL {tag.replace('.', '_')}", tag, expect={"residual": 1})

    # Arm 6: the joint patch at Lq
    p.add(f"CAPTURE RESIDUAL FROM donor AT POSITIONS {positions([a, b])} LAYER {Lq} AS joint")
    p.add(f"INFER base {AB} WITH RESIDUAL joint", "arm6.joint", expect={"residual": 2})
    # ...and the four-position joint (a-1, a, b-1, b), Q4's J
    p.add(f"CAPTURE RESIDUAL FROM donor AT POSITIONS {positions([ap, a, bp, b])} LAYER {Lq} AS joint4")
    p.add(f"INFER base {AB} WITH RESIDUAL joint4", "arm6.joint4", expect={"residual": 4})

    # Arm 3: layer-0 keys and values at the predecessors; the duplicate-token head alone; random-position control
    p.add(f"CAPTURE KEYS FROM donor AT POSITIONS {positions([ap, bp])} HEADS {heads(L0)} AS k0")
    p.add(f"CAPTURE VALUES FROM donor AT POSITIONS {positions([ap, bp])} HEADS {heads(L0)} AS v0")
    p.add(f"INFER base {AB} WITH KEYS k0, VALUES v0", "arm3.all")
    for d in cfg["duplicate_heads"]:
        p.add(f"INFER base {AB} WITH KEYS k0 HEAD {d}, VALUES v0 HEAD {d}", f"arm3.{d}")
    p.add(f"CAPTURE KEYS FROM donor AT POSITION {r} HEADS {heads(L0)} AS k0r")
    p.add(f"CAPTURE VALUES FROM donor AT POSITION {r} HEADS {heads(L0)} AS v0r")
    p.add(f"INFER base {AB} WITH KEYS k0r, VALUES v0r", "ctrl.arm3_random")

    # Arm 4: the positive control, every differing position, layer-0 K/V plus the residual after L0
    p.add(f"CAPTURE RESIDUAL FROM donor AT POSITIONS {positions([ap, bp])} LAYER 0 AS r0")
    p.add(f"INFER base {AB} WITH KEYS k0, VALUES v0, RESIDUAL r0", "arm4.positive")

    # Arm 5: previous-token heads' outputs at the names; zeroed; random heads; random position
    prev = cfg["previous_token_heads"]
    p.add(f"CAPTURE HEAD OUTPUT FROM donor AT POSITIONS {positions([a, b])} HEADS {heads(prev)} AS ph")
    p.add(f"INFER base {AB} WITH OUTPUT ph", "arm5.output")
    p.add(f"INFER base {AB} WITH ZERO HEADS {heads(prev)} AT POSITIONS {positions([a, b])}", "arm5.zero")
    p.add(f"CAPTURE HEAD OUTPUT FROM donor AT POSITIONS {positions([a, b])} HEADS {heads(cfg['random_heads'])} AS rh")
    p.add(f"INFER base {AB} WITH OUTPUT rh", "ctrl.random_heads")
    p.add(f"CAPTURE HEAD OUTPUT FROM donor AT POSITION {r} HEADS {heads(prev)} AS phr")
    p.add(f"INFER base {AB} WITH OUTPUT phr", "ctrl.arm5_random")
    return p


def run(program, timeout=3600):
    """Runs the program; returns {label: record} for labelled statements. Raises on a failed statement."""
    out = subprocess.run([LARQL, "lql", "--json", program.text()], capture_output=True, text=True, timeout=timeout)
    lines = [json.loads(l) for l in out.stdout.splitlines() if l.strip()]
    return read(program, lines, out.returncode, out.stderr)


def read(program, records, returncode=0, stderr=""):
    if len(records) != len(program.statements):
        raise RuntimeError(f"{len(records)} records for {len(program.statements)} statements (exit {returncode}): {stderr[-500:]}")
    bad = [r for r in records if not r.get("ok")]
    if bad or returncode:
        raise RuntimeError(f"failed: {bad[0]['statement'] if bad else ''}: {bad[0].get('error') if bad else stderr[-500:]}")
    return {lab: rec for lab, rec in zip(program.labels, records) if lab}


def fired_ok(run_, expect=None):
    """True when every declared intervention fired and, where `expect` gives a count (e.g. {"residual": 4}),
    declared == fired == that count. A run that fails is dropped by the analysis and counted in the report."""
    ivs = run_.get("interventions") or {}
    for kind in ("cache_rows", "residual", "heads"):
        iv = ivs.get(kind)
        if iv and iv.get("declared", 0) and iv.get("declared") != iv.get("fired"):
            return False
    for kind, n in (expect or {}).items():
        iv = ivs.get(kind) or {}
        if not (iv.get("declared") == iv.get("fired") == n):
            return False
    return True


def D(run_, a=0, b=1):
    """log p(first probe) - log p(second probe) of one INFER run."""
    pr = run_["probes"]
    return pr[a]["logprob"] - pr[b]["logprob"]


def watch_on(run_, position):
    """Each watched head's weight on one source position."""
    return {w["head"]: w["weights"][position] for w in run_.get("watch", [])}
