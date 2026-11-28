// Reproducibility tests for study 01:  sh tests/run.sh   (or: node tests/verify.mjs after building)
import { readFileSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { run } from "../web/wasi.js";

const study = fileURLToPath(new URL("..", import.meta.url));
const wasm = await WebAssembly.compile(readFileSync(`${study}web/findread.wasm`));
const native = `${study}rust/target/release/findread`;
const decoder = new TextDecoder();
const viaWasm = (req) => { const out = []; run(wasm, [], new TextEncoder().encode(JSON.stringify(req)), (fd, b) => fd === 1 && out.push(decoder.decode(b))); return out.join(""); };
const viaNative = (req) => { try { return execFileSync(native, { input: JSON.stringify(req) }).toString(); } catch (e) { return e.stdout.toString(); } };
let failed = 0;
const check = (name, ok, detail = "") => { console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? `  ${detail}` : ""}`); if (!ok) failed++; };

// 1. Q-LM in WebAssembly equals the published golden trace (qlm release trace-golden-v1), exactly.
const golden = JSON.parse(readFileSync(`${study}data/qlm-golden-find-not-read.json`, "utf8"));
for (const cfg of golden.configs) {
  const a = JSON.parse(viaWasm({ cmd: "qlm", text: golden.input.text, value: cfg.op.v }));
  const g = cfg.trace, f = a.final_pass;
  check(`qlm ${cfg.op.v}: addressed node, token, lift and score`, f.matches[0].node === g.matches[0].node && f.matches[0].token === g.matches[0].token && f.matches[0].lift === g.matches[0].lift && f.matches[0].score === g.matches[0].score, `${f.matches[0].token} ${f.matches[0].lift}`);
  check(`qlm ${cfg.op.v}: strength and value read`, f.strength === g.strength && f.read[0].value === g.read[0].value && f.read[0].weight === g.read[0].weight, `${f.read[0].value} ${f.strength}`);
  check(`qlm ${cfg.op.v}: identity decoder's top word and probability`, a.identity.top[0].token === cfg.decoders.id.top[0].token && a.identity.top[0].p === cfg.decoders.id.top[0].p, `${a.identity.top[0].token} ${a.identity.top[0].p}`);
  check(`qlm ${cfg.op.v}: successor read-out's top word and probability`, a.final.top[0].token === cfg.decoders.final.top[0].token && a.final.top[0].p === cfg.decoders.final.top[0].p);
}

// 2. The toy reproduces E1's reference weights (experiments/e1/reference.json).
const ref = JSON.parse(readFileSync(`${study}experiments/e1/reference.json`, "utf8"));
const k = (i) => [0, 1, 2].map((j) => (j === i ? 2 : 0));
const v = (i) => [0, 1, 2, 3].map((j) => (j === i ? 1 : 0));
const cases = [[1, [0, 1, 2], [0, 1, 2]], [2, [0, 1, 2], [0, 1, 2]], [1, [0, 1, 1], [0, 1, 2]], [1, [0, 1, 2], [0, 3, 2]]];
cases.forEach(([q, keys, values], i) => {
  const a = JSON.parse(viaWasm({ cmd: "toy", q: k(q), keys: keys.map(k), values: values.map(v) }));
  const got = a.weights.map((w) => Math.round(w * 1e4) / 1e4);
  check(`toy: ${ref.part1[i].label}`, JSON.stringify(got) === JSON.stringify(ref.part1[i].weights), JSON.stringify(got));
});

// 3. WebAssembly and native builds give byte-identical answers.
for (const req of [{ cmd: "qlm", text: golden.input.text, value: "succ" }, { cmd: "qlm", text: "once upon a time there was a boy named tom . he", value: "succ" },
  { cmd: "lily", text: "a girl named Lily saw a cat . the girl named", key: "previous" }, { cmd: "toy", q: [1, 0], keys: [[1, 0], [0, 1]], values: [[1], [2]] },
  { cmd: "toy", q: [], keys: [], values: [] }, { cmd: "qlm", text: "zzqx", value: "w" }]) {
  check(`wasm == native: ${req.cmd} ${JSON.stringify(req).slice(0, 50)}`, viaWasm(req) === viaNative(req));
}

// 4. The replayed GPT-2 runs agree with the separately recorded cold-open replay.
const gpt2 = JSON.parse(readFileSync(`${study}web/gpt2-recorded.json`, "utf8"));
const replay = JSON.parse(readFileSync(`${study}experiments/coldopen/replay.json`, "utf8"));
for (const [arm, rep] of [["base", "base"], ["one", "one"], ["five", "five"]]) {
  const a = gpt2.arms.find((x) => x.id === arm);
  check(`gpt2 ${arm}: p(snake), p(red) and L5H5's look at snake match the replay`, Math.abs(a.p_snake - replay[rep].p_snake) < 5e-4 && Math.abs(a.p_red - replay[rep].p_red) < 5e-4 && Math.abs(a.attention.L5H5[5] - replay[rep].L5H5_to_s) < 5e-4,
    `${a.p_snake} vs ${replay[rep].p_snake.toFixed(4)}`);
}
console.log(failed ? `${failed} failed` : "all passed");
process.exit(failed ? 1 : 0);
