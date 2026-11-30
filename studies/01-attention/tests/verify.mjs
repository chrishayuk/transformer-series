// Reproducibility tests for study 01:  sh tests/run.sh   (or: node tests/verify.mjs after building)
//   QLM_BC_CKPT=/path/to/fblock-F1-100k-att-learnBC  (or a copy in web/ckpt/) runs the learned block's
//   tests, against the qlm command's pinned output; they are skipped without the checkpoint.
//   QLM_BIN=/path/to/qlm  also compares it with the qlm command itself, run now
//   (qlm at aa0c986: cargo build --release -p qlm-cli).
import { readFileSync, writeFileSync, existsSync } from "node:fs";
import { execFileSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { run } from "../web/wasi.js";
import { fixed, signed, percent } from "../web/playground.js";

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
// 5. Q-LM's learned block (checkpoint BC-100k) in WebAssembly gives the qlm command's answers.
// The learned block's checkpoint is not published yet: these run where it is, from QLM_BC_CKPT or
// the local copy in web/ckpt/ (git-ignored), and are skipped elsewhere, as the command's own are.
const learned = JSON.parse(readFileSync(`${study}web/learned.json`, "utf8"));
const ckDir = [process.env.QLM_BC_CKPT && process.env.QLM_BC_CKPT.replace(/\/?$/, "/"), `${study}web/${learned.checkpoint}`].find((d) => d && existsSync(`${d}manifest.json`));
// The dev select sentences: data/qlm-bc-dev-select.txt without its notice lines (#).
const devSentences = () => readFileSync(`${study}data/qlm-bc-dev-select.txt`, "utf8").split("\n").filter((x) => x.trim() && !x.startsWith("#"));
check("learned: learned.json names the published id and the engine's revision", learned.id === "43e608f26fb8dba14f4854527d7e773914ae6860378212b7e4fcf02abe24157c" && learned.engine.endsWith("aa0c986d732f9baebafcdbf97a91ea0d4d885824") && devSentences().length === 2000);
if (!ckDir) console.log("SKIP learned block (checkpoint BC-100k): not published yet; set QLM_BC_CKPT or put a copy in web/ckpt/ to run these");
else {
  console.log(`checkpoint from ${ckDir}`);
  const ckFiles = Object.fromEntries(learned.files.map((f) => [f.path, readFileSync(ckDir + f.path)]));
  const viaBlock = (req) => { const out = []; run(wasm, ["/ckpt"], new TextEncoder().encode(JSON.stringify(req)), (fd, b) => fd === 1 && out.push(decoder.decode(b)), { "/ckpt": ckFiles }); return JSON.parse(out.join("")); };
  const ID = "43e608f26fb8dba14f4854527d7e773914ae6860378212b7e4fcf02abe24157c";
  const manifest = JSON.parse(ckFiles["manifest.json"]);
  check("learned: the published checkpoint, every file's sha256 as its manifest records", learned.id === ID && manifest.checkpoint_id === ID &&
    learned.files.every((f) => f.path === "manifest.json" || f.sha256 === (f.path === "vocab.txt" ? manifest.vocab.sha256 : manifest.arrays[f.path.slice(7, -4)].sha256)), learned.id.slice(0, 8));
  check("learned: the engine opens and verifies it (id, arm, softmax weighting)", (({ id, arm, attention }) => id === ID && arm === "F1" && attention.weighting === "softmax")(viaBlock({ cmd: "inspect" })));

  // The pinned outputs (qlm crates/qlm-cli/tests/block_bc.rs at aa0c986), line for line.
  const dog = "the dog wanted to play with the cat , so the dog ran to the";
  const lily = "the girl named lily had a red ball , and every day the girl named";
  const d = viaBlock({ cmd: "explain", text: dog, top: 3 });
  const has = (a, line) => a.text.split("\n").includes(line) || a.text.includes(line);
  check("learned: park 9.88% with the read, 0.07% without", has(d, "  park           9.88%   +12.310   +5.679  -16.024         0.07%"), d.top[0].word);
  check("learned: nearest words to the read: ran 0.61, hopped 0.59", has(d, "closest words to the blend (cosine): ran 0.61, hopped 0.59"));
  check("learned: with the read removed (recomputed): little 8.39%", has(d, "(state recomputed with r = 0): little 8.39%"));
  check("learned: the learned distance preference (to, 31.0%)", has(d, "   14  to              1     1    -1.009    +0.714    +1.408   +1.112    31.0%"));
  const l = viaBlock({ cmd: "explain", text: lily, top: 2 });
  check("learned: lily 24.93% with the read, 11.19% without", has(l, "lily          24.93%   +12.341   +2.594  -13.833        11.19%"), l.top[0].word);
  check("learned: lily's weight 5.4%: content -0.171, distance -1.162, by-query +0.097", has(l, "    4  lily           11    8+    -0.171    -1.162    +0.097   -1.236     5.4%"));
  check("learned: tim 10.03% / 4.47%", has(l, "tim           10.03%   +11.193   +2.601  -13.602         4.47%"));
  const g = viaBlock({ cmd: "generate", prompt: "once upon a time", seed: 1, samples: 3 });
  check("learned: generate --seed 1 --samples 3, line 2", g.text.split("\n")[1] === "once upon a time , there was a small bird .", g.text.split("\n")[1]);
  check("learned: generation is reproducible", JSON.stringify(viaBlock({ cmd: "generate", prompt: "once upon a time", seed: 1, samples: 3 })) === JSON.stringify(g));
  // The ablation is the engine's recomputation: different logits, the same current-word and bias terms.
  const park = d.top[0];
  check("learned: without the read (recomputed): the logit moves by exactly the read's part", Math.abs(park.logit - park.read - park.logit_without_read) < 1e-9 && park.logit !== park.logit_without_read);

  // Every number the panel shows, formatted by the panel, equals the command's printout.
  function shownEqualsPrinted(a) {
    const lines = a.text.split("\n");
    const rows = lines.filter((x) => /^ {2}\s*\d+ {2}/.test(x)).map((x) => x.trim().split(/\s+/));
    const cand = a.candidates.every((c, i) => { const r = rows[i]; return r && r[0] === String(c.pos) && r[1] === c.word && r[2] === String(c.dist) && r[3] === c.band &&
      r[4] === signed(c.content, 3) && r[5] === signed(c.distance, 3) && r[6] === signed(c.by_query, 3) && r[7] === signed(c.score, 3) && r[8] === percent(c.weight, 1); });
    const summary = !a.candidates.length || lines.includes(`  ${a.candidates.length} candidates; effective reads ${fixed(a.effective_reads, 2)} (entropy ${fixed(a.entropy_bits, 2)} bits)`);
    const read = !a.nearest.length || (lines.some((x) => x.endsWith(`(length ${fixed(a.read_length, 3)})`)) &&
      lines.includes(`  closest words to the blend (cosine): ${a.nearest.map((n) => `${n.word} ${fixed(n.cos, 2)}`).join(", ")}`));
    const at = lines.findIndex((x) => x.startsWith("  word ")) + 1;
    const top = a.top.every((t, i) => { const r = lines[at + i].trim().split(/\s+/); return r[0] === t.word && r[1] === percent(t.p, 2) && r[2] === signed(t.current, 3) &&
      r[3] === signed(t.read, 3) && r[4] === signed(t.bias, 3) && r[5] === percent(t.p_without_read, 2); });
    const without = lines.includes(`  with the read removed (state recomputed with r = 0): ${a.without_read.map((r) => `${r.word} ${percent(r.p, 2)}`).join(", ")}`);
    return cand && summary && read && top && without;
  }
  const prefixes = [dog, lily, "", "once upon a time", "lily", "the cat sat on the mat and the", "Tom's dog, Max, ran 22 miles to the zzqx", ...devSentences().slice(0, 6).map((x) => x.split(" ").slice(0, -2).join(" "))];
  const answers = prefixes.map((p) => viaBlock({ cmd: "explain", text: p, top: 5 }));
  check(`learned: every number the panel shows equals the printout (${prefixes.length} prefixes)`, answers.every(shownEqualsPrinted));

  // The dev select split (dev.txt lines 1001-3000), scored as qlm block score does.
  const dev = devSentences();
  const sc = viaBlock({ cmd: "score", sentences: dev });
  check("learned: dev select (2,000 sentences) scores as the command printed", sc.text === "2000 sentences, 25865 tokens (END included): 4.647408 bits per token\n", sc.text.trim());

  const qlm = process.env.QLM_BIN;
  if (!qlm) console.log("SKIP learned vs the qlm command run now: set QLM_BIN to compare");
  else {
    const ck = ckDir.replace(/\/$/, "");
    const cli = (...args) => execFileSync(qlm, ["block", ...args], { maxBuffer: 1 << 26 }).toString();
    check(`learned vs qlm: explain prints byte for byte the same (${prefixes.length} prefixes)`, prefixes.every((p, i) => answers[i].text === cli("explain", ck, p, "--top", "5")));
    const gens = [["once upon a time", 1, 3], ["", 42, 5], ["the dog", 7, 5], ["lily wanted to", 123456789, 4], ["one day , a little girl named", 2, 5]];
    check(`learned vs qlm: generate prints the same (${gens.length} prompts and seeds)`, gens.every(([p, s, n]) =>
      viaBlock({ cmd: "generate", prompt: p, seed: s, samples: n }).text === cli("generate", ck, "--prompt", p, "--seed", String(s), "--samples", String(n))));
    const tmp = `${study}rust/target/qlm-bc-dev-select.bits`, sentences = `${study}rust/target/qlm-bc-dev-select.txt`;
    writeFileSync(sentences, dev.join("\n") + "\n"); // the sentences without the file's notice lines
    cli("score", ck, sentences, "--tokens", tmp);
    const ref = readFileSync(tmp, "utf8").trim().split("\n").map(Number), got = sc.bits.flat();
    let db = 0, dp = 0;
    got.forEach((b, i) => { db = Math.max(db, Math.abs(b - ref[i])); dp = Math.max(dp, Math.abs(2 ** -b - 2 ** -ref[i])); });
    const same = got.filter((b, i) => b === ref[i]).length;
    check("learned vs qlm: dev select per-token costs within 1e-12 (bits and probability)", got.length === ref.length && db < 1e-12 && dp < 1e-12,
      `max |Δbits| ${db.toExponential(2)}, max |Δp| ${dp.toExponential(2)}, ${same} of ${got.length} bit-identical`);
  }
}
console.log(failed ? `${failed} failed` : "all passed");
process.exit(failed ? 1 : 0);
