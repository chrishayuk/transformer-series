// Builds the files the study needs:  node web/build.mjs
//   web/findread.wasm       findread (Rust), compiled for WASI, the exported Q-LM model embedded
//   web/source.json         the functions the page shows, cut from the source that was compiled:
//                           src/main.rs, and qlm-graph at the release tag cargo fetched
//   web/gpt2-recorded.json  the recorded GPT-2 runs (EXPLAINER-ATTENTION-001 study data)
// and, when the checkpoint is here, checks it against web/learned.json:
//   web/learned.json        (committed) the checkpoint panel 05 fetches: its id, and every file it reads
//                           with its size and sha256. The checkpoint itself is not published yet and is
//                           not in this repository: a developer who has it runs
//                             QLM_BC_CKPT=/path/to/fblock-F1-100k-att-learnBC node web/build.mjs
//                           which copies it to web/ckpt/ (git-ignored) after checking every file.
import { execSync } from "node:child_process";
import { createHash } from "node:crypto";
import { copyFileSync, readFileSync, writeFileSync, readdirSync, existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { homedir } from "node:os";
import { fileURLToPath } from "node:url";

const study = fileURLToPath(new URL("..", import.meta.url));
const root = `${study}rust/`;
execSync("cargo build --release --target wasm32-wasip1", { cwd: root, stdio: "inherit" });
copyFileSync(`${root}target/wasm32-wasip1/release/findread.wasm`, `${study}web/findread.wasm`);

// A function or block, cut from a file by its first line and the line that closes it.
function cut(text, first, close = /^}$/, indent = "") {
  const lines = text.split("\n");
  const at = lines.findIndex((l) => l.includes(first));
  if (at < 0) throw new Error(`not found: ${first}`);
  if (close === null) return { from: at + 1, to: at + 1, code: lines[at].slice(indent.length) };
  const end = lines.findIndex((l, i) => i > at && close.test(l.slice(indent.length)) && l.startsWith(indent));
  return { from: at + 1, to: end + 1, code: lines.slice(at, end + 1).map((l) => l.slice(indent.length)).join("\n") };
}
const main = readFileSync(`${root}src/main.rs`, "utf8");
const lock = readFileSync(`${root}Cargo.lock`, "utf8");
// The checkout cargo fetched for a crate, and its revision.
const checkout = (crate) => {
  const rev = new RegExp(`name = "${crate}"[\\s\\S]*?source = "git\\+[^#]+#([0-9a-f]+)"`).exec(lock)[1];
  const base = `${homedir()}/.cargo/git/checkouts`;
  return { rev, dir: readdirSync(base).filter((d) => d.startsWith("qlm-")).map((d) => `${base}/${d}/${rev.slice(0, 7)}`).find(existsSync) };
};
const { rev, dir } = checkout("qlm-graph");
const graph = readFileSync(`${dir}/crates/qlm-graph/src/lib.rs`, "utf8");
const block = checkout("qlm-block");
const explain = readFileSync(`${block.dir}/crates/qlm-block/src/explain.rs`, "utf8");
const source = {
  attention: { file: "rust/src/main.rs", ...cut(main, "fn attention(") },
  softmax: { file: "rust/src/main.rs", ...cut(main, "fn softmax(") },
  qlm_score: { file: `qlm-graph/src/lib.rs @ ${rev.slice(0, 7)}`, ...cut(graph, "let kw = self.nodes[n]", /^}$/, "                        ") },
  qlm_read: { file: `qlm-graph/src/lib.rs @ ${rev.slice(0, 7)}`, ...cut(graph, "let read: Features = match v {", /^};$/, "                ") },
  qlm_strength: { file: `qlm-graph/src/lib.rs @ ${rev.slice(0, 7)}`, ...cut(graph, "let strength = tot / (tot + 1.0);", null, "            ") },
  block_read: { file: `qlm-block/src/explain.rs @ ${block.rev.slice(0, 7)}`, ...cut(explain, "let read = if self.arm.attention {", /^let logits_without_read/, "        ") },
};
writeFileSync(`${study}web/source.json`, JSON.stringify(source, null, 1));
copyFileSync(`${study}experiments/study/attention-study.json`, `${study}web/gpt2-recorded.json`);

// The learned block's checkpoint: copied from QLM_BC_CKPT if given, then checked file by file.
const learned = JSON.parse(readFileSync(`${study}web/learned.json`, "utf8"));
const local = `${study}web/${learned.checkpoint}`;
const sha = (b) => createHash("sha256").update(b).digest("hex");
const from = process.env.QLM_BC_CKPT ? process.env.QLM_BC_CKPT.replace(/\/?$/, "/") : null;
for (const dir of [from, local]) {
  if (!dir || !existsSync(`${dir}manifest.json`)) continue;
  for (const f of learned.files) {
    const b = readFileSync(dir + f.path);
    if (b.length !== f.bytes || sha(b) !== f.sha256) throw new Error(`${dir}${f.path} is not the file learned.json records (checkpoint ${learned.id})`);
    if (dir === from) { mkdirSync(dirname(local + f.path), { recursive: true }); writeFileSync(local + f.path, b); }
  }
  console.log(`checkpoint ${learned.id.slice(0, 8)}… at ${dir}: every file as learned.json records`);
}
if (!existsSync(`${local}manifest.json`)) console.log("no checkpoint in web/ckpt/: panel 05 will say the model is not published yet");
