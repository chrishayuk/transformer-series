// Builds the files the study needs:  node web/build.mjs
//   web/findread.wasm       findread (Rust), compiled for WASI, the exported Q-LM model embedded
//   web/source.json         the functions the page shows, cut from the source that was compiled:
//                           src/main.rs, and qlm-graph at the release tag cargo fetched
//   web/gpt2-recorded.json  the recorded GPT-2 runs (EXPLAINER-ATTENTION-001 study data)
import { execSync } from "node:child_process";
import { copyFileSync, readFileSync, writeFileSync, readdirSync, existsSync } from "node:fs";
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
const rev = /name = "qlm-graph"[\s\S]*?source = "git\+[^#]+#([0-9a-f]+)"/.exec(lock)[1];
const base = `${homedir()}/.cargo/git/checkouts`;
const dir = readdirSync(base).filter((d) => d.startsWith("qlm-")).map((d) => `${base}/${d}/${rev.slice(0, 7)}`).find(existsSync);
const graph = readFileSync(`${dir}/crates/qlm-graph/src/lib.rs`, "utf8");
const source = {
  attention: { file: "rust/src/main.rs", ...cut(main, "fn attention(") },
  softmax: { file: "rust/src/main.rs", ...cut(main, "fn softmax(") },
  qlm_score: { file: `qlm-graph/src/lib.rs @ ${rev.slice(0, 7)}`, ...cut(graph, "let kw = self.nodes[n]", /^}$/, "                        ") },
  qlm_read: { file: `qlm-graph/src/lib.rs @ ${rev.slice(0, 7)}`, ...cut(graph, "let read: Features = match v {", /^};$/, "                ") },
  qlm_strength: { file: `qlm-graph/src/lib.rs @ ${rev.slice(0, 7)}`, ...cut(graph, "let strength = tot / (tot + 1.0);", null, "            ") },
};
writeFileSync(`${study}web/source.json`, JSON.stringify(source, null, 1));
copyFileSync(`${study}experiments/study/attention-study.json`, `${study}web/gpt2-recorded.json`);
