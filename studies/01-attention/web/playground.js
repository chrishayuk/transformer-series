// FIND is not READ: an interactive study. No framework.
//
//   mountPlayground(host, { panels = ["toy", "lily", "qlm", "gpt2", "learned"], theme = "auto" })
//
// toy, lily, qlm and learned run findread.wasm (Rust, compiled for WASI) in a worker: the numbers
// drawn are the numbers it returned. learned also fetches Q-LM's BC-100k checkpoint (learned.json
// lists its files), which the engine verifies and loads. gpt2 replays recorded LARQL runs of
// GPT-2 small (gpt2-recorded.json): nothing here runs GPT-2, and it shows nothing for an arm that
// was never run.

let worker = null;
let nextId = 0;
const pending = new Map();

function call(request, { checkpoint, onprogress } = {}) {
  if (!worker) {
    worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
    worker.onmessage = (e) => {
      const { id, answer, error, progress } = e.data;
      const p = pending.get(id);
      if (progress) { p?.onprogress?.(progress); return; }
      pending.delete(id);
      if (!p) return;
      if (error) p.reject(new Error(error));
      else if (answer.error) p.reject(new Error(answer.error));
      else p.resolve(answer);
    };
  }
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onprogress });
    worker.postMessage({ id, wasmUrl: new URL("findread.wasm", import.meta.url).href, request, checkpoint });
  });
}

const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") n.className = v;
    else if (k.startsWith("on")) n.addEventListener(k.slice(2), v);
    else if (v !== false && v != null) n.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) if (kid != null) n.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return n;
};
const pct = (x) => `${(100 * x).toFixed(x < 0.1 && x > 0 ? 1 : 0)}%`;
const SVGNS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}) => {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  return n;
};
function choice(options, value, onpick) {
  const bar = el("div", { class: "fr-choice", role: "group" });
  for (const [v, label] of options) {
    bar.append(el("button", { type: "button", class: v === value ? "on" : "", "aria-pressed": String(v === value),
      onclick: (e) => { for (const b of bar.children) { b.classList.toggle("on", b === e.currentTarget); b.setAttribute("aria-pressed", String(b === e.currentTarget)); } onpick(v); } }, label));
  }
  return bar;
}
// Arcs from one chip to others, in a row of chips; widths and opacities from weights.
function arcs(row, from, weights, { label = null, min = 0.01 } = {}) {
  row.querySelector(":scope > svg.fr-arcs")?.remove();
  // Layout coordinates (offset*), not screen ones, so the lines stay on their chips under any zoom or transform.
  const width = row.clientWidth;
  const chips = [...row.querySelectorAll(":scope > .fr-chip")];
  const s = svg("svg", { class: "fr-arcs", width, height: 70, viewBox: `0 0 ${width} 70` });
  const cx = (c) => c.offsetLeft - (c.offsetParent === row ? 0 : row.offsetLeft) + c.offsetWidth / 2;
  const x0 = cx(chips[from]);
  weights.forEach((w, i) => {
    if (i === from || w < min || !chips[i]) return;
    const x1 = cx(chips[i]);
    const h = 18 + Math.min(40, Math.abs(x0 - x1) / 6);
    const p = svg("path", { d: `M ${x0} 66 C ${x0} ${66 - h}, ${x1} ${66 - h}, ${x1} 66`, fill: "none", class: "fr-arc",
      "stroke-width": (1 + 9 * w).toFixed(2), opacity: (0.25 + 0.75 * w).toFixed(2) });
    s.append(p);
    if (label && w > 0.2) {
      const t = svg("text", { x: (x0 + x1) / 2, y: Math.max(12, 66 - h * 0.75 - 9), "text-anchor": "middle", class: "fr-arc-label" });
      t.textContent = label(i, w);
      s.append(t);
    }
  });
  row.prepend(s);
}

// ---------- 01 / find, then read ----------
const FACTS = [["animal", "dog"], ["name", "Lily"], ["colour", "brown"]];
const WORDS = ["dog", "Lily", "brown", "Max"];
const onehot = (i, n, s = 1) => Array.from({ length: n }, (_, j) => (j === i ? s : 0));

// One colour per fact, on its card and on its share of what is read.
const FACT_COLOURS = ["var(--fr-c1)", "var(--fr-c2)", "var(--fr-c3)"];
const pct1 = (x) => `${(100 * x).toFixed(1)}%`;

function toyPanel() {
  const START = { query: "name", key3name: false, max: false };
  const state = { ...START };
  const ask = latest(call);
  const sums = el("div", { class: "fr-sums" });
  const headline = el("strong", {});
  const reset = el("button", { type: "button", class: "fr-reset", onclick: () => { Object.assign(state, START); drawQuery(); update(); } }, "Reset");
  // The value of the second fact and the key of the third are buttons: click one to change it.
  const swap = (kind, flip) => el("button", { type: "button", class: `fr-edit fr-edit-${kind}`, onclick: () => { flip(); update(); } },
    el("span", { class: "fr-edit-text" }), el("span", { class: "fr-swap", "aria-hidden": "true" }, "⇄"));
  const plain = () => el("span", { class: "fr-fixed" }, el("span", { class: "fr-edit-text" }));
  const cards = FACTS.map((_, i) => {
    const key = i === 2 ? swap("key", () => { state.key3name = !state.key3name; }) : plain();
    const value = i === 1 ? swap("value", () => { state.max = !state.max; }) : plain();
    const bar = el("span");
    const num = el("div", { class: "fr-pct" });
    const was = el("div", { class: "fr-was" });
    const card = el("div", { class: "fr-card", style: `--c:${FACT_COLOURS[i]};--w:0` },
      el("div", { class: "fr-key" }, el("small", {}, "KEY"), key),
      el("div", { class: "fr-value" }, el("small", {}, "VALUE"), value),
      el("div", { class: "fr-bar" }, bar), num, was);
    return { card, key, value, bar, num, was };
  });
  const segments = FACTS.map((_, i) => el("span", { style: `--c:${FACT_COLOURS[i]};flex:0` }));
  let queryBar = el("div");
  function drawQuery() {
    const next = choice([["animal", "animal"], ["name", "name"], ["colour", "colour"]], state.query, (v) => { state.query = v; update(); });
    queryBar.replaceWith(next);
    queryBar = next;
  }
  async function update() {
    const labels = FACTS.map(([k]) => k);
    if (state.key3name) labels[2] = "name";
    const contents = FACTS.map(([, v]) => v);
    if (state.max) contents[1] = "Max";
    const keyVec = (label) => onehot(["animal", "name", "colour"].indexOf(label), 3, 2);
    let a;
    try { a = await ask({ cmd: "toy", q: keyVec(state.query), keys: labels.map(keyVec), values: contents.map((w) => onehot(WORDS.indexOf(w), 4)) }); } catch { return; }
    cards.forEach((c, i) => {
      c.card.style.setProperty("--w", a.weights[i]);
      c.key.querySelector(".fr-edit-text").textContent = labels[i];
      c.value.querySelector(".fr-edit-text").textContent = contents[i];
      c.bar.style.width = `${100 * a.weights[i]}%`;
      c.num.textContent = pct1(a.weights[i]);
    });
    const [third, second] = [cards[2], cards[1]];
    third.key.classList.toggle("changed", state.key3name);
    third.key.setAttribute("aria-pressed", String(state.key3name));
    third.key.setAttribute("aria-label", `Key: ${labels[2]}. Click to change it to ${state.key3name ? "colour" : "name"}.`);
    second.value.classList.toggle("changed", state.max);
    second.value.setAttribute("aria-pressed", String(state.max));
    second.value.setAttribute("aria-label", `Value: ${contents[1]}. Click to change it to ${state.max ? "Lily" : "Max"}.`);
    third.was.textContent = state.key3name ? "key changed (was colour)" : "";
    second.was.textContent = state.max ? "value changed (was Lily)" : "";
    // What is read, from the engine's blend: each fact's share is the share of the word it holds.
    const share = contents.map((w) => a.read[WORDS.indexOf(w)]);
    segments.forEach((s, i) => {
      s.style.flex = String(share[i]);
      s.title = `${contents[i]} ${pct1(share[i])}`;
      s.textContent = share[i] > 0.12 ? `${contents[i]} ${pct1(share[i])}` : "";
    });
    // The headline names the blend when no single value dominates it.
    const big = contents.map((w, i) => [w, share[i]]).filter(([, x]) => x > 0.25).sort((p, q) => q[1] - p[1]).map(([w]) => w);
    headline.textContent = big.length > 1 ? `a blend of ${big.join(" and ")}` : WORDS[a.read_index];
    sums.textContent = `scores = keys · query = [${a.scores.map((x) => x.toFixed(1)).join(", ")}]   weights = softmax(scores) = [${a.weights.map((x) => x.toFixed(3)).join(", ")}]`;
    reset.disabled = state.query === START.query && !state.key3name && !state.max;
  }
  const panel = el("section", { class: "fr-panel", "data-panel": "toy" },
    el("p", { class: "fr-label" }, "01 / FIND, THEN READ"),
    el("p", { class: "fr-lede" }, "Three pieces of information. Each has a key, how it is found, and a value, what you get back. The query is what you are looking for."),
    el("div", { class: "fr-row" }, el("span", { class: "fr-hint" }, "What are you looking for?"), queryBar, reset),
    el("div", { class: "fr-cards" }, cards.map((c) => c.card)),
    el("div", { class: "fr-read", role: "status", "aria-live": "polite" }, el("small", {}, "WHAT YOU READ BACK"), headline, el("div", { class: "fr-mix" }, segments)),
    el("p", { class: "fr-try" }, "Click ", el("b", {}, "Lily"), " or the third card's key to change them. Notice which change moves the weights."),
    el("details", { class: "fr-impl" }, el("summary", {}, "View implementation"),
      el("pre", { class: "fr-sums-pre" }, sums),
      el("p", { class: "fr-label" }, "THE CODE RUNNING THIS PANEL: RUST, COMPILED TO WEBASSEMBLY"),
      code("attention", "softmax")));
  drawQuery();
  update();
  return panel;
}

// ---------- 02 / the word before ----------
function lilyPanel() {
  const text = "a girl named Lily saw a cat . the girl named";
  let key = "self";
  const row = el("div", { class: "fr-sentence" });
  const out = el("div", { class: "fr-read", role: "status", "aria-live": "polite" });
  const ask = latest(call);
  let last = null;
  onResize(row, () => last && arcs(row, last.past.length, last.weights));
  async function update() {
    let a;
    try { a = last = await ask({ cmd: "lily", text, key }); } catch { return; }
    row.replaceChildren(...a.past.map((w, i) => el("div", { class: "fr-chip" + (i === a.found ? " found" : ""), style: `--w:${a.weights[i]}` },
      el("span", { class: "fr-word" }, w), el("small", {}, `key: ${a.key_of[i] || "·"}`))),
      el("div", { class: "fr-chip query" }, el("span", { class: "fr-word" }, a.query), el("small", {}, "query")));
    requestAnimationFrame(() => arcs(row, a.past.length, a.weights));
    out.replaceChildren(el("small", {}, "FINDS"), el("strong", {}, a.found_word), el("small", {}, "READS"), el("strong", {}, a.reads));
  }
  const panel = el("section", { class: "fr-panel", "data-panel": "lily" },
    el("p", { class: "fr-label" }, "02 / FIND BY ONE THING, READ ANOTHER"),
    el("p", { class: "fr-lede" }, "Every word's value is the word itself. Search for the last word, named. If each key is the word itself, it finds named and reads named. If each key is the word before it, it finds the word after named, and reads Lily."),
    el("div", { class: "fr-row" }, el("span", { class: "fr-hint" }, "Key"),
      choice([["self", "the word itself"], ["previous", "the word before"]], key, (v) => { key = v; update(); })),
    row, out);
  update();
  return panel;
}

// ---------- 03 / Q-LM, the real engine ----------
function qlmPanel() {
  let value = "w", answer = null, step = 0;
  const input = el("input", { class: "fr-text", value: "a girl named lily saw a cat .", spellcheck: "false", "aria-label": "Sentence" });
  const graph = el("div", { class: "fr-sentence fr-graph" });
  const detail = el("div", { class: "fr-detail", role: "status", "aria-live": "polite" });
  const counter = el("span", { class: "fr-hint" });
  const problem = el("p", { class: "fr-problem" });
  const ask = latest(call);
  onResize(graph, () => answer && draw());
  async function run() {
    problem.textContent = "";
    try { answer = await ask({ cmd: "qlm", text: input.value, value }); } catch (e) { if (e.message !== "superseded") problem.textContent = e.message; return; }
    step = answer.passes.length - 1;
    draw();
  }
  function draw() {
    const p = answer.passes[step];
    counter.textContent = `pass at position ${p.node} of ${answer.tokens.length - 1}`;
    const weights = answer.tokens.map((_, i) => { const m = p.matches.find((x) => x.node === i); return m ? Math.min(1, m.score / Math.max(...p.matches.map((x) => x.score))) : 0; });
    graph.replaceChildren(...answer.tokens.map((t, i) => el("div", { class: "fr-chip" + (i === p.node ? " query" : "") + (i > p.node ? " future" : "") + (p.matches.some((m) => m.node === i) ? " found" : "") },
      el("span", { class: "fr-word" }, t), el("small", {}, i === p.node ? "query" : `node ${i}`))));
    requestAnimationFrame(() => arcs(graph, p.node, weights, { label: (i) => { const m = p.matches.find((x) => x.node === i); return m ? `lift ${m.lift.toFixed(2)}` : ""; } }));
    const last = step === answer.passes.length - 1;
    detail.replaceChildren(
      el("div", {}, el("small", {}, "FINDS"), p.matches.length ? p.matches.slice(0, 3).map((m) => el("span", { class: "fr-pill" }, `${m.token} · score ${m.score.toFixed(2)}`)) : el("span", { class: "fr-mute" }, "nothing: no learned lift from this word")),
      p.matches.length ? el("div", {}, el("small", {}, "STRENGTH"), el("code", {}, `tot / (tot + 1) = ${p.total.toFixed(3)} / ${(p.total + 1).toFixed(3)} = ${p.strength.toFixed(3)}`)) : null,
      el("div", {}, el("small", {}, value === "w" ? "READS THE WORD" : "READS WHAT CAME AFTER"), p.read.length ? p.read.slice(0, 3).map((r) => el("span", { class: "fr-pill read" }, `${r.value} · ${r.weight.toFixed(3)}`)) : el("span", { class: "fr-mute" }, "—")),
      last ? el("div", {}, el("small", {}, "PREDICTS THE NEXT WORD"), answer.identity.top.slice(0, 3).map((t) => el("span", { class: "fr-pill predict" }, `${t.token} ${pct(t.p)}`))) : null);
  }
  const panel = el("section", { class: "fr-panel", "data-panel": "qlm" },
    el("p", { class: "fr-label" }, "03 / Q-LM: A GRAPH, AND A LIFT TABLE LEARNED BY COUNTING"),
    el("p", { class: "fr-lede" }, "Q-LM reads a story into a graph, one node per word. One learned operation looks back from the current word using a table of counted lifts: how much likelier the word that followed an earlier node is to come next. Then it reads either that node's word, or the word that came after it."),
    el("div", { class: "fr-row" }, input, choice([["w", "read the word"], ["succ", "read what came after"]], value, (v) => { value = v; run(); }),
      el("button", { type: "button", class: "fr-go", onclick: run }, "Run")),
    el("div", { class: "fr-row" }, el("button", { type: "button", onclick: () => { if (answer && step > 0) { step--; draw(); } } }, "←"),
      el("button", { type: "button", onclick: () => { if (answer && step < answer.passes.length - 1) { step++; draw(); } } }, "→"), counter),
    graph, detail, problem,
    el("p", { class: "fr-label" }, "THE ENGINE'S OWN CODE: HOW IT FINDS, AND WHAT IT READS"),
    code("qlm_score", "qlm_strength", "qlm_read"),
    el("p", { class: "fr-note" }, "Line widths are each match's score relative to the best match, not probabilities. Runs Q-LM's working graph (qlm-graph at release trace-golden-v1, compiled to WebAssembly) with WG-001's lift table: 40,182 pairs counted from 300 TinyStories stories, learned by counting alone, with no gradients. Lower-case words from its vocabulary only; a full stop ends a sentence."));
  run();
  return panel;
}

// ---------- 04 / GPT-2, recorded ----------
function gpt2Panel() {
  let data = null, arm = "base", head = "L5H5";
  const row = el("div", { class: "fr-sentence" });
  const out = el("div", { class: "fr-detail", role: "status", "aria-live": "polite" });
  const armsBar = el("div", { class: "fr-row" });
  const headsBar = el("div", { class: "fr-row" });
  onResize(row, () => data && draw());
  function draw() {
    const a = data.arms.find((x) => x.id === arm);
    const w = a.attention[head];
    const last = data.words.length - 1;
    row.replaceChildren(...data.words.map((t, i) => el("div", { class: "fr-chip" + (i === last ? " query" : "") + (i === 5 ? " answer" : "") + (i === 7 && arm === "keys" ? " decoy" : "") },
      el("span", { class: "fr-word" }, i === 0 ? "⟨start⟩" : t), el("small", {}, i === last ? "now" : (w[i] > 0.05 ? pct(w[i]) : `${i}`)))));
    requestAnimationFrame(() => arcs(row, last, w, { min: 0.02 }));
    out.replaceChildren(
      el("div", {}, el("small", {}, "CHANGED"), el("span", {}, a.changed)),
      el("div", { class: "fr-probs" }, el("small", {}, "NEXT WORD"),
        el("div", { class: "fr-prob" }, el("span", {}, "snake"), el("span", { class: "fr-bar" }, el("span", { style: `width:${100 * a.p_snake}%` })), el("code", {}, pct(a.p_snake))),
        el("div", { class: "fr-prob red" }, el("span", {}, "red"), el("span", { class: "fr-bar" }, el("span", { style: `width:${100 * a.p_red}%` })), el("code", {}, pct(a.p_red)))),
      el("div", {}, el("small", {}, "CONTINUES"), el("strong", {}, `…silver ${a.continuation}`)));
  }
  const panel = el("section", { class: "fr-panel", "data-panel": "gpt2" },
    el("p", { class: "fr-label" }, "04 / GPT-2: CHANGE WHAT A HEAD READS, OR WHERE IT LOOKS"),
    el("p", { class: "fr-lede" }, "GPT-2 sees a list of words, then the start of it again, and expects snake. Five attention heads find the word that followed silver last time. The lines show where one head looks. Change what those heads read, or where one of them looks, and see what GPT-2 says."),
    armsBar, headsBar, row, out,
    el("p", { class: "fr-note" }, "Line widths are the head's softmax attention weights at the last word. Recorded runs of GPT-2 small through LARQL, replayed: nothing here runs GPT-2 in your browser, and only the runs that were made are offered. This list is a selected example: on 50 word lists the five-head change switched the answer in 8; on 50 random-token sequences, in 32. One head's look moved in 50 of 50 sequences without changing the answer."));
  fetch(new URL("gpt2-recorded.json", import.meta.url)).then((r) => r.json()).then((d) => {
    data = d;
    armsBar.append(el("span", { class: "fr-hint" }, "Run"), choice(d.arms.map((a) => [a.id, a.title]), arm, (v) => { arm = v; draw(); }));
    headsBar.append(el("span", { class: "fr-hint" }, "Head"), choice(d.heads.map((h) => [h, h]), head, (v) => { head = v; draw(); }));
    draw();
  });
  return panel;
}

// ---------- 05 / Q-LM's learned attention, the whole prediction ----------
// Numbers as the qlm command prints them: Rust's {:.N} is the exact decimal value rounded half to
// even, and keeps the sign of a negative zero; toFixed rounds an exact tie up. The tests check that
// every number this panel shows equals the command's printout.
export function fixed(x, d) {
  const neg = x < 0 || Object.is(x, -0);
  const a = Math.abs(x);
  let s = a.toFixed(d);
  const exact = a.toFixed(Math.min(100, d + 40));
  if (/^50*$/.test(exact.slice(exact.length - 40))) { // an exact tie: round half to even
    const digits = BigInt(exact.slice(0, exact.length - 40).replace(".", "") || "0");
    const n = digits % 2n === 0n ? digits : digits + 1n;
    const t = n.toString().padStart(d + 1, "0");
    s = d ? `${t.slice(0, t.length - d)}.${t.slice(t.length - d)}` : t;
  }
  return (neg ? "-" : "") + s;
}
export const signed = (x, d) => (x < 0 || Object.is(x, -0) ? "" : "+") + fixed(x, d);
export const percent = (p, d) => `${fixed(100 * p, d)}%`;

function learnedPanel({ autoload = false } = {}) {
  let info = null, loaded = false, explained = null;
  const status = el("p", { class: "fr-hint", role: "status", "aria-live": "polite" });
  const prompt = el("input", { class: "fr-text", value: "once upon a time", spellcheck: "false", "aria-label": "Prompt" });
  const seed = el("input", { class: "fr-num-in", type: "number", min: "0", step: "1", value: "1", "aria-label": "Seed" });
  const samples = el("input", { class: "fr-num-in", type: "number", min: "1", max: "10", step: "1", value: "3", "aria-label": "Samples" });
  const lines = el("ol", { class: "fr-gen" });
  const genCmd = el("code", { class: "fr-cmd" });
  const genProblem = el("p", { class: "fr-problem" });
  const prefix = el("input", { class: "fr-text", value: "the dog wanted to play with the cat , so the dog ran to the", spellcheck: "false", "aria-label": "Prefix" });
  const row = el("div", { class: "fr-sentence" });
  const stages = el("div", { class: "fr-stages" });
  const expCmd = el("code", { class: "fr-cmd" });
  const expProblem = el("p", { class: "fr-problem" });
  const askGen = latest(call), askExp = latest(call);
  onResize(row, () => explained && drawArcs());
  const mb = (n) => `${(n / 1e6).toFixed(1)} MB`;
  const options = () => ({ checkpoint: { url: new URL(info.checkpoint, import.meta.url).href, files: info.files },
    onprogress: ({ loaded: n, total }) => { if (!loaded) status.textContent = `Downloading the checkpoint: ${mb(n)} of ${mb(total)}…`; } });
  const quote = (t) => `"${t.replace(/["\\$`]/g, "\\$&")}"`;
  const tokenLine = (ws) => ws.join(" ");

  async function generate() {
    genProblem.textContent = "";
    const s = Number(seed.value), n = Number(samples.value);
    if (!Number.isSafeInteger(s) || s < 0) { genProblem.textContent = "the seed is a whole number from 0"; return; }
    if (!Number.isInteger(n) || n < 1 || n > 10) { genProblem.textContent = "between 1 and 10 samples"; return; }
    genCmd.textContent = `qlm block generate CKPT --prompt ${quote(prompt.value)} --seed ${s} --samples ${n}`;
    let a;
    try { a = await askGen({ cmd: "generate", prompt: prompt.value, seed: s, samples: n }, options()); } catch (e) { if (e.message !== "superseded") genProblem.textContent = e.message; return; }
    ready();
    lines.replaceChildren(...a.lines.map((ws) => el("li", {}, ws.map((w, i) => el("button", { type: "button", class: "fr-wordbtn" + (i < a.prompt.length ? " given" : ""),
      title: `inspect the word after “${tokenLine(ws.slice(0, i + 1))}”`, onclick: () => { prefix.value = tokenLine(ws.slice(0, i + 1)); explain(); prefix.scrollIntoView({ block: "nearest", behavior: "smooth" }); } }, w)))));
  }

  function stage(letter, title, sub, ...body) {
    return el("section", { class: "fr-stage" }, el("p", { class: "fr-stage-head" }, el("span", { class: "fr-stage-letter" }, letter), el("strong", {}, title), el("span", { class: "fr-hint" }, sub)), ...body);
  }
  const table = (head, rows, cls = "") => el("div", { class: "fr-table-wrap" }, el("table", { class: "fr-table " + cls },
    el("thead", {}, el("tr", {}, head.map((h) => el("th", {}, h)))), el("tbody", {}, rows)));

  function drawArcs() {
    const a = explained;
    const weights = a.prefix.map((_, i) => a.candidates.find((c) => c.pos === i + 1)?.weight ?? 0);
    arcs(row, a.prefix.length - 1, weights, { min: 0.005 });
  }

  async function explain() {
    expProblem.textContent = "";
    expCmd.textContent = `qlm block explain CKPT ${quote(prefix.value)} --top 5`;
    let a;
    try { a = await askExp({ cmd: "explain", text: prefix.value, top: 5 }, options()); } catch (e) { if (e.message !== "superseded") expProblem.textContent = e.message; return; }
    ready();
    explained = a;
    const last = a.prefix.length - 1;
    const w = (c) => a.candidates.find((x) => x.pos === c + 1);
    row.replaceChildren(...a.prefix.map((t, i) => el("div", { class: "fr-chip" + (i === last ? " query" : "") + (w(i) && w(i).weight >= 0.1 ? " found" : "") },
      el("span", { class: "fr-word" }, t), el("small", {}, i === last ? "query" : w(i) ? percent(w(i).weight, 1) : "·"))),
      el("div", { class: "fr-chip next" }, el("span", { class: "fr-word" }, "?"), el("small", {}, `word ${a.t + 1}`)));
    requestAnimationFrame(drawArcs);
    const maxW = Math.max(...a.candidates.map((c) => c.weight), 1e-9);
    const top = a.top[0];
    stages.replaceChildren(
      stage("a", "Where to look", "each earlier word's score = content + distance + by-query",
        a.candidates.length ? table(["pos", "word", "dist", "band", "content", "distance", "by-query", "score"], a.candidates.map((c) =>
          el("tr", {}, el("td", {}, c.pos), el("td", { class: "w" }, c.word), el("td", {}, c.dist), el("td", {}, c.band),
            ...[c.content, c.distance, c.by_query].map((x) => el("td", { class: x < 0 ? "neg" : "pos" }, signed(x, 3))), el("td", { class: "sum" }, signed(c.score, 3)))))
          : el("p", { class: "fr-mute" }, "no earlier word to look at yet"),
        el("p", { class: "fr-note" }, "content: how this query word relates to that word (q M k). distance: the learned preference for the distance band, the same for every query. by-query: how this query word shifts that band's preference.")),
      stage("b", "How much of each", `the engine's ${a.weighting} over the scores`,
        a.candidates.length ? el("div", { class: "fr-weights" }, a.candidates.map((c) => el("div", { class: "fr-wrow" },
          el("span", { class: "w" }, c.word), el("span", { class: "fr-bar" }, el("span", { style: `width:${(100 * c.weight / maxW).toFixed(2)}%` })), el("code", {}, percent(c.weight, 1)))))
          : el("p", { class: "fr-mute" }, "—"),
        a.candidates.length ? el("p", { class: "fr-note" }, `${a.candidates.length} candidates; effective reads ${fixed(a.effective_reads, 2)} (entropy ${fixed(a.entropy_bits, 2)} bits). Bars are relative to the largest weight.`) : null),
      stage("c", "What it reads", "the weighted blend of those words' vectors",
        a.nearest.length ? el("div", { class: "fr-detail" },
          el("div", {}, el("small", {}, "LENGTH OF THE READ"), el("code", {}, fixed(a.read_length, 3))),
          el("div", {}, el("small", {}, "NEAREST WORDS (COSINE)"), a.nearest.map((n) => el("span", { class: "fr-pill read" }, `${n.word} ${fixed(n.cos, 2)}`))))
          : el("p", { class: "fr-mute" }, "nothing: there is no earlier word to read")),
      stage("d", "How it is used", "each word's logit = current word + read + bias; p is the softmax over all words",
        table(["word", "p", "current", "read", "bias"], a.top.map((r) => el("tr", {}, el("td", { class: "w" }, r.word), el("td", { class: "sum" }, percent(r.p, 2)),
          ...[r.current, r.read, r.bias].map((x, k) => el("td", { class: (k === 1 ? "rd " : "") + (x < 0 ? "neg" : "pos") }, signed(x, 3))))))),
      stage("e", "Without the read", "recomputed by the engine: the state rebuilt with the read set to zero, then decoded again",
        el("div", { class: "fr-compare" },
          el("p", {}, el("strong", {}, top.word), ` ${percent(top.p, 2)} with the read → `, el("strong", {}, percent(top.p_without_read, 2)), " without it"),
          table(["word", "with the read", "without"], a.top.map((r) => el("tr", {}, el("td", { class: "w" }, r.word), el("td", {}, percent(r.p, 2)), el("td", {}, percent(r.p_without_read, 2))))),
          el("div", { class: "fr-detail" }, el("div", {}, el("small", {}, "ITS OWN TOP WORDS"), a.without_read.map((r) => el("span", { class: "fr-pill" }, `${r.word} ${percent(r.p, 2)}`)))))));
  }

  function ready() {
    if (loaded) return;
    loaded = true;
    status.textContent = `Checkpoint ${info.id.slice(0, 8)}… verified and loaded (${mb(info.bytes)}, f64, unchanged).`;
  }
  function start() {
    load.remove();
    status.textContent = `Downloading the checkpoint (${mb(info.bytes)})…`;
    generate();
    explain();
  }
  const load = el("button", { type: "button", class: "fr-go", onclick: start }, "Load the model");
  const panel = el("section", { class: "fr-panel", "data-panel": "learned" },
    el("p", { class: "fr-label" }, "05 / Q-LM'S LEARNED ATTENTION: ONE PREDICTION, STAGE BY STAGE"),
    el("p", { class: "fr-badge" }, "Sentence-level model: it reads one sentence at a time, from its start."),
    el("p", { class: "fr-lede" }, "The first version of Q-LM's block model (BC-100k): its word vectors are built from 100,000 TinyStories sentences, and its attention and prediction table are fitted on 15,000 of them. It is built from explicit operations, each learned on its own; where to look is a learned relevance, fitted with local gradients rather than end-to-end backpropagation. Generate a sentence, then inspect how it predicts the word after any prefix: where it looks, how much of each word it takes, what that reads, and how the read changes the prediction."),
    el("div", { class: "fr-row" }, load, status),
    el("p", { class: "fr-label" }, "GENERATE"),
    el("div", { class: "fr-row" }, prompt,
      el("label", { class: "fr-hint" }, "seed ", seed), el("label", { class: "fr-hint" }, "samples ", samples),
      el("button", { type: "button", class: "fr-go", onclick: () => { load.isConnected ? start() : generate(); } }, "Generate")),
    lines, genProblem, el("p", { class: "fr-note" }, "The same as ", genCmd, ": the command's splitmix64 generator, one draw per word. Click a word to inspect the prediction after it."),
    el("p", { class: "fr-label" }, "INSPECT THE NEXT WORD"),
    el("div", { class: "fr-row" }, prefix, el("button", { type: "button", class: "fr-go", onclick: () => { load.isConnected ? start() : explain(); } }, "Explain")),
    row, stages, expProblem, el("p", { class: "fr-note" }, "The same as ", expCmd, "."),
    el("p", { class: "fr-label" }, "THE ENGINE'S OWN CODE: THE READ, AND THE PREDICTION WITHOUT IT"),
    code("block_read"),
    el("p", { class: "fr-note" }, "Runs Q-LM's block engine (qlm-block, compiled to WebAssembly) on checkpoint ATTENTION-SCALE-001 BC-100k, fetched unchanged (f64) and verified by its sha256 hashes before use. Text is lower-cased and split as the training data was; words outside its 8,525-word vocabulary become <unk>. Trained on TinyStories (Eldan & Li, 2023; CDLA-Sharing-1.0)."));
  // The checkpoint is not published yet: it is served only where a developer has put a copy.
  genCmd.textContent = `qlm block generate CKPT --prompt ${quote(prompt.value)} --seed ${seed.value} --samples ${samples.value}`;
  expCmd.textContent = `qlm block explain CKPT ${quote(prefix.value)} --top 5`;
  const unpublished = (why) => {
    load.remove();
    row.hidden = true;
    for (const c of panel.querySelectorAll("input, button")) c.disabled = true;
    status.replaceChildren(el("span", { class: "fr-unpublished" }, el("strong", {}, "This model is not published yet. "), why,
      " A developer with the checkpoint enables this panel with ", el("code", {}, "QLM_BC_CKPT=/path/to/fblock-F1-100k-att-learnBC node web/build.mjs"),
      ", which checks every file against learned.json and copies it to web/ckpt/ (kept out of git)."));
  };
  fetch(new URL("learned.json", import.meta.url)).then((r) => r.json()).then(async (d) => {
    info = d;
    load.textContent = `Load the model (${mb(d.bytes)})`;
    panel.querySelector(".fr-note:last-of-type").append(` Checkpoint ${d.id}.`);
    let manifest = null;
    try { const r = await fetch(new URL(`${d.checkpoint}manifest.json`, import.meta.url)); if (r.ok) manifest = await r.json(); } catch { /* not served here */ }
    if (!manifest) return unpublished(`Its checkpoint (${d.id.slice(0, 8)}…) is not on this server.`);
    if (manifest.checkpoint_id !== d.id) return unpublished(`The checkpoint on this server is ${String(manifest.checkpoint_id).slice(0, 8)}…, not ${d.id.slice(0, 8)}….`);
    if (autoload) start();
  });
  return panel;
}

// The functions the page runs, cut from the compiled source at build time (source.json).
let sourcePromise = null;
const source = () => (sourcePromise ??= fetch(new URL("source.json", import.meta.url)).then((r) => r.json()));
function code(...names) {
  const box = el("div", { class: "fr-source" });
  source().then((s) => box.replaceChildren(...names.map((n) => el("figure", {},
    el("figcaption", {}, `${s[n].file}, line${s[n].from === s[n].to ? "" : "s"} ${s[n].from}${s[n].from === s[n].to ? "" : "–" + s[n].to}`),
    el("pre", {}, s[n].code)))));
  return box;
}
// Only the latest request's answer is drawn: rapid clicks cannot leave an older answer on screen.
function latest(fn) {
  let n = 0;
  return async (...args) => { const mine = ++n; const a = await fn(...args); if (mine !== n) throw new Error("superseded"); return a; };
}
// Redraw a panel's arcs when its width changes.
function onResize(node, redraw) {
  if (typeof ResizeObserver === "undefined") return;
  let w = 0;
  new ResizeObserver((entries) => { const nw = entries[0].contentRect.width; if (Math.abs(nw - w) > 1) { w = nw; redraw(); } }).observe(node);
}

const PANELS = { toy: toyPanel, lily: lilyPanel, qlm: qlmPanel, gpt2: gpt2Panel, learned: learnedPanel };

// learned downloads its checkpoint (about 14 MB) by itself only when it is asked for by name;
// in the full page it waits for a click.
export function mountPlayground(host, { panels, theme = "auto" } = {}) {
  const chosen = panels ?? Object.keys(PANELS);
  const root = el("div", { class: "fr" + (theme === "light" ? " fr-light" : "") }, chosen.map((p) => PANELS[p]({ autoload: panels != null })));
  host.replaceChildren(root);
  return { destroy: () => host.replaceChildren() };
}
