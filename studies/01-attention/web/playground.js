// FIND is not READ: an interactive study. No framework.
//
//   mountPlayground(host, { panels = ["toy", "lily", "qlm", "gpt2"], theme = "auto" })
//
// toy, lily and qlm run findread.wasm (Rust, compiled for WASI) in a worker: the numbers drawn
// are the numbers it returned. gpt2 replays recorded LARQL runs of GPT-2 small (gpt2-recorded.json):
// nothing here runs GPT-2, and it shows nothing for an arm that was never run.

let worker = null;
let nextId = 0;
const pending = new Map();

function call(request) {
  if (!worker) {
    worker = new Worker(new URL("worker.js", import.meta.url), { type: "module" });
    worker.onmessage = (e) => {
      const { id, answer, error } = e.data;
      const p = pending.get(id);
      pending.delete(id);
      if (!p) return;
      if (error) p.reject(new Error(error));
      else if (answer.error) p.reject(new Error(answer.error));
      else p.resolve(answer);
    };
  }
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject });
    worker.postMessage({ id, wasmUrl: new URL("findread.wasm", import.meta.url).href, request });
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

function toyPanel() {
  const state = { query: "name", key3name: false, max: false };
  const cards = el("div", { class: "fr-cards" });
  const read = el("div", { class: "fr-read", role: "status", "aria-live": "polite" });
  const sums = el("div", { class: "fr-sums" });
  const ask = latest(call);
  async function update() {
    const labels = FACTS.map(([k]) => k);
    if (state.key3name) labels[2] = "name";
    const contents = FACTS.map(([, v]) => v);
    if (state.max) contents[1] = "Max";
    const keyVec = (label) => onehot(["animal", "name", "colour"].indexOf(label), 3, 2);
    let a;
    try { a = await ask({ cmd: "toy", q: keyVec(state.query), keys: labels.map(keyVec), values: contents.map((w) => onehot(WORDS.indexOf(w), 4)) }); } catch { return; }
    cards.replaceChildren(...labels.map((label, i) => el("div", { class: "fr-card", style: `--w:${a.weights[i]}` },
      el("div", { class: "fr-key" }, el("small", {}, "KEY"), label),
      el("div", { class: "fr-value" }, el("small", {}, "VALUE"), contents[i]),
      el("div", { class: "fr-bar" }, el("span", { style: `width:${100 * a.weights[i]}%` })),
      el("div", { class: "fr-num" }, `score ${a.scores[i].toFixed(1)} · weight ${a.weights[i].toFixed(3)}`))));
    const mix = WORDS.map((w, i) => [w, a.read[i]]).filter(([, x]) => x > 0.001);
    // The headline names the blend when no single value dominates it.
    const big = mix.filter(([, x]) => x > 0.25).sort((p, q) => q[1] - p[1]).map(([w]) => w);
    read.replaceChildren(el("small", {}, "READ"), el("strong", {}, big.length > 1 ? `a blend of ${big.join(" and ")}` : WORDS[a.read_index]),
      el("div", { class: "fr-mix" }, mix.map(([w, x]) => el("span", { style: `flex:${x}`, title: `${w} ${x.toFixed(3)}` }, x > 0.12 ? `${w} ${pct(x)}` : ""))));
    sums.textContent = `scores = keys · query = [${a.scores.map((x) => x.toFixed(1)).join(", ")}]   weights = softmax(scores) = [${a.weights.map((x) => x.toFixed(3)).join(", ")}]`;
  }
  const panel = el("section", { class: "fr-panel", "data-panel": "toy" },
    el("p", { class: "fr-label" }, "01 / FIND, THEN READ"),
    el("p", { class: "fr-lede" }, "Three facts. Each has a key, what it is about, and a value, what it holds. Ask a question, the query. Every key is scored against it, the scores become weights, and you read a blend of the values."),
    el("div", { class: "fr-row" },
      el("span", { class: "fr-hint" }, "Query"),
      choice([["animal", "animal"], ["name", "name"], ["colour", "colour"]], state.query, (v) => { state.query = v; update(); })),
    el("div", { class: "fr-row" },
      el("label", {}, el("input", { type: "checkbox", onchange: (e) => { state.key3name = e.target.checked; update(); } }), " change a key: the third fact's key also says ", el("code", {}, "name")),
      el("label", {}, el("input", { type: "checkbox", onchange: (e) => { state.max = e.target.checked; update(); } }), " change a value: the second fact holds ", el("code", {}, "Max"))),
    cards, read, el("pre", { class: "fr-sums-pre" }, sums),
    el("p", { class: "fr-label" }, "THE CODE RUNNING THIS PANEL: RUST, COMPILED TO WEBASSEMBLY"),
    code("attention", "softmax"));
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
    el("p", { class: "fr-label" }, "03 / Q-LM: A GRAPH, NO NEURAL NETWORK"),
    el("p", { class: "fr-lede" }, "Q-LM reads a story into a graph, one node per word. One learned operation looks back from the current word using a table of counted lifts: how much likelier the word that followed an earlier node is to come next. Then it reads either that node's word, or the word that came after it."),
    el("div", { class: "fr-row" }, input, choice([["w", "read the word"], ["succ", "read what came after"]], value, (v) => { value = v; run(); }),
      el("button", { type: "button", class: "fr-go", onclick: run }, "Run")),
    el("div", { class: "fr-row" }, el("button", { type: "button", onclick: () => { if (answer && step > 0) { step--; draw(); } } }, "←"),
      el("button", { type: "button", onclick: () => { if (answer && step < answer.passes.length - 1) { step++; draw(); } } }, "→"), counter),
    graph, detail, problem,
    el("p", { class: "fr-label" }, "THE ENGINE'S OWN CODE: HOW IT FINDS, AND WHAT IT READS"),
    code("qlm_score", "qlm_strength", "qlm_read"),
    el("p", { class: "fr-note" }, "Line widths are each match's score relative to the best match, not probabilities. Runs Q-LM's working graph (qlm-graph at release trace-golden-v1, compiled to WebAssembly) with WG-001's lift table: 40,182 pairs counted from 300 TinyStories stories. Lower-case words from its vocabulary only; a full stop ends a sentence."));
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

const PANELS = { toy: toyPanel, lily: lilyPanel, qlm: qlmPanel, gpt2: gpt2Panel };

export function mountPlayground(host, { panels = Object.keys(PANELS), theme = "auto" } = {}) {
  const root = el("div", { class: "fr" + (theme === "light" ? " fr-light" : "") }, panels.map((p) => PANELS[p]()));
  host.replaceChildren(root);
  return { destroy: () => host.replaceChildren() };
}
