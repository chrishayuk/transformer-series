// A word is not its representation: an interactive study. No framework.
//
//   mountStudy(host, { panels = ["company", "learned", "play", "identity", "game"], theme = "auto", cinema = false })
//
// company runs python/embeddings.py's recipe in the browser (compute.js) on a corpus you can edit.
// learned reads Q-LM FR's real word vectors (fr-embed.f32). play and identity draw recorded values
// from FR (data.json, written by web/export.py). tests/verify.mjs checks the browser's arithmetic
// against Python's.

import { wordVectors, nearest, embedRows, cosine, foldIn, guesses, predictWith, inContext, cos } from "./compute.js";

const here = (f) => new URL(f, import.meta.url);
let dataP = null;
const data = () => (dataP ??= fetch(here("data.json")).then((r) => r.json()));
let gameP = null;
const game = () => (gameP ??= fetch(here("game.json")).then((r) => r.json()));
let embedP = null;
const embeds = () => (embedP ??= Promise.all([data(), fetch(here("fr-embed.f32")).then((r) => r.arrayBuffer())])
  .then(([d, buf]) => embedRows(buf, d.embed.rows, d.embed.dims)));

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
const SVGNS = "http://www.w3.org/2000/svg";
const svg = (tag, attrs = {}, ...kids) => {
  const n = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  for (const kid of kids) n.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return n;
};
const f3 = (x) => (x < 0 ? "−" : "") + Math.abs(x).toFixed(3);
const signed = (x, d = 2) => (x < 0 ? "−" : "+") + Math.abs(x).toFixed(d);
// What a panel shows: computed here, now, or values recorded from the model.
const LIVE = "LIVE · computed in your browser";
const RECORDED = "RECORDED · measured from Q-LM FR, replayed";
const badge = (kind) => el("p", { class: "fr-badge" + (kind === RECORDED ? " fr-badge-recorded" : "") }, kind);
const pct = (x) => `${(100 * x).toFixed(x < 0.1 ? 1 : 0)}%`;

function choice(options, value, onpick) {
  const bar = el("div", { class: "fr-choice", role: "group" });
  for (const [v, label] of options)
    bar.append(el("button", { type: "button", class: v === value ? "on" : "", "aria-pressed": String(v === value),
      onclick: (e) => { for (const b of bar.children) { b.classList.toggle("on", b === e.currentTarget); b.setAttribute("aria-pressed", String(b === e.currentTarget)); } onpick(v); } }, label));
  return bar;
}
function chips(words, value, onpick, bold = new Set()) {
  const box = el("div", { class: "fr-chips" });
  const draw = (v) => box.replaceChildren(...words.map((w) => el("button", { type: "button", class: w === v ? "on" : "",
    onclick: () => { draw(w); onpick(w); } }, bold.has(w) ? el("strong", {}, w) : w)));
  draw(value);
  return box;
}
// One bar per entry: label, bar (scaled to max), number.
function bars(entries, { max = 1, fmt = f3, colour = "var(--fr-read)" } = {}) {
  return el("div", { class: "fr-weights" }, entries.map(([w, x]) => el("div", { class: "fr-wrow" },
    el("span", {}, w),
    el("span", { class: "fr-bar" }, el("span", { style: `width:${Math.max(0, Math.min(1, x / max)) * 100}%;background:${colour}` })),
    el("code", {}, fmt(x)))));
}
// A vector as a strip of cells: blue for positive, red for negative, strength by size.
function strip(v) {
  const m = Math.max(...v.map(Math.abs)) || 1;
  return el("div", { class: "fr-strip", title: `${v.length} numbers` }, Array.from(v, (x) => el("span", {
    style: `background:color-mix(in srgb, ${x >= 0 ? "var(--fr-find)" : "var(--fr-red)"} ${Math.round((100 * Math.abs(x)) / m)}%, var(--fr-card))` })));
}
const sentence = (text, word) => el("div", { class: "fr-sentence" },
  text.split(" ").map((w, i, a) => el("div", { class: "fr-chip" + (i === a.length - 1 && w === word ? " query" : "") }, el("div", { class: "fr-word" }, w))));

// ---------- 01 / the company a word keeps ----------
function companyPanel() {
  const state = { window: 2, dims: 3, word: "cat" };
  const corpus = el("textarea", { class: "fr-corpus", spellcheck: "false", "aria-label": "corpus, one sentence per line" });
  const picker = el("div");
  const plot = el("div");
  const near = el("div");
  const steps = el("div", { class: "fr-steps" });
  const problem = el("p", { class: "fr-problem" });
  let timer = null;
  corpus.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(update, 200); });

  function update() {
    const lines = corpus.value.split("\n");
    let t;
    try { t = wordVectors(lines, { window: state.window, dims: state.dims }); } catch (e) { problem.textContent = e.message; return; }
    if (t.words.length < 3) { problem.textContent = "Give it at least three different words."; return; }
    if (t.words.length > 80) { problem.textContent = `${t.words.length} different words: keep it under 80, it runs in your browser.`; return; }
    problem.textContent = "";
    if (!t.words.includes(state.word)) state.word = t.words[0];
    picker.replaceChildren(chips(t.words.filter((w) => w !== "the"), state.word, (w) => { state.word = w; update(); }));
    const i = t.words.indexOf(state.word);
    const top = nearest(t.vectors, t.words, i, 3);
    near.replaceChildren(el("p", { class: "fr-label" }, `NEAREST TO “${state.word}”`), bars(top));
    // COUNT → WEIGHT → SQUEEZE, for the chosen word, from the same numbers the vectors are built from
    const seen = t.words.map((w, j) => [w, t.counts[i][j], t.ppmi[i][j]]).filter(([, c]) => c > 0);
    const byCount = [...seen].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]));
    const byWeight = [...seen].sort((a, b) => b[2] - a[2] || a[0].localeCompare(b[0]));
    const v = t.vectors[i];
    steps.replaceChildren(
      el("div", {}, el("p", { class: "fr-label" }, "1 / COUNT"), el("p", { class: "fr-hint" }, `the words within ${state.window} of “${state.word}”`),
        bars(byCount.map(([w, c]) => [w, c]), { max: Math.max(...byCount.map((r) => r[1])), fmt: (x) => `×${x}` })),
      el("div", {}, el("p", { class: "fr-label" }, "2 / WEIGHT"), el("p", { class: "fr-hint" }, "how much more often than chance (PPMI)"),
        bars(byWeight.map(([w, , x]) => [w, x]), { max: Math.max(...byWeight.map((r) => r[2])) || 1, fmt: (x) => x.toFixed(2), colour: "var(--fr-accent)" })),
      el("div", {}, el("p", { class: "fr-label" }, "3 / SQUEEZE"), el("p", { class: "fr-hint" }, `every word’s weights, squeezed to ${v.length} numbers (SVD)`),
        strip(v), el("p", { class: "fr-num" }, v.map((x) => x.toFixed(2)).join("  ")),
        el("p", { class: "fr-hint" }, "Each number's sign is arbitrary; only how words compare matters.")));
    // the first two directions, as a picture
    const W = 420, H = 260, P = 28;
    const xs = t.vectors.map((v) => v[0]), ys = t.vectors.map((v) => v[1] ?? 0);
    const sx = (x) => P + ((x - Math.min(...xs)) / ((Math.max(...xs) - Math.min(...xs)) || 1)) * (W - 2 * P);
    const sy = (y) => H - P - ((y - Math.min(...ys)) / ((Math.max(...ys) - Math.min(...ys)) || 1)) * (H - 2 * P);
    const nearSet = new Set(top.map(([w]) => w));
    plot.replaceChildren(svg("svg", { class: "fr-scatter", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "the words on their first two directions" },
      ...t.words.map((w, j) => svg("g", { class: w === state.word ? "sel" : nearSet.has(w) ? "near" : "" },
        svg("circle", { cx: sx(xs[j]), cy: sy(ys[j]), r: 4 }),
        svg("text", { x: sx(xs[j]) + 6, y: sy(ys[j]) - 5 }, w)))));
  }
  data().then((d) => { corpus.value = d.toy.corpus.join("\n"); update(); });
  return el("section", { class: "fr-panel", "data-panel": "company" },
    el("p", { class: "fr-label" }, "01 / WHO AM I? THE COMPANY A WORD KEEPS"), badge(LIVE),
    el("p", { class: "fr-lede" }, "Count the words around each word. Weight the company that's more common than chance, so a word like “the”, which is next to everything, counts for less (PPMI). Squeeze what's left into a few numbers (SVD). Words that keep the same company end up close together. Edit the sentences and watch."),
    corpus,
    el("div", { class: "fr-row" }, el("span", { class: "fr-hint" }, "window"), choice([[1, "±1"], [2, "±2"], [3, "±3"]], 2, (v) => { state.window = v; update(); }),
      el("span", { class: "fr-hint" }, "dimensions"), choice([[2, "2"], [3, "3"], [5, "5"]], 3, (v) => { state.dims = v; update(); })),
    problem, picker,
    steps,
    el("div", { class: "fr-two" }, plot, near),
    el("p", { class: "fr-note" }, "The picture shows the first two directions only. This is python/embeddings.py from the video, run in your browser (compute.js); with the starting sentences, window ±2 and 3 dimensions, tests/verify.mjs checks it gives Python's numbers."));
}

// ---------- 02 / what my model learned ----------
function learnedPanel() {
  const state = { word: "lily" };
  const out = el("div");
  const input = el("input", { class: "fr-text", placeholder: "any word, e.g. dog", "aria-label": "a word" });
  const problem = el("p", { class: "fr-problem" });
  const picker = el("div");
  async function update() {
    const [d, rows] = await Promise.all([data(), embeds()]);
    const i = d.vocab.indexOf(state.word);
    if (i < 0) { problem.textContent = `“${state.word}” isn't in the model's ${d.vocab.length.toLocaleString()}-word vocabulary.`; return; }
    problem.textContent = "";
    const top = nearest(rows, d.vocab, i, 5);
    const pre = new Set(Object.keys(d.embed.reference));
    out.replaceChildren(el("p", { class: "fr-label" }, `FIVE NEAREST WORD VECTORS TO “${state.word}”`), bars(top),
      el("p", { class: "fr-note" }, pre.has(state.word)
        ? "One of the six words chosen before the run (experiments/protocol.md)."
        : "Your own word: exploration, not part of the pre-registered six."));
  }
  data().then((d) => {
    const six = Object.keys(d.embed.reference);
    picker.replaceChildren(chips(six, state.word, (w) => { state.word = w; input.value = ""; update(); }, new Set(six)));
    update();
  });
  input.addEventListener("keydown", (e) => { if (e.key === "Enter" && input.value.trim()) { state.word = input.value.trim().toLowerCase(); update(); } });
  return el("section", { class: "fr-panel", "data-panel": "learned" },
    el("p", { class: "fr-label" }, "02 / WHAT HAS MY MODEL LEARNED?"), badge(LIVE),
    el("p", { class: "fr-lede" }, "The same recipe at scale: Q-LM's FR model, word vectors built from 100,000 TinyStories sentences. Pick a word, or type one."),
    picker, el("div", { class: "fr-row" }, input), problem, out,
    el("p", { class: "fr-note" }, "Measured: FR's word vectors (64 numbers each, fr-embed.f32), cosine similarity over its whole vocabulary, computed in your browser. Note lily: its neighbours are other names. Its vector says “a name”. Panel 04 asks whether it also says which one."));
}

// ---------- 03 / same word, different job ----------
function playPanel() {
  const state = { word: "play", view: "role" };
  const body = el("div");
  const LABEL = { A: ["A", "reference"], B: ["B", "different job"], C: ["C", "same job"] };
  async function update() {
    const d = await data();
    const [rows] = await Promise.all([state.view === "word" ? embeds() : null]);
    const j = d.jobs.find((x) => x.word === state.word);
    const vec = (k) => (state.view === "word" ? rows[d.vocab.indexOf(j.word)] : j.sentences[k].role);
    const lines = ["A", "B", "C"].map((k) => el("div", { class: "fr-jobrow" },
      el("div", { class: "fr-tag" }, `${LABEL[k][0]} · ${LABEL[k][1]}`, el("strong", {}, j.jobs["ABC".indexOf(k)])),
      sentence(j.sentences[k].text, j.word),
      strip(vec(k)),
      el("div", { class: "fr-next" }, "next: ", j.sentences[k].next.map(([w, p]) => `${w} ${pct(p)}`).join(" · "))));
    const ab = cosine(vec("A"), vec("B")), ac = cosine(vec("A"), vec("C"));
    const what = state.view === "word" ? "WORD VECTOR" : "ROLE";
    const meter = (label, x, c) => el("div", { class: "fr-meter" }, el("small", {}, label), el("div", { class: "fr-pct", style: `--c:${c}` }, f3(x)));
    body.replaceChildren(...lines, el("div", { class: "fr-meters" },
      meter(`${what} SIMILARITY · A vs B (different job)`, ab, ab < 0.5 ? "var(--fr-red)" : "var(--fr-find)"),
      meter(`${what} SIMILARITY · A vs C (same job)`, ac, "var(--fr-find)"),
      el("div", { class: "fr-meter" }, el("small", {}, "ALL SIX WORDS (chosen before the run)"),
        el("div", { class: "fr-num" }, d.jobs.map((x) => `${x.word} ${f3(x.role_cos.AB)} / ${f3(x.role_cos.AC)}`).join(" · ")),
        el("div", { class: "fr-num" }, `role A·B below A·C: ${d.jobs.filter((x) => x.role_cos.AB < x.role_cos.AC).length} of ${d.jobs.length}`))),
      el("p", { class: "fr-note" }, state.view === "word"
        ? "Word vector: one per word, learned once. The same in every sentence, so every similarity is 1.000."
        : "Role: a running guess about what job the word is doing, updated word by word from the left (an HMM, fitted with Baum–Welch; 32 numbers). It mostly follows the word before: “to” → verb-like, “the” → noun-like."));
  }
  const top = el("div", { class: "fr-row" });
  data().then((d) => {
    top.replaceChildren(chips(d.jobs.map((x) => x.word), state.word, (w) => { state.word = w; update(); }),
      choice([["word", "word vector"], ["role", "role"]], state.view, (v) => { state.view = v; update(); }));
    update();
  });
  return el("section", { class: "fr-panel", "data-panel": "play" },
    el("p", { class: "fr-label" }, "03 / SAME WORD, DIFFERENT JOB"), badge(RECORDED),
    el("p", { class: "fr-lede" }, "Each word in three sentences: A, B doing a different job, and C doing the same job as A after different words. Switch between the word vector and the role, the part that depends on the sentence."),
    top, body,
    el("p", { class: "fr-note" }, "Measured: Q-LM FR, role vectors and next-word predictions recorded by web/export.py; similarities recomputed here and checked against Python (tests/verify.mjs). Six words chosen before the run; gate 4 of 6; result 6 of 6 (experiments/results.md)."));
}

// ---------- 04 / similarity is not identity ----------
function identityPanel() {
  const state = { name: "lily" };
  const body = el("div");
  const picker = el("div", { class: "fr-row" });
  async function update() {
    const d = await data();
    const n = d.identity.names.find((x) => x.name === state.name);
    const s = d.identity.summary;
    const said = n.top_whole[0][0];
    const maxPush = Math.max(...n.top_whole.map(([, x]) => x), ...n.top_own.map(([, x]) => x), 0.01);
    body.replaceChildren(
      el("p", { class: "fr-big" }, said === n.name
        ? el("span", {}, "Read ", el("em", {}, n.name), "'s vector back, and among the 54 names the read favours ", el("em", {}, said), ".")
        : el("span", {}, "Read ", el("em", {}, n.name), "'s vector back, and among the 54 names the read favours ", el("strong", {}, said), ".")),
      el("div", { class: "fr-two" },
        el("div", {},
          el("p", { class: "fr-label" }, "SIMILAR: THE NAMES NEAREST TO IT"), bars(n.nearest),
          el("p", { class: "fr-label" }, "BUT NOT THE SAME: ITS DEVIATION FROM THE AVERAGE NAME"),
          el("div", { class: "fr-bar" }, el("span", { style: `width:${100 * n.own_share}%;background:var(--fr-accent)` })),
          el("p", { class: "fr-num" }, `Removing the average name leaves a deviation ${pct(n.own_share)} as long as the vector (a ratio of lengths): information specific to ${n.name}, not necessarily a pure identity code. Cosine to the average name ${f3(n.cos_to_mean)}.`)),
        el("div", {},
          el("p", { class: "fr-label" }, `READ THE WHOLE VECTOR · ${n.name} RANKS ${n.whole_rank} OF 54`), bars(n.top_whole, { max: maxPush, fmt: (x) => signed(x), colour: "var(--fr-red)" }),
          el("p", { class: "fr-label" }, `READ ONLY THE DEVIATION · ${n.name} RANKS ${n.own_rank} OF 54`), bars(n.top_own, { max: maxPush, fmt: (x) => signed(x), colour: "var(--fr-accent)" }))),
      el("p", { class: "fr-note" }, `Across all 54 names: the deviation alone pushes the right name up by ${signed(s.own_push_mean)} logits on average and puts it on top for ${s.own_top} of 54. But the part every name shares pushes some names more than others (spread ${s.shared_push_sd.toFixed(2)} logits; max is favoured most), so the whole vector puts the right name on top for ${s.whole_top} of 54. Name-specific information is represented and contributes, but its push is overwhelmed by the shared part. These are the read's pushes ranked among the 54 names, not the model's full next-word prediction. A contributing mechanism, not the whole story of name recall.`));
  }
  data().then((d) => {
    const sel = el("select", { "aria-label": "a name", onchange: (e) => { state.name = e.target.value; update(); } },
      d.identity.names.map((x) => el("option", { value: x.name, selected: x.name === state.name }, x.name)));
    picker.replaceChildren(el("span", { class: "fr-hint" }, "name"), sel);
    update();
  });
  return el("section", { class: "fr-panel", "data-panel": "identity" },
    el("p", { class: "fr-label" }, "04 / SIMILARITY IS NOT IDENTITY"), badge(RECORDED),
    el("p", { class: "fr-lede" }, "When attention reads an earlier word, it reads that word's vector. So suppose all of the attention lands on the name: what does the model's readout make of it?"),
    picker, body,
    el("p", { class: "fr-note" }, "Measured: Q-LM FR's readout, its read part applied to each name's word vector (the push a read with all attention on that name adds), over the 54 names of the name-recall test. Recorded by web/export.py; experiments/results-E3-E6.md (E6)."));
}

// ---------- 05 / you vs my AI: the hidden word ----------
// TinyStories' tokens, joined for reading only (the computation uses the tokens): "it ' s" -> "it's", "home ." -> "home."
const tidy = (t) => t.replace(/ ' (s|t|ll|re|ve|d|m)\b/g, "'$1").replace(/ ([.,!?;:])/g, "$1").replace(/" (.*?) "/g, "“$1”");
const CHALLENGES = [["running", "Challenge 1"], ["important", "Challenge 2"], ["puppy", "Bonus: a slow one"]];
let readoutP = null;
let batP = null;
const batData = () => (batP ??= fetch(here("bat.json")).then((r) => r.json()));
function gamePanel(opts = {}) {
  const cinema = !!opts.cinema;
  const state = { word: "running", k: 1, revealed: false, guess: "", guessAt: 0, uses: "never", usesShown: false };
  const stage = el("div", { class: "fr-game" });
  let G = null, rows = null, index = null, vocab = null, W = null;
  // the made-up word in gold, whatever punctuation tidy() has joined to it ("wug." -> <wug>.)
  const mark = (text) => tidy(text).split(" ").map((w, i) => [i ? " " : "", w.startsWith(G.new) ? [el("strong", { class: "fr-wug" }, "wug"), w.slice(G.new.length)] : w]).flat(2);
  const same = (a, b) => a.trim().toLowerCase() === b;

  function update() {
    if (!G) return;
    const c = G.challenges.find((x) => x.word === state.word);
    const shown = c.sentences.slice(0, state.k);
    const top = guesses(foldIn(shown, G, index), rows, G.common, vocab, 3);
    const first = c.python.findIndex((s) => s.top[0][0] === c.word) + 1;
    const aiRight = top[0][0] === c.word;
    const you = el("input", { class: "fr-text fr-your", "aria-label": "your guess", placeholder: "type your guess", value: state.guess,
      oninput: (e) => { state.guess = e.target.value; state.guessAt = state.guess ? state.k : 0; youAt.textContent = state.guessAt ? `at clue ${state.guessAt}` : ""; } });
    const youAt = el("p", { class: "fr-hint" }, state.guessAt ? `at clue ${state.guessAt}` : "");
    const clues = cinema
      ? el("div", { class: "fr-clue-now" }, el("p", { class: "fr-label" }, `CLUE ${state.k} OF ${c.sentences.length}`), el("p", { class: "fr-clue-text" }, mark(shown[shown.length - 1])))
      : el("ol", { class: "fr-clues" }, shown.map((t, i) => el("li", { class: i === shown.length - 1 ? "new" : "" }, mark(t))));
    const youRight = state.revealed && state.guess && same(state.guess, c.word);
    const take = cinema && state.revealed;   // cinema: the reveal takes the stage
    const usesNext = c.word === "important";
    stage.replaceChildren(...[
      take ? null : el("p", { class: "fr-game-title" }, "What's the hidden word?"),
      take ? null : clues,
      take ? null : el("div", { class: "fr-versus" },
        el("div", { class: "fr-you" + (youRight ? " right" : "") }, el("p", { class: "fr-label" }, "YOUR GUESS"), you, youAt),
        el("div", { class: "fr-ai" + (state.revealed ? (aiRight ? " right" : " wrong") : "") },
          el("p", { class: "fr-label" }, `MY AI'S GUESS · ${shown.length} SENTENCE${shown.length > 1 ? "S" : ""}`),
          el("p", { class: "fr-ai-word" }, top[0][0]), el("p", { class: "fr-hint" }, `then ${top[1][0]}, ${top[2][0]}`))),
      take ? null : el("div", { class: "fr-row" },
        el("button", { type: "button", class: "fr-button", disabled: state.k >= c.sentences.length, onclick: () => { state.k += 1; update(); } }, "Next clue →"),
        el("button", { type: "button", class: "fr-button fr-primary", disabled: state.revealed, onclick: () => { state.revealed = true; update(); } }, "Reveal"),
        el("button", { type: "button", class: "fr-button fr-quiet", onclick: () => { Object.assign(state, { k: 1, revealed: false, guess: "", guessAt: 0, uses: "never", usesShown: false }); update(); } }, "Start again")),
      state.revealed && !(take && state.usesShown) ? el("div", { class: "fr-answer" }, el("p", { class: "fr-label" }, "THE HIDDEN WORD"), el("p", { class: "fr-answer-word" }, c.word),
        el("p", {}, `My AI's first guess is right from sentence ${first}.`, state.guessAt ? ` You guessed “${state.guess}” at clue ${state.guessAt}.` : "")) : null,
      take ? el("div", { class: "fr-row" },
        usesNext && !state.usesShown ? el("button", { type: "button", class: "fr-button fr-primary", onclick: () => { state.usesShown = true; update(); } }, "Can it use it? →") : null,
        el("button", { type: "button", class: "fr-button fr-quiet", onclick: () => { Object.assign(state, { k: 1, revealed: false, guess: "", guessAt: 0, uses: "never", usesShown: false }); update(); } }, "Start again")) : null,
      state.revealed && usesNext && (!cinema || state.usesShown) ? usesBox(c) : null,
      cinema ? null : el("details", { class: "fr-note" }, el("summary", {}, "How it works, and how often it gets it"),
        el("p", {}, "No neural network. Each guess is the common word whose vector is closest to one counted from these sentences: panel 01's count, weight and squeeze, against Q-LM FR's own 100,000 training sentences. Computed live in your browser; tests/verify.mjs checks it against Python after every sentence."),
        el("p", {}, `The sentences are E7's registered draw 0 (experiments/protocol-E7.md). These three words were picked after E7's frozen run, for the screen. Over 20 random draws, ${c.word} is the first guess after 8 sentences in ${c.rank1_of_20[8]} of 20, after 16 in ${c.rank1_of_20[16]}, after 64 in ${c.rank1_of_20[64]}. Over E7's eight registered words, 7 had a median rank in the top ten after 16 sentences; john never came first.`))].filter(Boolean));
  }
  function usesBox(c) {
    const u = G.uses;
    const taughtK = c.sentences.length;
    const live = state.uses === "taught" ? predictWith(foldIn(c.sentences.slice(0, taughtK), G, index), u, W, 3) : null;
    const shown = state.uses === "never" ? u.untaught : state.uses === "taught" ? live : u.real;
    const kind = state.uses === "taught" ? LIVE : RECORDED;
    return el("div", { class: "fr-uses" },
      el("p", { class: "fr-game-title" }, "Can it use the new word?"),
      el("p", { class: "fr-clue-text" }, "“", mark(u.frame), " …”"),
      choice([["never", "Never taught"], ["taught", `Taught, ${taughtK} sentences`], ["real", "The real word"]], state.uses, (v) => { state.uses = v; update(); }),
      el("div", { class: "fr-predict" }, el("p", { class: "fr-label" }, "WHAT COMES NEXT"), el("p", { class: "fr-ai-word" + (state.uses !== "never" && shown[0][0] === u.real[0][0] ? " fr-match" : "") }, shown[0][0]),
        el("p", { class: "fr-hint" }, `${shown[0][1].toFixed(1)}% · then ${shown[1][0]} ${shown[1][1].toFixed(1)}%, ${shown[2][0]} ${shown[2][1].toFixed(1)}%`)),
      badge(kind),
      cinema ? null : el("p", { class: "fr-note" }, "Q-LM FR's whole next-word prediction. Taught: only the made-up word's vector changes (its address and role stay the unknown word's); computed in your browser from FR's readout, which is linear in that vector. Never taught and the real word: recorded from the engine (experiments/e7/predict.py). A selected example: over 60 sentences, teaching from 6 sentences fixes the top word in 27."));
  }
  Promise.all([game(), embeds(), data()]).then(async ([g, r, d]) => {
    G = g; rows = r; vocab = d.vocab; index = new Map(d.vocab.map((w, i) => [w, i]));
    W = new Float32Array(await (readoutP ??= fetch(here(g.uses.file)).then((x) => x.arrayBuffer())));
    update();
  });
  const keys = (e) => { if (e.target.tagName !== "INPUT" && (e.key === "ArrowRight" || e.key === " ")) { e.preventDefault(); const c = G?.challenges.find((x) => x.word === state.word); if (c && state.k < c.sentences.length) { state.k += 1; update(); } } };
  return el("section", { class: "fr-panel" + (cinema ? " fr-cinema" : ""), "data-panel": "game", tabindex: "0", onkeydown: keys },
    el("p", { class: "fr-label" }, "05 / YOU vs MY AI"), cinema ? null : badge(LIVE),
    cinema ? el("p", { class: "fr-cinema-strap" }, "NO NEURAL NETWORKS. Just counting.") :
      el("p", { class: "fr-lede" }, "I've hidden a word in some children's stories and replaced it with a made-up one. Neither you nor my AI knows what it is. One sentence at a time: who works it out first?"),
    choice(CHALLENGES.map(([w, l]) => [w, l]), state.word, (w) => { Object.assign(state, { word: w, k: 1, revealed: false, guess: "", guessAt: 0, uses: "never", usesShown: false }); update(); }),
    stage);
}

// ---------- 00 / words as numbers ----------
function numbersPanel() {
  const state = { view: "ids", words: ["cat", "dog", "car"] };
  const out = el("div");
  const inputs = state.words.map((w, j) => el("input", { class: "fr-text fr-short", value: w, "aria-label": `word ${j + 1}`,
    onchange: (e) => { state.words[j] = e.target.value.trim().toLowerCase(); update(); } }));
  const grid = (words, f, fmt) => el("table", { class: "fr-grid" },
    el("tr", {}, el("th", {}), words.map((w) => el("th", {}, w))),
    words.map((a, i) => el("tr", {}, el("th", {}, a), words.map((b, j) => {
      const x = f(i, j);
      return el("td", { class: i === j ? "same" : "", style: i === j ? "" : `background:color-mix(in srgb, var(--fr-find) ${Math.round(Math.max(0, Math.min(1, x)) * 45)}%, var(--fr-card))` }, fmt(x));
    }))));
  async function update() {
    const [d, rows] = await Promise.all([data(), embeds()]);
    const ids = state.words.map((w) => d.vocab.indexOf(w));
    const missing = state.words.filter((w, j) => ids[j] < 0);
    if (missing.length) { out.replaceChildren(el("p", { class: "fr-problem" }, `Not in the model's ${d.vocab.length.toLocaleString()}-word vocabulary: ${missing.join(", ")}.`)); return; }
    const W = state.words;
    if (state.view === "ids") {
      const far = (i, j) => Math.abs(ids[i] - ids[j]);
      const m = Math.max(...W.flatMap((_, i) => W.map((_, j) => far(i, j)))) || 1;
      const closest = W.map((_, j) => j).filter((j) => j !== 0).sort((a, b) => far(0, a) - far(0, b))[0];
      out.replaceChildren(
        el("div", { class: "fr-ids" }, W.map((w, j) => el("div", {}, el("p", { class: "fr-label" }, w), el("p", { class: "fr-ai-word" }, String(ids[j]))))),
        el("p", { class: "fr-label" }, "HOW FAR APART ARE THE NUMBERS?"), grid(W, (i, j) => 1 - far(i, j) / m, (x) => ""),
        el("p", { class: "fr-hint" }, W.map((a, i) => W.slice(i + 1).map((b, k) => `${a}–${b}: ${far(i, i + 1 + k)}`)).flat().join(" · ")),
        el("p", { class: "fr-lede" }, `Each word's number in my model's vocabulary, which is in alphabetical order. By these numbers, ${W[closest]} is the closest word to ${W[0]}. The numbers say which word it is, and nothing about it.`));
    } else if (state.view === "onehot") {
      out.replaceChildren(
        el("div", { class: "fr-ids" }, W.map((w, j) => el("div", {}, el("p", { class: "fr-label" }, w),
          el("p", { class: "fr-hint" }, `${d.vocab.length.toLocaleString()} slots: a 1 in slot ${ids[j]}, 0 everywhere else`)))),
        el("p", { class: "fr-label" }, "SIMILARITY"), grid(W, (i, j) => (i === j ? 1 : 0), (x) => x.toFixed(3)),
        el("p", { class: "fr-lede" }, "One slot per word. Now every word is a list of numbers, but no two different words share a slot, so every pair has a similarity of zero. Cat is as different from dog as it is from car."));
    } else {
      out.replaceChildren(
        el("div", { class: "fr-ids" }, W.map((w, j) => el("div", {}, el("p", { class: "fr-label" }, w), strip(rows[ids[j]])))),
        el("p", { class: "fr-label" }, "SIMILARITY"), grid(W, (i, j) => cosine(rows[ids[i]], rows[ids[j]]), f3),
        el("p", { class: "fr-lede" }, "64 numbers per word, learned from the company each word keeps. Words used in similar places point in similar directions, so now the numbers say something about the word."));
    }
  }
  data().then(update);
  return el("section", { class: "fr-panel", "data-panel": "numbers" },
    el("p", { class: "fr-label" }, "00 / WORDS AS NUMBERS"), badge(LIVE),
    el("p", { class: "fr-lede" }, "A model doesn't see words; it sees numbers. Three ways to choose them, for the same three words. Change the words if you like."),
    el("div", { class: "fr-row" }, inputs),
    choice([["ids", "1 / A number each"], ["onehot", "2 / A slot each"], ["embed", "3 / An embedding"]], state.view, (v) => { state.view = v; update(); }),
    out,
    el("p", { class: "fr-note" }, "Measured: the numbers are Q-LM FR's vocabulary positions and its word vectors (fr-embed.f32); similarity is cosine (1: pointing the same way; 0: not lined up at all), computed in your browser."));
}

// ---------- 06 / the same word, in context ----------
const BAT_SENTENCES = ["into the cave flew the bat", "lily hit the ball with the bat"];
function batPanel() {
  const state = { text: BAT_SENTENCES[0] };
  const out = el("div");
  const input = el("input", { class: "fr-text fr-wide", value: state.text, "aria-label": "a sentence ending in bat",
    onkeydown: (e) => { if (e.key === "Enter") { state.text = e.target.value.trim().toLowerCase(); update(); } } });
  async function update() {
    const B = await batData();
    const index = new Map(B.words.map((w, i) => [w, i]));
    const words = state.text.split(/\s+/).filter(Boolean);
    const i = words.lastIndexOf("bat");
    const unknown = [...new Set(words.slice(0, Math.max(i, 0)).filter((w) => !index.has(w)))];
    if (i < 0) { out.replaceChildren(el("p", { class: "fr-problem" }, "Put “bat” in the sentence: it reads the words before the last bat.")); return; }
    const r = inContext(words, i, B.vectors, index);
    if (!r.before.length) { out.replaceChildren(el("p", { class: "fr-problem" }, "No words before bat that the twelve sentences know, so there's nothing to read.")); return; }
    const v = B.vectors[index.get("bat")], bird = B.vectors[index.get("bird")], stick = B.vectors[index.get("stick")];
    const now = { bird: cos(r.rep, bird), stick: cos(r.rep, stick) }, alone = { bird: cos(v, bird), stick: cos(v, stick) };
    const win = now.bird >= now.stick ? "bird" : "stick";
    out.replaceChildren(
      el("p", { class: "fr-clue-text" }, words.map((w, j) => [j ? " " : "", j === i ? el("strong", { class: "fr-wug" }, w) : j < i ? w : el("span", { class: "fr-mute" }, w)]).flat()),
      el("p", { class: "fr-label" }, "WHAT ATTENTION READS: THE WORDS BEFORE BAT"),
      bars(r.before.map((w, j) => [w, r.weights[j]]), { fmt: pct }),
      el("div", { class: "fr-three" },
        el("div", {}, el("p", { class: "fr-label" }, "BAT ALONE (ITS EMBEDDING)"), bars([["bird", alone.bird], ["stick", alone.stick]])),
        el("div", {}, el("p", { class: "fr-label" }, "BAT + WHAT IT READ"), bars([["bird", now.bird], ["stick", now.stick]])),
        el("div", { class: "fr-ai right" }, el("p", { class: "fr-label" }, "THIS BAT IS MORE LIKE"), el("p", { class: "fr-ai-word" }, win))),
      ...(unknown.length ? [el("p", { class: "fr-hint" }, `Skipped (not in the twelve sentences): ${unknown.join(", ")}.`)] : []));
  }
  const section = el("section", { class: "fr-panel", "data-panel": "bat" },
    el("p", { class: "fr-label" }, "06 / THE SAME WORD, IN CONTEXT"), badge(LIVE),
    el("p", { class: "fr-lede" }, "Bat has one embedding, built from twelve short sentences, and alone it sits with the flying bat. Add what attention reads from the words before it, and the sentence decides. Pick a sentence, or write one ending in bat."),
    choice(BAT_SENTENCES.map((t) => [t, t]), state.text, (t) => { state.text = t; input.value = t; update(); }),
    el("div", { class: "fr-row" }, input), out,
    el("p", { class: "fr-note" }, "Computed in your browser, from video/embeddings_by_hand.py's embeddings (3 numbers per word, bat.json) and episode one's attention: the word's own numbers are the query, and the words before it are the keys and the values. Like a language model reading left to right, it can't see ahead. Simplified: a transformer learns separate queries, keys and values, and its attention also looks at the word itself."));
  batData().then(update);
  return section;
}

const PANELS = { numbers: numbersPanel, company: companyPanel, learned: learnedPanel, play: playPanel, identity: identityPanel, bat: batPanel, game: gamePanel };

export function mountStudy(host, { panels, theme = "auto", cinema = false } = {}) {
  const chosen = (panels ?? Object.keys(PANELS)).filter((p) => PANELS[p]);
  const root = el("div", { class: "fr" + (theme === "light" ? " fr-light" : "") }, chosen.map((p) => PANELS[p]({ cinema })));
  host.replaceChildren(root);
  return { destroy: () => host.replaceChildren() };
}
