// Checks the study page's arithmetic (web/compute.js) against the Python references in web/data.json.
import { readFileSync } from "node:fs";
import { wordVectors, nearest, embedRows, cosine, symmetricEigen, foldIn, guesses, predictWith, inContext, cos } from "../web/compute.js";

const web = new URL("../web/", import.meta.url);
const data = JSON.parse(readFileSync(new URL("data.json", web), "utf8"));
let failures = 0;
const check = (ok, msg) => { console.log(`${ok ? "ok  " : "FAIL"} ${msg}`); if (!ok) failures++; };
const close = (a, b, tol) => Math.abs(a - b) <= tol;

// Jacobi against a known decomposition
{
  const { values } = symmetricEigen([[2, 1], [1, 2]]);
  check(values.map((x) => +x.toFixed(9)).sort().join() === "1,3", "eigenvalues of [[2,1],[1,2]] are 1 and 3");
}

// Panel 01: the toy recipe gives Python's similarities for every word (names may differ only within ties)
{
  const t = wordVectors(data.toy.corpus, { window: data.toy.window, dims: data.toy.dims });
  let worst = 0, mismatched = [];
  for (const [w, ref] of Object.entries(data.toy.reference)) {
    const got = nearest(t.vectors, t.words, t.words.indexOf(w), ref.length);
    ref.forEach(([name, s], i) => {
      worst = Math.max(worst, Math.abs(got[i][1] - s));
      const tied = ref.filter(([, s2]) => Math.abs(s2 - s) < 1e-3).map(([n]) => n);
      if (got[i][0] !== name && !tied.includes(got[i][0])) mismatched.push(`${w}: ${got[i][0]} vs ${name}`);
    });
  }
  check(worst < 1e-3 && !mismatched.length, `toy nearest words match Python (max |diff| ${worst.toExponential(1)}) ${mismatched.join("; ")}`);
}

// Panel 01's on-camera moment (video part 3): a made-up word takes on the company it keeps
{
  const near = (extra) => { const t = wordVectors([...data.toy.corpus, extra], { window: 2, dims: 3 });
    return nearest(t.vectors, t.words, t.words.indexOf("wug"), 3).map(([w]) => w); };
  const a = near("the wug chased the ball"), b = near("wug ran to the park");
  check(new Set(a.slice(0, 2)).has("dog") && new Set(a.slice(0, 2)).has("cat"), `"the wug chased the ball": wug → ${a.join(", ")}`);
  check(b[0] === "park" && b.slice(1).includes("lily") && b.slice(1).includes("tom"), `"wug ran to the park": wug → ${b.join(", ")}`);
}

// Panel 01's count → weight → squeeze (video part 3.1): "the" is cat's commonest neighbour and its weakest weight
{
  const t = wordVectors(data.toy.corpus, { window: 2, dims: 3 }), i = t.words.indexOf("cat");
  const seen = t.words.map((w, j) => [w, t.counts[i][j], t.ppmi[i][j]]).filter(([, c]) => c > 0);
  const topCount = [...seen].sort((a, b) => b[1] - a[1])[0], lowWeight = [...seen].sort((a, b) => a[2] - b[2])[0];
  check(topCount[0] === "the" && topCount[1] === 3 && lowWeight[0] === "the" && Math.abs(lowWeight[2] - 0.56) < 0.01,
    `cat: count the ×${topCount[1]} (most), weight the ${lowWeight[2].toFixed(2)} (least); others ${seen.filter(r => r[0] !== "the").map(r => r[0] + " " + r[2].toFixed(2)).join(", ")}`);
}

// Panel 02: FR's word vectors from the binary file give Python's neighbours
{
  const buf = readFileSync(new URL(data.embed.file, web));
  const rows = embedRows(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), data.embed.rows, data.embed.dims);
  for (const [w, ref] of Object.entries(data.embed.reference)) {
    const got = nearest(rows, data.vocab, data.vocab.indexOf(w), 5);
    const ok = ref.every(([n, s], i) => got[i][0] === n && close(got[i][1], s, 1e-4));
    check(ok, `FR neighbours of ${w}: ${got.map(([n, s]) => `${n} ${s.toFixed(3)}`).join(", ")}`);
  }
}

// Panel 03: role similarities recomputed from the exported role vectors
for (const j of data.jobs) {
  const r = (k) => j.sentences[k].role;
  const ab = cosine(r("A"), r("B")), ac = cosine(r("A"), r("C"));
  check(close(ab, j.role_cos.AB, 1e-5) && close(ac, j.role_cos.AC, 1e-5), `${j.word}: role A·B ${ab.toFixed(3)}, A·C ${ac.toFixed(3)}`);
}

// Panel 04: the summary agrees with the per-name rows
{
  const n = data.identity.names;
  const s = data.identity.summary;
  check(n.filter((x) => x.own_rank === 1).length === s.own_top && n.filter((x) => x.whole_rank === 1).length === s.whole_top,
    `identity: own part top for ${s.own_top}/54, whole vector top for ${s.whole_top}/54`);
}

// Panel 05 (YOU vs MY AI): the browser's fold-in gives Python's guesses after every sentence (E7, draw 0)
{
  const game = JSON.parse(readFileSync(new URL("game.json", web), "utf8"));
  const buf = readFileSync(new URL(data.embed.file, web));
  const rows = embedRows(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), data.embed.rows, data.embed.dims);
  const index = new Map(data.vocab.map((w, i) => [w, i]));
  for (const c of game.challenges) {
    let worst = 0, wrong = [];
    c.python.forEach((step, k) => {
      const got = guesses(foldIn(c.sentences.slice(0, k + 1), game, index), rows, game.common, data.vocab, 3);
      got.forEach(([w, x], j) => { worst = Math.max(worst, Math.abs(x - step.top[j][1])); if (w !== step.top[j][0]) wrong.push(`${k + 1}:${w}≠${step.top[j][0]}`); });
    });
    const first = c.python.findIndex((s) => s.top[0][0] === c.word) + 1;
    check(!wrong.length && worst < 1e-5, `game ${c.word}: ${c.python.length} sentences, guesses match Python (max |diff| ${worst.toExponential(1)}), right from sentence ${first} ${wrong.slice(0, 3).join(" ")}`);
  }
  {
    const u = game.uses, b = readFileSync(new URL(u.file, web));
    const W = new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
    const c = game.challenges.find((x) => x.word === "important");
    let worst = 0, wrong = [];
    for (let k = 1; k <= 6; k++) {
      const got = predictWith(foldIn(c.sentences.slice(0, k), game, index), u, W, 3), ref = u.python[String(k)];
      got.forEach(([w, p], j) => { worst = Math.max(worst, Math.abs(p - ref[j][1])); if (w !== ref[j][0]) wrong.push(`${k}:${w}≠${ref[j][0]}`); });
    }
    check(!wrong.length && worst < 0.01, `game uses: the browser's next-word prediction matches the engine, 1–6 sentences (max |diff| ${worst.toFixed(4)} points) ${wrong.join(" ")}`);
  }
}

// Panel 06 (bat): the browser's in_context gives Python's answers (video/embeddings_by_hand.py)
{
  const B = JSON.parse(readFileSync(new URL("bat.json", web), "utf8"));
  const index = new Map(B.words.map((w, i) => [w, i]));
  let worst = 0, wrong = [];
  for (const [sentence, [win, sims]] of Object.entries(B.python)) {
    const words = sentence.split(" "), r = inContext(words, words.lastIndexOf("bat"), B.vectors, index);
    const got = { bird: cos(r.rep, B.vectors[index.get("bird")]), stick: cos(r.rep, B.vectors[index.get("stick")]) };
    for (const w of ["bird", "stick"]) worst = Math.max(worst, Math.abs(got[w] - sims[w]));
    if ((got.bird >= got.stick ? "bird" : "stick") !== win) wrong.push(sentence);
  }
  check(!wrong.length && worst < 0.006, `bat: the browser's in_context matches Python (bird flew: bird; hit the ball: stick; max |diff| ${worst.toFixed(3)}, Python rounds to 2 places) ${wrong.join("; ")}`);
}
// Panel 00 (numbers): FR's vocabulary positions and the measured cosines for cat, dog, car
{
  const buf = readFileSync(new URL(data.embed.file, web));
  const rows = embedRows(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), data.embed.rows, data.embed.dims);
  const i = (w) => data.vocab.indexOf(w);
  const c = (a, b) => cosine(rows[i(a)], rows[i(b)]);
  check([i("cat"), i("dog"), i("car")].join() === "1102,2037,1049" && Math.abs(c("cat", "dog") - 0.954) < 5e-4 && Math.abs(c("cat", "car") - 0.529) < 5e-4 && Math.abs(c("dog", "car") - 0.582) < 5e-4,
    `numbers: ids cat 1102, dog 2037, car 1049; cosines cat·dog ${c("cat", "dog").toFixed(3)}, cat·car ${c("cat", "car").toFixed(3)}, dog·car ${c("dog", "car").toFixed(3)}`);
}

if (failures) { console.error(`${failures} check(s) failed`); process.exit(1); }
