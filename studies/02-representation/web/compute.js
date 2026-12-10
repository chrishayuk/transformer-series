// The arithmetic the study page does in the browser, in one place so tests/verify.mjs can check it against
// Python (web/data.json's references). No DOM here.

export const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
export const norm = (a) => Math.sqrt(dot(a, a));
export const cosine = (a, b) => dot(a, b) / (norm(a) * norm(b));

// Panel 01, python/embeddings.py in JavaScript: count the company, weight it (PPMI), squeeze it (SVD).
export function wordVectors(corpus, { window = 2, dims = 3 } = {}) {
  const sentences = corpus.map((s) => s.trim().split(/\s+/).filter(Boolean)).filter((s) => s.length);
  const words = [...new Set(sentences.flat())].sort();
  const index = new Map(words.map((w, i) => [w, i]));
  const n = words.length;
  const counts = Array.from({ length: n }, () => new Float64Array(n));
  for (const s of sentences)
    s.forEach((w, i) => {
      for (let j = Math.max(0, i - window); j < Math.min(s.length, i + window + 1); j++)
        if (j !== i) counts[index.get(w)][index.get(s[j])] += 1;
    });
  const rows = counts.map((r) => r.reduce((a, b) => a + b, 0));
  const cols = words.map((_, j) => counts.reduce((a, r) => a + r[j], 0));
  const total = rows.reduce((a, b) => a + b, 0);
  const ppmi = counts.map((r, i) => Array.from(r, (c, j) => (c > 0 ? Math.max(Math.log(c / ((rows[i] * cols[j]) / total)), 0) : 0)));
  // The window is symmetric, so PPMI is symmetric and its SVD comes from its eigen-decomposition:
  // singular values |lambda|, left singular vectors the eigenvectors.
  const { values, vectors } = symmetricEigen(ppmi);
  const order = values.map((v, i) => i).sort((a, b) => Math.abs(values[b]) - Math.abs(values[a]));
  const k = Math.min(dims, n);
  const vecs = words.map((_, i) => order.slice(0, k).map((c) => vectors[i][c] * Math.abs(values[c])));
  return { words, counts, ppmi, vectors: vecs };
}

// Cyclic Jacobi: eigenvalues and eigenvectors (columns) of a small symmetric matrix.
export function symmetricEigen(m) {
  const n = m.length;
  const a = m.map((r) => Float64Array.from(r));
  const v = Array.from({ length: n }, (_, i) => Float64Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)));
  for (let sweep = 0; sweep < 100; sweep++) {
    let off = 0;
    for (let p = 0; p < n; p++) for (let q = p + 1; q < n; q++) off += a[p][q] * a[p][q];
    if (off < 1e-22) break;
    for (let p = 0; p < n; p++)
      for (let q = p + 1; q < n; q++) {
        if (Math.abs(a[p][q]) < 1e-300) continue;
        const theta = (a[q][q] - a[p][p]) / (2 * a[p][q]);
        const t = Math.sign(theta || 1) / (Math.abs(theta) + Math.sqrt(theta * theta + 1));
        const c = 1 / Math.sqrt(t * t + 1), s = t * c;
        for (let k = 0; k < n; k++) {
          const akp = a[k][p], akq = a[k][q];
          a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq;
        }
        for (let k = 0; k < n; k++) {
          const apk = a[p][k], aqk = a[q][k];
          a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk;
        }
        for (let k = 0; k < n; k++) {
          const vkp = v[k][p], vkq = v[k][q];
          v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq;
        }
      }
  }
  return { values: a.map((r, i) => r[i]), vectors: v };
}

// The n nearest rows to one row, by cosine; rows of zero length are skipped.
export function nearest(rows, labels, i, n = 5) {
  const target = rows[i];
  const t = norm(target);
  const out = [];
  for (let j = 0; j < rows.length; j++) {
    if (j === i) continue;
    const r = norm(rows[j]);
    if (r === 0 || t === 0) continue;
    out.push([labels[j], dot(rows[j], target) / (r * t)]);
  }
  return out.sort((a, b) => b[1] - a[1]).slice(0, n);
}

// FR's word vectors from fr-embed.f32 (little-endian float32, vocabulary order) as row views.
export function embedRows(buffer, rows, dims) {
  const f = new Float32Array(buffer);
  if (f.length !== rows * dims) throw new Error(`fr-embed.f32 has ${f.length} numbers, expected ${rows * dims}`);
  return Array.from({ length: rows }, (_, i) => f.subarray(i * dims, (i + 1) * dims));
}
