// Runs findread off the main thread.
//
// Messages in:  { id, wasmUrl, request, checkpoint? }   request: a JSON object, e.g. { cmd: "qlm", text, value }
//               checkpoint: { url, files: [{ path, bytes, sha256 }] } for the learned block's
//               requests (explain, generate, score, inspect): its files are fetched once, checked
//               against their sha256, kept, and given to the program as the read-only directory /ckpt.
// Messages out: { id, answer } or { id, error }, and { id, progress: { loaded, total } } while
//               the checkpoint downloads

import { run } from "./wasi.js";

let module = null;
const checkpoints = new Map();
const decoder = new TextDecoder();

// Every file of a checkpoint, as bytes by path; progress(loaded) as they arrive.
function fetchCheckpoint({ url, files }, progress) {
  if (!checkpoints.has(url)) {
    const loaded = new Map();
    const one = async ({ path, sha256 }) => {
      const r = await fetch(new URL(path, url));
      if (!r.ok) throw new Error(`${path}: ${r.status} ${r.statusText}`);
      const parts = [];
      let n = 0;
      for (const reader = r.body.getReader(); ;) {
        const { done, value } = await reader.read();
        if (done) break;
        parts.push(value);
        n += value.length;
        loaded.set(path, n);
        progress([...loaded.values()].reduce((a, b) => a + b, 0));
      }
      const bytes = new Uint8Array(n);
      let at = 0;
      for (const p of parts) { bytes.set(p, at); at += p.length; }
      const hex = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
      if (hex !== sha256) throw new Error(`${path} is not the checkpoint's file (its sha256 differs from learned.json)`);
      return [path, bytes];
    };
    const p = Promise.all(files.map(one)).then(Object.fromEntries);
    p.catch(() => checkpoints.delete(url)); // a failed download can be tried again
    checkpoints.set(url, p);
  }
  return checkpoints.get(url);
}

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = async (event) => {
    const { id, wasmUrl, request, checkpoint } = event.data;
    try {
      module ??= await WebAssembly.compileStreaming(fetch(wasmUrl));
      const total = checkpoint ? checkpoint.files.reduce((a, f) => a + f.bytes, 0) : 0;
      const files = checkpoint ? await fetchCheckpoint(checkpoint, (loaded) => self.postMessage({ id, progress: { loaded, total } })) : null;
      const out = [];
      run(module, files ? ["/ckpt"] : [], new TextEncoder().encode(JSON.stringify(request)),
        (fd, bytes) => { if (fd === 1) out.push(decoder.decode(bytes, { stream: true })); }, files ? { "/ckpt": files } : {});
      self.postMessage({ id, answer: JSON.parse(out.join("")) });
    } catch (error) {
      self.postMessage({ id, error: String(error && error.message ? error.message : error) });
    }
  };
}
