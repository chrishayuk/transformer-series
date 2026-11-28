// Runs findread off the main thread.
//
// Messages in:  { id, wasmUrl, request }   request: a JSON object, e.g. { cmd: "qlm", text, value }
// Messages out: { id, answer } or { id, error }

import { run } from "./wasi.js";

let module = null;
const decoder = new TextDecoder();

if (typeof WorkerGlobalScope !== "undefined" && self instanceof WorkerGlobalScope) {
  self.onmessage = async (event) => {
    const { id, wasmUrl, request } = event.data;
    try {
      module ??= await WebAssembly.compileStreaming(fetch(wasmUrl));
      const out = [];
      run(module, [], new TextEncoder().encode(JSON.stringify(request)), (fd, bytes) => { if (fd === 1) out.push(decoder.decode(bytes, { stream: true })); });
      self.postMessage({ id, answer: JSON.parse(out.join("")) });
    } catch (error) {
      self.postMessage({ id, error: String(error && error.message ? error.message : error) });
    }
  };
}
