// A minimal WASI (preview 1) host: just enough for a program that takes
// arguments, reads standard input, writes standard output and standard error,
// and reads files from read-only directories held in memory (preopens).
// It works in a browser, a web worker and Node, and needs no other library.

const ERRNO_BADF = 8;
const ERRNO_INVAL = 28;
const ERRNO_ISDIR = 31;
const ERRNO_NOENT = 44;
const ERRNO_NOSYS = 52;
const ERRNO_NOTDIR = 54;
const ERRNO_ROFS = 69;
const FILETYPE_UNKNOWN = 0;
const FILETYPE_CHARACTER_DEVICE = 2;
const FILETYPE_DIRECTORY = 3;
const FILETYPE_REGULAR_FILE = 4;
const OFLAGS_WRITE = 1 | 4 | 8; // create, exclusive, truncate
const RIGHTS_ALL = 0xffffffffffffffffn;

export class Exit extends Error {
  constructor(code) {
    super(`exit ${code}`);
    this.code = code;
  }
}

/**
 * Run a WASI command module to completion.
 *
 * @param {WebAssembly.Module} module  the compiled program
 * @param {string[]} argv              its arguments, without the program name
 * @param {Uint8Array} stdin           everything the program will read
 * @param {(fd: number, bytes: Uint8Array) => void} write  called for output;
 *        fd is 1 for standard output and 2 for standard error
 * @param {{ [dir: string]: { [path: string]: Uint8Array } }} [preopens]  read-only
 *        directories: each maps paths inside it ("arrays/w.npy") to their bytes.
 *        The program sees them under their names ("/ckpt/arrays/w.npy").
 * @returns {number} the exit code
 */
export function run(module, argv, stdin, write, preopens = {}) {
  let memory;
  let position = 0;
  const view = () => new DataView(memory.buffer);
  const bytes = () => new Uint8Array(memory.buffer);
  const args = ["qsys", ...argv].map((arg) => new TextEncoder().encode(arg + "\0"));
  // Open descriptors past standard error: the preopened directories (3, 4, ...), then files.
  const fds = new Map();
  for (const [name, files] of Object.entries(preopens)) fds.set(3 + fds.size, { dir: name, files });
  let nextFd = 3 + fds.size;
  const pathAt = (ptr, len) => new TextDecoder().decode(bytes().slice(ptr, ptr + len));
  // A path inside a directory, with "." and ".." resolved; null if it leaves the directory.
  const resolve = (path) => {
    const parts = [];
    for (const p of path.split("/")) {
      if (p === "" || p === ".") continue;
      if (p === "..") { if (!parts.length) return null; parts.pop(); } else parts.push(p);
    }
    return parts.join("/");
  };
  const isDir = (files, path) => path === "" || Object.keys(files).some((f) => f.startsWith(path + "/"));
  const filestat = (ptr, type, size) => {
    bytes().fill(0, ptr, ptr + 64);
    view().setUint8(ptr + 16, type);
    view().setBigUint64(ptr + 24, 1n, true);
    view().setBigUint64(ptr + 32, BigInt(size), true);
  };

  const wasi = {
    args_sizes_get(countPtr, sizePtr) {
      view().setUint32(countPtr, args.length, true);
      view().setUint32(sizePtr, args.reduce((n, a) => n + a.length, 0), true);
      return 0;
    },
    args_get(argvPtr, bufPtr) {
      for (const arg of args) {
        view().setUint32(argvPtr, bufPtr, true);
        bytes().set(arg, bufPtr);
        argvPtr += 4;
        bufPtr += arg.length;
      }
      return 0;
    },
    environ_sizes_get(countPtr, sizePtr) {
      view().setUint32(countPtr, 0, true);
      view().setUint32(sizePtr, 0, true);
      return 0;
    },
    environ_get() {
      return 0;
    },
    fd_read(fd, iovsPtr, iovsLen, nreadPtr) {
      const file = fds.get(fd);
      if (fd !== 0 && !(file && file.data)) return ERRNO_BADF;
      const source = fd === 0 ? { data: stdin, at: position } : file;
      let total = 0;
      for (let i = 0; i < iovsLen; i++) {
        const ptr = view().getUint32(iovsPtr + i * 8, true);
        const len = view().getUint32(iovsPtr + i * 8 + 4, true);
        const chunk = source.data.subarray(source.at, source.at + len);
        bytes().set(chunk, ptr);
        source.at += chunk.length;
        total += chunk.length;
        if (chunk.length < len) break;
      }
      if (fd === 0) position = source.at;
      view().setUint32(nreadPtr, total, true);
      return 0;
    },
    fd_write(fd, iovsPtr, iovsLen, nwrittenPtr) {
      if (fd !== 1 && fd !== 2) return ERRNO_BADF;
      let total = 0;
      for (let i = 0; i < iovsLen; i++) {
        const ptr = view().getUint32(iovsPtr + i * 8, true);
        const len = view().getUint32(iovsPtr + i * 8 + 4, true);
        if (len > 0) write(fd, bytes().slice(ptr, ptr + len));
        total += len;
      }
      view().setUint32(nwrittenPtr, total, true);
      return 0;
    },
    fd_fdstat_get(fd, statPtr) {
      const file = fds.get(fd);
      if (fd > 2 && !file) return ERRNO_BADF;
      bytes().fill(0, statPtr, statPtr + 24);
      // Standard input here is the whole tape, made ready beforehand, not a
      // keyboard: the program asks, and is told so.
      view().setUint8(statPtr, file ? (file.data ? FILETYPE_REGULAR_FILE : FILETYPE_DIRECTORY) : fd === 0 ? FILETYPE_UNKNOWN : FILETYPE_CHARACTER_DEVICE);
      if (file) {
        view().setBigUint64(statPtr + 8, RIGHTS_ALL, true);
        view().setBigUint64(statPtr + 16, RIGHTS_ALL, true);
      }
      return 0;
    },
    fd_close(fd) {
      const file = fds.get(fd);
      if (file && file.data) fds.delete(fd);
      return 0;
    },
    clock_time_get(id, precision, timePtr) {
      view().setBigUint64(timePtr, BigInt(Date.now()) * 1000000n, true);
      return 0;
    },
    random_get(ptr, len) {
      for (let i = 0; i < len; i++) bytes()[ptr + i] = Math.floor(Math.random() * 256);
      return 0;
    },
    fd_filestat_get(fd, ptr) {
      const file = fds.get(fd);
      if (!file) return ERRNO_BADF;
      filestat(ptr, file.data ? FILETYPE_REGULAR_FILE : FILETYPE_DIRECTORY, file.data ? file.data.length : 0);
      return 0;
    },
    fd_seek(fd, offset, whence, newOffsetPtr) {
      const file = fds.get(fd);
      if (!file || !file.data) return ERRNO_BADF;
      const at = Number(offset) + [0, file.at, file.data.length][whence];
      if (!(at >= 0)) return ERRNO_INVAL;
      file.at = at;
      view().setBigUint64(newOffsetPtr, BigInt(at), true);
      return 0;
    },
    fd_tell(fd, offsetPtr) {
      const file = fds.get(fd);
      if (!file || !file.data) return ERRNO_BADF;
      view().setBigUint64(offsetPtr, BigInt(file.at), true);
      return 0;
    },
    // Only the preopened directories, read-only.
    fd_prestat_get(fd, ptr) {
      const dir = fds.get(fd);
      if (!dir || !dir.dir) return ERRNO_BADF;
      view().setUint8(ptr, 0);
      view().setUint32(ptr + 4, new TextEncoder().encode(dir.dir).length, true);
      return 0;
    },
    fd_prestat_dir_name(fd, ptr, len) {
      const dir = fds.get(fd);
      if (!dir || !dir.dir) return ERRNO_BADF;
      bytes().set(new TextEncoder().encode(dir.dir).subarray(0, len), ptr);
      return 0;
    },
    path_filestat_get(fd, flags, pathPtr, pathLen, ptr) {
      const dir = fds.get(fd);
      if (!dir || !dir.dir) return ERRNO_BADF;
      const path = resolve(pathAt(pathPtr, pathLen));
      if (path !== null && path in dir.files) filestat(ptr, FILETYPE_REGULAR_FILE, dir.files[path].length);
      else if (path !== null && isDir(dir.files, path)) filestat(ptr, FILETYPE_DIRECTORY, 0);
      else return ERRNO_NOENT;
      return 0;
    },
    path_open(fd, dirflags, pathPtr, pathLen, oflags, rightsBase, rightsInheriting, fdflags, fdPtr) {
      const dir = fds.get(fd);
      if (!dir || !dir.dir) return ERRNO_BADF;
      if (oflags & OFLAGS_WRITE) return ERRNO_ROFS;
      const path = resolve(pathAt(pathPtr, pathLen));
      if (path === null) return ERRNO_NOENT;
      if (path in dir.files) {
        if (oflags & 2) return ERRNO_NOTDIR;
        fds.set(nextFd, { data: dir.files[path], at: 0 });
      } else if (isDir(dir.files, path)) {
        return ERRNO_ISDIR; // reading a listing is not supported
      } else {
        return ERRNO_NOENT;
      }
      view().setUint32(fdPtr, nextFd++, true);
      return 0;
    },
    proc_exit(code) {
      throw new Exit(code);
    },
  };

  // Which calls a build imports depends on the toolchain that made it. One
  // this host has no answer for is given a stub that says "not supported".
  for (const { module: from, name } of WebAssembly.Module.imports(module)) {
    if (from === "wasi_snapshot_preview1" && !(name in wasi)) wasi[name] = () => ERRNO_NOSYS;
  }
  const instance = new WebAssembly.Instance(module, { wasi_snapshot_preview1: wasi });
  memory = instance.exports.memory;
  try {
    instance.exports._start();
    return 0;
  } catch (error) {
    if (error instanceof Exit) return error.code;
    throw error;
  }
}
