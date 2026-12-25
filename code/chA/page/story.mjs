// The library in a page or in Node. Nothing here knows about tensors.

// ANCHOR: start
/** Start the library with the bytes of the three files. */
export async function open(wasm, weights, words) {
  const { instance } = await WebAssembly.instantiate(wasm);
  const lib = instance.exports;
  give(lib, 0, weights);
  give(lib, 1, words);
  take(lib, lib.page_open());
  return lib;
}

/** Copy bytes into the memory of the library. */
function give(lib, which, bytes) {
  const at = lib.page_input(which, bytes.length);
  // The memory may have grown, so ask for it after the call.
  new Uint8Array(lib.memory.buffer, at, bytes.length).set(bytes);
}

/** Copy the last answer. Less than zero means an error. */
function take(lib, size) {
  const at = lib.page_output();
  const bytes = new Uint8Array(lib.memory.buffer, at, Math.abs(size));
  if (size < 0) throw new Error(new TextDecoder().decode(bytes));
  return bytes.slice();
}
// ANCHOR_END: start

// ANCHOR: tell
/** The story, one piece at a time */
export function* tell(lib, prompt) {
  give(lib, 2, new TextEncoder().encode(prompt));
  const letters = new TextDecoder(); // keeps half letters for later
  let bytes = take(lib, lib.page_start());
  do {
    yield letters.decode(bytes, { stream: true });
    bytes = take(lib, lib.page_next());
  } while (bytes.length > 0);
}
// ANCHOR_END: tell

// ANCHOR: choose
/** A tiny module with two instructions of simd128 */
const SIMD = new Uint8Array([
  0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0,
  10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
]);

/** The file that this browser can run */
export const file = () =>
  WebAssembly.validate(SIMD) ? "simd.wasm" : "plain.wasm";
// ANCHOR_END: choose
