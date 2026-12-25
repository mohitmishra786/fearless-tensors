// Tokens per second for 100 tokens after an empty prompt, five times.
// Usage: node bench.mjs FOLDER
import { readFile } from "node:fs/promises";
import { open, tell } from "./page/story.mjs";

const folder = process.argv[2];
const get = async (name) => new Uint8Array(await readFile(`${folder}/${name}`));
console.log("version,sample,tokens_per_s");
for (const version of ["simd", "plain"]) {
  const names = [`${version}.wasm`, "stories15M.bin", "tokenizer.bin"];
  const lib = await open(...(await Promise.all(names.map(get))));
  for (let sample = 0; sample <= 5; sample++) {
    const story = tell(lib, "");
    story.next(); // the prompt, which is empty
    const start = performance.now();
    for (let n = 0; n < 100; n++) story.next();
    const speed = 100_000 / (performance.now() - start);
    // The first sample is slower: Node still compiles.
    if (sample > 0) console.log(`${version},${sample},${speed.toFixed(1)}`);
  }
}
