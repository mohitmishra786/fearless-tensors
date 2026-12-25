// The page without a browser. Usage:
//   node tell.mjs FOLDER plain.wasm|simd.wasm COUNT [PROMPT...]
// Writes one line for each prompt, with COUNT pieces of its story.
import { readFile } from "node:fs/promises";
import { open, tell } from "./page/story.mjs";

const [folder, wasm, count, ...prompts] = process.argv.slice(2);
const get = async (name) => new Uint8Array(await readFile(`${folder}/${name}`));
const names = [wasm, "stories15M.bin", "tokenizer.bin"];
const lib = await open(...(await Promise.all(names.map(get))));
for (const prompt of prompts) {
  let text = "";
  let left = Number(count);
  for (const piece of tell(lib, prompt)) {
    text += piece;
    if (left-- === 0) break;
  }
  console.log(text.replaceAll("\n", " "));
}
