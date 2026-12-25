"""The model in WebAssembly has to write what the native program writes."""
import pathlib
import subprocess
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
PROMPTS = ("Once upon a time", "Zo\u00eb had a red \u65e5", "")
COUNT = "60"


def run(*args):
    done = subprocess.run(args, cwd=ROOT, check=True, stdout=subprocess.PIPE)
    return done.stdout.decode()


run("sh", "code/chA/build.sh")
run("cargo", "build", "-q", "--release", "-p", "ch16", "--bin", "write")
native = [run("target/release/write", p, COUNT).rstrip("\n").replace("\n", " ") for p in PROMPTS]
for wasm in ("simd.wasm", "plain.wasm"):
    lines = run("node", "code/chA/tell.mjs", "target/page", wasm, COUNT, *PROMPTS).splitlines()
    if lines != native:
        sys.exit(f"{wasm} writes\n{lines}\nand the native program\n{native}")
    print(f"{wasm}: the same {len(lines)} stories as the native program")
print()
print(textwrap.fill(native[0], 72))
