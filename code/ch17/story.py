"""A story from Rust, in Python. Usage: python3 story.py [PROMPT]"""
import os
import pathlib
import subprocess
import sys
import textwrap

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
subprocess.run(["cargo", "build", "-q", "--release", "-p", "fearless"],
               cwd=ROOT, check=True)

models = pathlib.Path(
    os.environ.get("FEARLESS_MODELS", ROOT / "models"))

# ANCHOR: main
import fearless

lib = fearless.load(ROOT / "target/release")
weights = (models / "stories15M.bin").read_bytes()
words = (models / "tokenizer.bin").read_bytes()

with fearless.Model(lib, weights, words) as model:
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The little robot"
    print(textwrap.fill(model.write(prompt, 60), 72))
    try:
        model.write("no " * 300, 60)
    except ValueError as error:
        print("error:", error)

try:
    fearless.Model(lib, weights[:-1], words)
except ValueError as error:
    print("error:", error)
# ANCHOR_END: main
