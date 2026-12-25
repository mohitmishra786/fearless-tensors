"""Compile run.c with our main function and print what it writes."""
import pathlib
import re
import subprocess
import sys

here = pathlib.Path(__file__).resolve().parent
root = here.parent.parent
subprocess.run(["sh", root / "tools/fetch-model.sh"], check=True, stdout=sys.stderr)
prompts = re.search(r"PROMPTS.*?\[(\n.*?)\];", (here / "src/lib.rs").read_text(), re.S)
prompts = re.findall(r'"(.*)"', prompts[1])
models, program = root / "models", root / "target/reference"
program.parent.mkdir(exist_ok=True)
subprocess.run(["cc", "-O3", "-w", "-I", models, "-o", program, here / "reference.c", "-lm"], check=True)
subprocess.run([program, models / "stories15M.bin", models / "tokenizer.bin", *prompts], check=True)
