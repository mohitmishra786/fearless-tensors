"""Build twice.c and the library with the address sanitizer. Run it."""
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from capture import HOST, NIGHTLY, TARGETS, clean, fold  # noqa: E402

target = TARGETS[HOST]
here, out = ROOT / "code/ch17", ROOT / "target/border"
env = dict(os.environ, RUSTFLAGS="-Zsanitizer=address")
subprocess.run(["cargo", f"+{NIGHTLY}", "build", "-q", "-p", "fearless", "--target", target,
                "--target-dir", out], cwd=ROOT, env=env, check=True)
folder = out / target / "debug"
subprocess.run(["clang", "-g", "-fsanitize=address", "-I", ROOT / "crates/capi/include",
                here / "twice.c", "-L", folder, "-lfearless", "-o", out / "twice"], check=True)
models = pathlib.Path(os.environ.get("FEARLESS_MODELS", ROOT / "models"))
env = dict(os.environ, LD_LIBRARY_PATH=str(folder))
done = subprocess.run([out / "twice", models / "stories15M.bin", models / "tokenizer.bin"],
                      env=env, capture_output=True, text=True)
if "AddressSanitizer: heap-use-after-free" not in done.stderr:
    sys.exit(f"the sanitizer has found nothing\n{done.stdout}{done.stderr}")
# The report names every function. Keep the lines about our own files.
OURS = re.compile(r"\s+(#\d+) 0x\w+ in (.*) ((?:crates|code)/\S+)$")
for line in re.sub(r"==\d+==\s?", "", clean(done.stdout + done.stderr)).splitlines():
    if m := OURS.match(line):
        print(fold(f"    {m[1]} {m[2]}\n        {m[3]}"), end="")
    elif re.match(r"\w.* by thread|SUMMARY", line):
        print(fold("\n" + line), end="")
    elif re.match("ERROR|READ", line):
        print(re.sub(r" on address.*| at 0x\w+", "", line))
