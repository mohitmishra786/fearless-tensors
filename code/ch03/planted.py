"""Run every planted bug under every tool, and print who notices.

Called by tools/capture.py. Each run is a program that ends with an error
if the tool found something. The table names what it said.
"""
import os
import platform
import subprocess
import sys

NIGHTLY = open("tools/nightly.txt").read().strip()
TARGET = {"x86_64": "x86_64", "aarch64": "aarch64",
          "arm64": "aarch64"}[platform.machine()] + "-unknown-linux-gnu"
BUGS = ["wrong row", "overflow", "past the end", "past the row",
        "after free", "never written", "not aligned", "two owners", "race",
        "forgotten"]
WORDS = [("unsafe precondition", "stops"), ("Undefined Behavior", "found"),
         ("memory leaked", "found"), ("Sanitizer", "found"), ("panicked", "stops")]
quiet = dict(os.environ, CARGO_TERM_COLOR="never", RUST_BACKTRACE="0")


def build(tool):
    """The command that runs the program under a tool."""
    where = f"target/planted-{tool}"
    command = ["cargo", "build", "-q", "-p", "ch03", "--bin", "planted",
               "--target-dir", where]
    if tool == "miri":
        return ["cargo", f"+{NIGHTLY}", "miri", "run", "-q", "-p", "ch03",
                "--bin", "planted", "--"], quiet
    if tool == "debug":
        folder, flags = f"{where}/debug", {}
    elif tool == "release":
        command.append("--release")
        folder, flags = f"{where}/release", {}
    else:
        command[1:1] = [f"+{NIGHTLY}"]
        # Without optimization, so that every access of the source is made.
        # The checks of debug builds are off, or they would come first.
        command += ["-Zbuild-std", "--target", TARGET]
        folder = f"{where}/{TARGET}/debug"
        flags = {"RUSTFLAGS": f"-Zsanitizer={tool} -Cdebug-assertions=off "
                 "-Coverflow-checks=off"}
        if TARGET.startswith("aarch64"):
            flags["RUSTFLAGS"] += " -Ctarget-feature=-outline-atomics"
    subprocess.run(command, check=True, env={**quiet, **flags})
    return [f"{folder}/planted"], quiet


def verdict(command, env, number):
    done = subprocess.run([*command, str(number)], capture_output=True,
                          text=True, env=env, timeout=300)
    if done.returncode == 0:
        return "-"
    for word, name in WORDS:
        if word in done.stderr:
            return name
    sys.exit(f"{command} {number}: {done.returncode}\n{done.stderr}")


tools = ["debug", "release", "address", "thread", "miri"]
print(f"{'':<14}" + "".join(f"{t:>9}" for t in tools))
ready = [build(t) for t in tools]
for n, bug in enumerate(BUGS):
    row = [verdict(command, env, n) for command, env in ready]
    print(f"{bug:<14}" + "".join(f"{r:>9}" for r in row))
