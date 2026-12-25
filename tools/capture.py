"""Run the programs of a chapter and store what they print.

Usage: python3 tools/capture.py [--kind KIND]... [--check] CHAPTER...

code/chNN/capture.toml lists what to store under results/chNN:

    [[run]]            a program           -> output/NAME.txt
    [[test]]           a cargo test        -> output/NAME.txt
    [[compile_fail]]   a compiler error    -> errors/NAME.txt
    [[asm]]            one function        -> asm/NAME.txt
    [[miri]]           a program in Miri   -> output/NAME.txt
    [[asan]] [[tsan]]  under a sanitizer   -> output/NAME.txt
    [[script]]         a Python script     -> output/NAME.txt

The last four need the pinned nightly and run only with --kind nightly.
With wrap = true, long lines are broken between words.
With --check, nothing is written, and a difference is an error.
"""
import argparse
import os
import pathlib
import platform
import re
import subprocess
import sys
import textwrap
import tomllib

ROOT = pathlib.Path(__file__).resolve().parent.parent
NIGHTLY = (ROOT / "tools/nightly.txt").read_text().strip()
STABLE = ("run", "test", "compile_fail", "asm")
SLOW = ("miri", "asan", "tsan", "script")
WIDTH = 72
HOST = {"x86_64": "x86_64", "AMD64": "x86_64", "arm64": "aarch64",
        "aarch64": "aarch64"}[platform.machine()]
problems = []


def sh(command, env=None):
    full = dict(os.environ, CARGO_TERM_COLOR="never", RUST_BACKTRACE="0",
                **(env or {}))
    return subprocess.run([str(c) for c in command], cwd=ROOT, env=full,
                          capture_output=True, text=True)


def cargo(*args, env=None):
    done = sh(["cargo", *args], env)
    if done.returncode:
        sys.exit(f"cargo {' '.join(map(str, args))}\n{done.stdout}{done.stderr}")
    return done


def clean(text):
    """Remove what differs from one machine or run to the next."""
    text = text.replace(str(ROOT) + "/", "")
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    text = re.sub(r"(thread '[^']*') \(\d+\)", r"\1", text)
    text = re.sub(r"finished in [\d.]+s", "finished", text)
    text = re.sub(r"note: run with `RUST_BACKTRACE=1`.*\n", "", text)
    return "\n".join(s.rstrip() for s in text.splitlines()).strip("\n") + "\n"


def fold(text):
    """Break the lines of a message that are too long for a page. The rest
    goes below the start of the words, behind the bar if there is one."""
    out = []
    for line in text.splitlines():
        bar = re.match(r"\s*\d*\s*\|", line)
        words = re.match(r"[\s\d|=^~-]*(note: |help: )?", line).end()
        indent = min(words, WIDTH - 32) if words else 4
        lead = (bar[0] if bar else "").ljust(indent)
        while len(line) > WIDTH:
            cut = line.rfind(" ", words + 1, WIDTH + 1)
            if cut < 0:
                break  # one long word
            out.append(line[:cut])
            line, words = lead + line[cut + 1:], len(lead)
        out.append(line)
    return "\n".join(out) + "\n"


def select(text, item):
    """Keep the lines from the first match of `from` up to `until`."""
    lines = text.splitlines()
    if "from" in item:
        hits = [i for i, s in enumerate(lines) if re.search(item["from"], s)]
        if not hits:
            sys.exit(f"{item}: nothing matches in\n{text}")
        lines = lines[hits[0]:]
    if "until" in item:
        hits = [i for i, s in enumerate(lines) if re.search(item["until"], s)]
        lines = lines[:hits[0]] if hits else lines
    if "drop" in item:
        lines = [s for s in lines if not re.search(item["drop"], s)]
    for old, new in item.get("replace", []):
        lines = [re.sub(old, new, s) for s in lines]
    return "\n".join(lines[:item.get("lines")]).strip("\n") + "\n"


def expect(item, done, default=0):
    want = item.get("status", default)
    failed = done.returncode != 0
    if (want == "fails" and not failed) or \
            (want != "fails" and done.returncode != want):
        sys.exit(f"{item}: exit {done.returncode}, expected {want}\n"
                 f"{done.stdout}{done.stderr}")


def printed(item, done):
    text = clean(done.stdout) if done.stdout else ""
    if item.get("stderr"):
        text += fold(clean(done.stderr))
    if item.get("wrap"):  # a program that writes long lines of text
        text = "".join(textwrap.fill(s, WIDTH) + "\n" for s in text.splitlines())
    return select(text, item)


def run(ch, item):
    profile = item.get("profile", "release")
    args = ["-p", f"ch{ch}", "--bin", item["bin"]]
    cargo("build", "-q", "--profile", profile, *args)
    folder = {"dev": "debug"}.get(profile, profile)
    done = sh([ROOT / "target" / folder / item["bin"], *item.get("args", [])],
              item.get("env"))
    expect(item, done)
    return printed(item, done)


def test(ch, item):
    args = ["test", "-q", "-p", item.get("package", f"ch{ch}")]
    if item.get("profile", "release") == "release":
        args.append("--release")
    args += item.get("cargo", []) + ["--"] + item.get("args", [])
    done = sh(["cargo", *args], item.get("env"))
    expect(item, done)
    return printed(item, done)


def compile_fail(ch, item):
    source = f"code/ch{ch}/compile_fail/{item['name']}.rs"
    cargo("build", "-q", "-p", "tensor")
    out = ROOT / "target/compile_fail"
    out.mkdir(parents=True, exist_ok=True)
    done = sh(["rustc", "--edition", "2024", "--emit", "metadata",
               "--diagnostic-width", WIDTH, "--out-dir", out,
               "-L", "target/debug/deps",
               "--extern", "tensor=target/debug/libtensor.rlib", source])
    if done.returncode == 0:
        sys.exit(f"{source} compiles, and it should not")
    # Not every error of the compiler has a code.
    want = f"error[{item['code']}]" if "code" in item else "error: "
    if want not in done.stderr:
        sys.exit(f"{source}: no {want}\n{done.stderr}")
    item = {"until": r"^error: aborting", **item}
    return fold(select(clean(done.stderr), item))


TARGETS = {"x86_64": "x86_64-unknown-linux-gnu",
           "aarch64": "aarch64-unknown-linux-gnu",
           "wasm32": "wasm32-unknown-unknown"}


def asm(ch, item):
    """The instructions of one function, without directives."""
    target = TARGETS[item.get("arch", "x86_64")]
    package = item.get("package", f"ch{ch}")
    folder = ROOT / "target/asm" / (item.get("features") or item.get("cpu", "generic"))
    options = ["--emit", "asm", "-C", f"target-cpu={item.get('cpu', 'generic')}",
               "-C", "llvm-args=-x86-asm-syntax=intel",
               "-C", f"target-feature={item.get('features', '')}",
               "-C", "linker=true"]  # the other processor has no linker here
    if "bin" in item:
        what = ["--bin", item["bin"]]
        stem = item["bin"]
    else:
        what = ["--lib"]
        stem = item.get("lib", package)  # the name in [lib], if it differs
    cargo("rustc", "-q", "-p", package, *what, "--release", "--target", target,
          "--target-dir", folder, "--", *options)
    built = folder / target / "release"  # the folders below differ
    name = re.compile(re.escape(stem.replace("-", "_")) + r"(-\w+)?\.s")
    files = sorted((p for p in built.rglob("*.s") if name.fullmatch(p.name)),
                   key=lambda p: p.stat().st_mtime)
    if not files:
        found = sorted(str(p.relative_to(folder)) for p in folder.rglob("*.s"))
        sys.exit(f"{item}: no assembly of {stem}, only {found}")
    return select(extract(files[-1].read_text(), item["function"]), item)


def readable(text):
    """Write std::time::Instant::now for _RNvMNtCs6d_3std4timeNtB2_7Instant3now."""
    def path(match):
        rest = re.sub(r"Cs[0-9A-Za-z]+_", "C", match[0][2:])
        rest = re.sub(r"B[0-9A-Za-z]*_", "", rest)
        parts = []
        while m := re.search(r"([1-9]\d*)_?", rest):
            parts.append(rest[m.end():m.end() + int(m[1])])
            rest = rest[m.end() + int(m[1]):]
        return "::".join(parts)
    text = re.sub(r"\b_R[0-9A-Za-z_]+", path, text).replace("@GOTPCREL", "")
    return re.sub(r"\.Lanon\.[0-9a-f]+\.(\d+)", r".Ldata\1", text)


def extract(text, function):
    name = f"{len(function)}{function}"
    lines, inside = [], False
    labels = re.findall(r'^"?([\w.$]+)"?:', text, re.M)
    fits = [x for x in labels if not x.startswith(".L")
            and re.search(rf"(\D|ch\d\d){name}(?!\d*\w*\d{name})", x)]
    # A generic function can have the name of its argument in its own.
    wanted = min(fits, key=len, default=None)
    for line in text.splitlines():
        label = re.match(r'^"?([\w.$]+)"?:', line)
        if label and label[1] == wanted:
            inside = True
            lines = [f"{function}:"]
            continue
        if not inside:
            continue
        if re.match(r"^\.Lfunc_end|^\s+end_function", line):
            break
        body = re.sub(r"\s*(//|#|;) .*$", "", line).rstrip()
        if not body or re.match(r"^\s+\.(?!L)", body):
            continue
        lines.append(body)
    if not lines:
        sys.exit(f"no function {function} in the assembly")
    used = " ".join(s for s in lines if not s.endswith(":"))
    keep = [s for s in lines if not s.startswith(".L")
            or re.search(re.escape(s[:-1]) + r"\b", used)]
    names = {}
    for s in keep:  # .LBB12_3 becomes .L1
        if s.startswith(".L"):
            names[s[:-1]] = f".L{len(names) + 1}"
    out = []
    for s in keep:
        s = re.sub(r"\.LBB\w+", lambda m: names.get(m[0], m[0]), s)
        if s.startswith((" ", "\t")):
            word, _, rest = s.strip().partition("\t")
            s = f"    {word:<13}{rest}".rstrip().replace("\t", " ")
        out.append(s)
    return readable("\n".join(out) + "\n")


def miri(ch, item):
    what = item.get("cargo") or ["--bin", item["bin"]]
    verb = item.get("verb", "run")
    done = sh(["cargo", f"+{NIGHTLY}", "miri", verb, "-q", "-p",
               item.get("package", f"ch{ch}"), *what, "--",
               *item.get("args", [])],
              {"MIRIFLAGS": item.get("flags", "")})
    expect(item, done, "fails")
    text = clean(done.stdout + done.stderr)
    text = re.sub(r"\balloc\d+\b", "alloc1", text)
    return fold(select(re.sub(r"<\d+>", "<TAG>", text), item))


def sanitizer(ch, item, name):
    target = TARGETS[HOST]
    env = {"RUSTFLAGS": f"-Zsanitizer={name}", **item.get("env", {})}
    names = sorted(pathlib.Path("/usr/lib").glob("llvm-*/bin/llvm-symbolizer"))
    if names:  # it turns addresses into names and lines
        env[f"{name[0].upper()}SAN_SYMBOLIZER_PATH"] = str(names[-1])
    args = ["-p", f"ch{ch}", "--bin", item["bin"]]
    done = sh(["cargo", f"+{NIGHTLY}", "build", "-q", "-Zbuild-std",
               "--target", target, "--target-dir", f"target/{name}", *args], env)
    if done.returncode:
        sys.exit(done.stderr)
    done = sh([ROOT / "target" / name / target / "debug" / item["bin"],
               *item.get("args", [])], env)
    expect(item, done, "fails")
    text = clean(done.stdout + done.stderr)
    text = re.sub(r"==\d+==\s?", "", text)
    text = re.sub(r" \(\S+\+0x[0-9a-f]+\)( \(BuildId: \w+\))?", "", text)
    text = re.sub(r"0x[0-9a-f]{6,}", "0x...", text)
    return fold(select(text, item))


def script(ch, item):
    done = sh([sys.executable, f"code/ch{ch}/{item['name']}.py"])
    expect(item, done)
    return printed(item, done)


KINDS = {"run": run, "test": test, "compile_fail": compile_fail, "asm": asm,
         "miri": miri, "script": script,
         "asan": lambda ch, item: sanitizer(ch, item, "address"),
         "tsan": lambda ch, item: sanitizer(ch, item, "thread")}
FOLDER = {"compile_fail": "errors", "asm": "asm"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", action="append",
                        choices=["stable", "nightly", *KINDS])
    parser.add_argument("--check", action="store_true")
    parser.add_argument("chapters", nargs="+")
    a = parser.parse_args()
    kinds = set()
    for k in a.kind or ["stable"]:
        kinds |= set({"stable": STABLE, "nightly": SLOW}.get(k, (k,)))
    count = 0
    for ch in a.chapters:
        config = tomllib.loads((ROOT / f"code/ch{ch}/capture.toml").read_text())
        for kind, items in config.items():
            if kind not in KINDS:
                sys.exit(f"ch{ch}: unknown kind {kind}")
            if kind not in kinds:
                continue
            for item in items:
                if item.get("host", HOST) != HOST:
                    continue
                name = item.get("name") or item["bin"]
                print(f"ch{ch} {kind} {name}", flush=True)
                text = KINDS[kind](ch, item)
                path = ROOT / f"results/ch{ch}" / FOLDER.get(kind, "output") \
                    / f"{name}.txt"
                count += 1
                if a.check:
                    old = path.read_text() if path.exists() else None
                    if old != text:
                        problems.append(f"{path.relative_to(ROOT)} differs. New text:\n{text}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(text)
    print("\n".join(problems))
    print(f"{count} captured, {len(problems)} differences")
    sys.exit(bool(problems))


if __name__ == "__main__":
    main()
