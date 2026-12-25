"""Every solution passes its test, and every starter fails it as intended.

Usage: python3 tools/check_exercises.py [CHAPTER...]

Exercise N of a chapter has a test tests/exN.rs, a starter
exercises/exN_*.rs and a solution solutions/exN_*.rs. The starter names
the reason of its failure in a line "//! Fails with: TEXT", and the
output of the test has to contain that text.
"""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def cargo(*args):
    return subprocess.run(["cargo", "test", "-q", *args], cwd=ROOT,
                          capture_output=True, text=True)


def check(ch, n):
    crate = ROOT / f"code/ch{ch}"
    files = [list(crate.glob(f"{d}/ex{n}_*.rs")) for d in ("exercises", "solutions")]
    if [len(f) for f in files] != [1, 1]:
        return "needs one starter and one solution"
    if files[0][0].name != files[1][0].name:
        return "the starter and the solution have different names"
    reason = re.search(r"//! Fails with: (.*)", files[0][0].read_text())
    if not reason:
        return "the starter does not say how it fails"
    args = ["-p", f"ch{ch}", "--test", f"ex{n}"]
    good = cargo(*args)
    if good.returncode:
        return f"the solution fails\n{good.stdout}{good.stderr}"
    # A starter has to compile. Only then does a failure show that the
    # test caught the missing work.
    built = cargo(*args, "--features", "starter", "--no-run")
    if built.returncode:
        return f"the starter does not compile\n{built.stderr}"
    bad = cargo(*args, "--features", "starter")
    text = bad.stdout + bad.stderr
    if bad.returncode == 0:
        return "the starter passes"
    if reason[1].strip() not in text:
        return f"the starter fails, but not with {reason[1]!r}\n{text}"
    return None


def main():
    chapters = sys.argv[1:] or sorted(p.name[2:] for p in ROOT.glob("code/ch*"))
    count = bad = 0
    for ch in chapters:
        for test in sorted((ROOT / f"code/ch{ch}/tests").glob("ex*.rs")):
            n = re.fullmatch(r"ex(\d+)", test.stem)
            if not n:
                continue
            count += 1
            problem = check(ch, n[1])
            print(f"ch{ch} exercise {n[1]}: {problem or 'ok'}", flush=True)
            bad += problem is not None
    print(f"checked {count} exercises, {bad} problems")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
