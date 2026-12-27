"""Run every lab package the way a learner and an instructor would.

    python tools/check_labs.py                  # all modules
    python tools/check_labs.py 05 12 -j 4       # selected modules, 4 labs at a time
    python tools/check_labs.py --root ../generative-media   # a satellite track; also checks the lab layout

For each lab with a starter/: tests collect cleanly and fail with hints against
starter/, all pass against the reference, and every CPU script in experiments/ runs
against the reference. Labs are copied to a temporary directory first, so no
results/ or caches are written into the repository. Scripts that need a GPU are
declared with a line starting `# REQUIRES: GPU` and reported as not run.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SUITE_BUDGET_S = 30     # reference suite, including interpreter and torch import
EXPERIMENT_BUDGET_S = 60


def run(cmd, cwd, impl, timeout):
    env = {**os.environ, "LAB_IMPL": impl, "PYTHONDONTWRITEBYTECODE": "1",
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "VECLIB_MAXIMUM_THREADS": "1"}
    start = time.perf_counter()
    try:
        p = subprocess.run([sys.executable, *cmd], cwd=cwd, env=env, timeout=timeout,
                           capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr, time.perf_counter() - start
    except subprocess.TimeoutExpired:
        return None, f"timed out after {timeout}s", timeout


def tail(text, n=15):
    return "\n      ".join(text.strip().splitlines()[-n:])


def check(lab: pathlib.Path):
    """Return (name, errors, notes) for one copied lab directory."""
    name = f"{lab.parents[1].name}/{lab.name}"
    if not (lab / "starter").is_dir():
        return name, [], ["trace only"]
    errs, notes = [], []
    pytest = ["-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]

    code, out, _ = run(pytest + ["--tb=short"], lab, "starter", 120)
    if code != 1:
        errs.append(f"starter: want failing tests (exit 1), got {code}\n      {tail(out)}")
    elif re.search(r"^ERROR ", out, re.M):
        errs.append(f"starter: collection or fixture errors\n      {tail(out)}")
    elif "HINT" not in out and not any("HINT" in f.read_text(encoding="utf-8") for f in (lab / "tests").glob("*.py")):
        errs.append("starter: neither the failures nor the tests carry a HINT")
    m = re.search(r"(\d+) failed(?:, (\d+) passed)?", out)
    if m:
        notes.append(f"starter {m.group(1)} fail/{m.group(2) or 0} pass")

    code, out, secs = run(pytest, lab, "solution", 180)
    if code != 0:
        errs.append(f"reference: tests exit {code}\n      {tail(out)}")
    elif re.search(r"\d+ (skipped|xfailed)", out):
        notes.append("reference has skips: " + out.strip().splitlines()[-1])
    if secs > SUITE_BUDGET_S:
        errs.append(f"reference: suite took {secs:.0f}s (budget {SUITE_BUDGET_S}s)")
    notes.append(f"reference {secs:.1f}s")

    for script in sorted((lab / "experiments").glob("*.py")):
        text = script.read_text(encoding="utf-8")
        if re.search(r"^# REQUIRES: GPU", text, re.M):
            notes.append(f"{script.name} NOT RUN (GPU)")
            continue
        if "write_run" not in text and "__main__" not in text:
            continue  # helper module, not an experiment
        cmd = [f"experiments/{script.name}"] + (["--solution"] if '"--solution"' in text else [])
        code, out, secs = run(cmd, lab, "solution", EXPERIMENT_BUDGET_S)
        if code != 0:
            errs.append(f"{script.name}: exit {code}\n      {tail(out)}")
        notes.append(f"{script.name} {secs:.1f}s")
    return name, errs, notes


def layout_errors(track, prefixes):
    """The LABS.md layout for a satellite track. validate_curriculum.py does this for the core track."""
    import validate_curriculum as v
    v.MODULE_ROOT = str(track)
    errs = []
    for mod in sorted(p.parent for p in track.glob("[0-9][0-9]-*/labs")):
        if not prefixes or any(mod.name.startswith(m) for m in prefixes):
            labs = set(re.findall(r"### LAB ([A-Z]) ", (mod / "README.md").read_text(encoding="utf-8")))
            errs += [f"{mod.name}: {e}" for e in v.lab_errors(mod.name, labs)]
    return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("modules", nargs="*", help="module number prefixes, e.g. 05 12")
    ap.add_argument("-j", "--jobs", type=int, default=2)
    ap.add_argument("--root", type=pathlib.Path, default=ROOT, help="track directory that holds NN-module/ folders")
    args = ap.parse_args()
    track = args.root.resolve()
    failed = 0
    with tempfile.TemporaryDirectory(prefix="labs-") as tmp:
        # Copy all modules: labs may import earlier modules' labs.
        root = pathlib.Path(tmp) / track.name
        ignore = shutil.ignore_patterns("results", "__pycache__", ".pytest_cache", ".hypothesis")
        shutil.copytree(track, root, ignore=ignore)
        labs = [p for p in sorted(root.glob("[0-9][0-9]-*/labs/lab-*"))
                if not args.modules or any(p.parents[1].name.startswith(m) for m in args.modules)]
        if not labs:
            sys.exit("no labs matched")
        with cf.ThreadPoolExecutor(args.jobs) as pool:
            for name, errs, notes in pool.map(check, labs):
                print(f"{'FAIL' if errs else 'ok  '} {name}: {'; '.join(notes)}", flush=True)
                for e in errs:
                    print(f"    - {e}")
                failed += bool(errs)
    print(f"{len(labs) - failed}/{len(labs)} labs ok")
    layout = [] if track == ROOT else layout_errors(track, args.modules)
    for e in layout:
        print(f"FAIL layout: {e}")
    sys.exit(bool(failed or layout))


if __name__ == "__main__":
    main()
