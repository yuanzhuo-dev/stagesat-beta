#!/usr/bin/env python3
"""Run local StageSAT on SAT benchmarks. Resume automatically, time the final solve in seconds."""

import csv
import fcntl
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SUITE = ROOT / "Benchmarks" / "non-incremental"
OUTPUT = HERE / "stagesat_sat_results.csv"
TIMEOUT = 20 * 60


def solve(work):
    for _ in range(3):
        try:
            result = subprocess.run(
                [sys.executable, "stagesat.py", "--bench", "--time"], cwd=work,
                stdout=subprocess.PIPE, text=True, check=True, timeout=TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return "timeout", TIMEOUT
        verdict, seconds = result.stdout.split()[-2:]
        if verdict not in ("sat", "unsat", "unknown"):
            raise ValueError(result.stdout)
        if verdict != "unsat":
            break
    return verdict, float(seconds)


def benchmark(name, source):
    # Each compilation writes its own build/ and STAGESAT_IN.txt.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for item in ("Makefile", "stagesat.py", "stagesat_gen.py", "src", "include"):
            (work / item).symlink_to(source / item)
        (work / "input.smt2").symlink_to(SUITE / name)
        build = subprocess.run(
            ["timeout", str(TIMEOUT), "make", "-j1", "compile", "IN=input.smt2"],
            cwd=work, capture_output=True, text=True,
        )
        if build.returncode == 124:
            return "timeout", TIMEOUT
        if build.returncode:
            print(name, build.stderr[-500:], file=sys.stderr)
            return "compile_error", ""
        try:
            return solve(work)
        except (subprocess.CalledProcessError, ValueError) as exc:
            print(name, exc, file=sys.stderr)
            return "error", ""


def main():
    with (HERE / "qf_fp_2026_sat.csv").open(newline="") as f:
        names = [row["bench_name"] for row in csv.DictReader(f) if row["ref"] == "sat"]
    with OUTPUT.open("a+", newline="") as out, TemporaryDirectory() as tmp:
        fcntl.flock(out, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out.seek(0)
        done = {row["bench_name"] for row in csv.DictReader(out)}
        names = [name for name in names if name not in done]
        if not names:
            return
        writer = csv.writer(out)
        if not out.tell():
            writer.writerow(["bench_name", "verdict", "time"])
            out.flush()
        source = Path(tmp)
        (source / "STAGESAT_IN.txt").touch()
        for name in ("Makefile", "stagesat.py", "stagesat_gen.py"):
            shutil.copy(ROOT / name, source)
        for name in ("src", "include"):
            shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns(
                "build", "__pycache__", "*.so", "*.html", "mcmc.c"))
        subprocess.run(["make", "cython"], cwd=source, check=True)
        with ThreadPoolExecutor(max_workers=4) as pool:
            pending = {pool.submit(benchmark, n, source): n for n in names}
            for task in as_completed(pending):
                writer.writerow([pending[task], *task.result()])
                out.flush()


if __name__ == "__main__":
    main()
