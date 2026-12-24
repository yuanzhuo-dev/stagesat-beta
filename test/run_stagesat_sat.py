#!/usr/bin/env python3
"""Run local StageSAT on SAT benchmarks. Resume automatically, time the final solve in seconds."""

import csv
import fcntl
import math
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
HEADER = ["bench_name", "verdict", "time", "if_failed"]
TIMEOUT = 20 * 60


def failure(verdict, reason, result):
    detail = result.stderr.strip() or result.stdout.strip()
    message = " | ".join(detail.splitlines())[-2000:]
    return verdict, "", f"{reason}: {message}" if message else reason


def solve(work):
    for _ in range(3):
        try:
            result = subprocess.run(
                [sys.executable, "stagesat.py", "--bench", "--time"], cwd=work,
                capture_output=True, text=True, errors="replace", timeout=TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            return "timeout", TIMEOUT, ""
        if result.returncode:
            return failure("error", f"StageSAT exit {result.returncode}", result)
        try:
            verdict, seconds = result.stdout.split()[-2:]
            elapsed = float(seconds)
            if verdict not in ("sat", "unsat", "unknown") or not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError
        except ValueError:
            return failure("error", "Invalid StageSAT output", result)
        if verdict != "unsat":
            break
    return verdict, elapsed, ""


def benchmark(name, source):
    # Each compilation writes its own build/ and STAGESAT_IN.txt.
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        for item in ("Makefile", "stagesat.py", "stagesat_gen.py", "src", "include"):
            (work / item).symlink_to(source / item)
        (work / "input.smt2").symlink_to(SUITE / name)
        build = subprocess.run(
            ["timeout", str(TIMEOUT), "make", "-j1", "compile", "IN=input.smt2"],
            cwd=work, capture_output=True, text=True, errors="replace",
        )
        if build.returncode == 124:
            return "timeout", TIMEOUT, ""
        if build.returncode:
            return failure("compile_error", f"make exit {build.returncode}", build)
        return solve(work)


def upgrade_results():
    if not OUTPUT.exists():
        return
    with OUTPUT.open(newline="") as old:
        fcntl.flock(old, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows = csv.reader(old)
        header = next(rows, None)
        if header in (None, HEADER):
            return
        if header != HEADER[:-1]:
            raise ValueError(f"Unexpected CSV header: {header}")
        with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
            path = Path(tmp) / OUTPUT.name
            with path.open("w", newline="") as new:
                writer = csv.writer(new)
                writer.writerow(HEADER)
                writer.writerows([*row, ""] for row in rows)
            path.replace(OUTPUT)


def main():
    upgrade_results()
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
            writer.writerow(HEADER)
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
                try:
                    result = task.result()
                except Exception as exc:
                    result = "error", "", f"{type(exc).__name__}: {exc}"
                writer.writerow([pending[task], *result])
                out.flush()


if __name__ == "__main__":
    main()
