#!/usr/bin/env python3
"""Run the local StageSAT sources on Benchmarks/non-incremental.

    python test/run_non_incremental.py
    python test/run_non_incremental.py --resume

time is StageSAT's --time in seconds, blank when unavailable. if_failed
contains a diagnostic for compilation errors, solver crashes and malformed
output. It stays blank for ordinary verdicts and timeouts.
"""

import argparse
import csv
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "Benchmarks" / "non-incremental"
DEFAULT_OUTPUT = ROOT / "test" / "non_incremental.csv"
HEADER = ["bench_name", "verdict", "time", "if_failed"]


def prepare(work):
    # The Makefile cleans build/ and Results/ and overwrites STAGESAT_IN.txt.
    # Keep these private and use the same source snapshot throughout the run.
    for name in ("Makefile", "stagesat.py", "stagesat_gen.py"):
        shutil.copy2(ROOT / name, work)
    shutil.copytree(ROOT / "include", work / "include")
    shutil.copytree(ROOT / "src", work / "src", ignore=shutil.ignore_patterns(
        "__pycache__", "build", "*.so", "mcmc.c", "*.html"
    ))
    (work / "STAGESAT_IN.txt").touch()
    subprocess.run(["make", "cython"], cwd=work, check=True)


def run_command(command, work, timeout):
    # Kill the whole make process group on timeout, including clang or the
    # generator, before reusing this directory for the next benchmark.
    with subprocess.Popen(command, cwd=work, start_new_session=True,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors="replace") as proc:
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
            raise
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, command, stdout, stderr)
        return stdout, stderr


def diagnostic(text):
    """Keep the end of the traceback or compiler diagnostics on one CSV line."""
    return " | ".join(line.strip() for line in text.splitlines() if line.strip())[-2000:]


def run_benchmark(path, work, args):
    shutil.copyfile(path, work / "input.smt2")
    stage = "compile"
    try:
        run_command(["make", "-j1", "clean", "compile", "IN=input.smt2"],
                    work, args.compile_timeout)
        stage = "solve"
        output, stderr = run_command(
            [sys.executable, "stagesat.py", "--bench", "--time"], work, args.timeout
        )
    except subprocess.TimeoutExpired:
        return f"{stage}_timeout", "", ""
    except subprocess.CalledProcessError as exc:
        reason = f"{stage}: {exc}"
        detail = diagnostic((exc.stderr or "").strip() or exc.stdout or "")
        if detail:
            reason += f" {detail}"
        return f"{stage}_error", "", reason

    lines = [line.strip() for line in output.splitlines() if line.strip()]
    try:
        verdict, seconds = lines[-2:]
        elapsed = float(seconds)
        if verdict not in ("sat", "unsat", "unknown") or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError
    except ValueError:
        reason = f"Expected verdict and time, got {output[-500:]!r}"
        if stderr.strip():
            reason += f" | {diagnostic(stderr)}"
        return "invalid_output", "", reason

    return verdict, seconds, ""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="CSV path (default: %(default)s)")
    parser.add_argument("--resume", action="store_true", help="Skip paths already recorded in the CSV")
    parser.add_argument("--compile-timeout", type=int, default=300, help="Compile limit in seconds (default: 300)")
    parser.add_argument("--timeout", type=int, default=1200, help="Solve limit in seconds (default: 1200)")
    args = parser.parse_args()
    if min(args.compile_timeout, args.timeout) <= 0:
        parser.error("Timeouts must be positive")
    paths = sorted(SUITE.rglob("*.smt2"))
    if not paths:
        parser.error(f"No .smt2 files found under {SUITE}")

    done = set()
    append = args.output.exists()
    if append:
        if not args.resume:
            parser.error(f"{args.output} exists. Use --resume or choose another --output")
        with args.output.open(newline="", encoding="utf-8") as f:
            rows = csv.reader(f)
            if next(rows, None) != HEADER:
                parser.error("Unexpected CSV header")
            for row in rows:
                if len(row) != len(HEADER) or not row[0] or not row[1]:
                    parser.error(f"Incomplete CSV row at line {rows.line_num}")
                done.add(row[0])

    pending = [path for path in paths if path.relative_to(SUITE).as_posix() not in done]
    if not pending:
        print("All benchmarks already recorded.")
        return
    for tool in ("make", "clang", "python", "python3", "python3-config"):
        if not shutil.which(tool):
            parser.error(f"Missing {tool} on PATH. Activate the StageSAT environment first.")

    with tempfile.TemporaryDirectory(dir=ROOT / "test") as tmp:
        work = Path(tmp)
        prepare(work)
        with args.output.open("a" if append else "x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not append:
                writer.writerow(HEADER)
                f.flush()
            for index, path in enumerate(pending, start=1):
                name = path.relative_to(SUITE).as_posix()
                print(f"[{index}/{len(pending)}] {name}", flush=True)
                verdict, seconds, reason = run_benchmark(path, work, args)
                writer.writerow([name, verdict, seconds, reason])
                f.flush()
                print(f"  {verdict}  time={seconds}  if_failed={reason}", flush=True)


if __name__ == "__main__":
    main()
