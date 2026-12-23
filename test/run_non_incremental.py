#!/usr/bin/env python3
"""Run the local StageSAT sources on Benchmarks/non-incremental.

    python test/run_non_incremental.py --jobs 4
    python test/run_non_incremental.py --resume --jobs 8

To move a run, stop it and copy the CSV and benchmark tree to the new
checkout. Resume matches paths relative to Benchmarks/non-incremental,
including recorded errors and timeouts. Only one runner should use a CSV.

time is StageSAT's --time in seconds, blank when unavailable. if_failed
contains a diagnostic for compilation errors, solver crashes and malformed
output. It stays blank for ordinary verdicts and timeouts.
"""

import argparse
import asyncio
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


async def run_command(command, work, timeout):
    proc = await asyncio.create_subprocess_exec(
        *command, cwd=work, start_new_session=True,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await proc.communicate()
    except (TimeoutError, asyncio.CancelledError):
        # Stop make's descendants too, before reusing or deleting this workspace.
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        await proc.communicate()
        raise
    stdout = stdout.decode(errors="replace")
    stderr = stderr.decode(errors="replace")
    if proc.returncode:
        raise subprocess.CalledProcessError(proc.returncode, command, stdout, stderr)
    return stdout, stderr


def diagnostic(text):
    """Keep the end of the traceback or compiler diagnostics on one CSV line."""
    return " | ".join(line.strip() for line in text.splitlines() if line.strip())[-2000:]


async def run_benchmark(path, work, args):
    shutil.copyfile(path, work / "input.smt2")
    stage = "compile"
    try:
        await run_command(
            ["make", "-j1", "clean", "compile", "IN=input.smt2"], work, args.compile_timeout
        )
        stage = "solve"
        output, stderr = await run_command(
            [sys.executable, "stagesat.py", "--bench", "--time"], work, args.timeout
        )
    except TimeoutError:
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


async def run_pending(pending, workspaces, args, output):
    # Workers share one event loop. Taking a path and writing a complete CSV
    # row each happen without an await, so neither operation needs a lock.
    queue = iter(pending)
    writer = csv.writer(output)
    completed = 0

    async def worker(work):
        nonlocal completed
        for path in queue:
            name = path.relative_to(SUITE).as_posix()
            print(f"[{work.name}] Starting {name}", flush=True)
            verdict, seconds, reason = await run_benchmark(path, work, args)
            writer.writerow([name, verdict, seconds, reason])
            output.flush()
            completed += 1
            print(f"[{completed}/{len(pending)}] {name} {verdict}  time={seconds}  if_failed={reason}",
                  flush=True)

    async with asyncio.TaskGroup() as group:
        for work in workspaces:
            group.create_task(worker(work))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="CSV path (default: %(default)s)")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel workers (default: 1)")
    parser.add_argument("--resume", action="store_true", help="Skip paths already recorded in the CSV")
    parser.add_argument("--compile-timeout", type=int, default=300, help="Compile limit in seconds (default: 300)")
    parser.add_argument("--timeout", type=int, default=1200, help="Solve limit in seconds (default: 1200)")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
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
        workspaces = [Path(tmp) / f"worker-{i + 1}" for i in range(min(args.jobs, len(pending)))]
        print(f"{len(paths) - len(pending)} recorded, {len(pending)} pending, "
              f"{len(workspaces)} worker(s)", flush=True)
        # Build Cython once on this machine, then give each worker its own copy.
        first = workspaces[0]
        first.mkdir()
        prepare(first)
        for work in workspaces[1:]:
            shutil.copytree(first, work, ignore=shutil.ignore_patterns("build", "__pycache__"))
        with args.output.open("a" if append else "x", newline="", encoding="utf-8") as f:
            if not append:
                csv.writer(f).writerow(HEADER)
                f.flush()
            try:
                asyncio.run(run_pending(pending, workspaces, args, f))
            except KeyboardInterrupt:
                sys.exit("Interrupted. Use --resume to continue from the saved CSV.")


if __name__ == "__main__":
    main()
