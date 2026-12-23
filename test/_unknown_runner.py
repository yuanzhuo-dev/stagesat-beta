"""Shared runner for single-process SMT solvers. Requires Python 3.11+."""

import argparse
import asyncio
import csv
import math
from pathlib import Path
import shutil
import sys
import time


HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "Benchmarks" / "non-incremental"
HEADER = ["bench_name", "verdict", "time"]
VERDICTS = {"sat", "unsat", "unknown"}
RESULTS = VERDICTS | {"timeout", "error"}


async def solve(executable, name, timeout):
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        executable, str(SUITE / name), start_new_session=True,
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await proc.communicate()
    except (TimeoutError, asyncio.CancelledError) as exc:
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        await proc.communicate()
        if isinstance(exc, asyncio.CancelledError):
            raise
        verdict = "timeout"
    else:
        verdict = stdout.decode(errors="replace").strip()
        if proc.returncode or verdict not in VERDICTS:
            detail = stderr.decode(errors="replace").strip() or verdict
            print(f"{name}: {executable} exit {proc.returncode}: {detail[-500:]}", file=sys.stderr)
            verdict = "error"
    return verdict, f"{time.monotonic() - start:.6f}"


async def run_pending(executable, names, done, args, output):
    pending = (name for name in names if name not in done)
    writer = csv.writer(output)
    completed = len(done)

    async def worker():
        nonlocal completed
        for name in pending:
            verdict, seconds = await solve(executable, name, args.timeout)
            # Only the event loop writes rows, with no await between write and flush.
            writer.writerow([name, verdict, seconds])
            output.flush()
            completed += 1
            print(f"[{completed}/{len(names)}] {name} {verdict} {seconds}s", flush=True)

    async with asyncio.TaskGroup() as group:
        for _ in range(min(args.jobs, len(names) - len(done))):
            group.create_task(worker())


def run(solver):
    parser = argparse.ArgumentParser(
        description=f"Run {solver} on unknown QF_FP benchmarks. Time is wall-clock seconds.",
        epilog="Resume skips all saved results, including timeouts and errors.",
    )
    parser.add_argument("--input", type=Path, default=HERE / "qf_fp_2026_verdicts.csv")
    parser.add_argument("--output", type=Path, default=HERE / f"{solver}_unknown_results.csv")
    parser.add_argument("--timeout", type=int, default=1200, help="Seconds per benchmark (default 1200)")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent solver processes (default 1)")
    parser.add_argument("--resume", action="store_true", help="Skip benchmarks already recorded")
    args = parser.parse_args()
    if args.timeout <= 0 or args.jobs <= 0:
        parser.error("--timeout and --jobs must be positive")
    executable = shutil.which(solver) or shutil.which(solver, path=str(Path(sys.executable).parent))
    if not executable:
        parser.error(f"Cannot find {solver}. Activate its environment or add it to PATH.")

    with args.input.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != HEADER[:2]:
            parser.error("Expected input header bench_name,verdict")
        names = [row["bench_name"] for row in rows if row["verdict"] == "unknown"]
    targets = set(names)
    if len(targets) != len(names):
        parser.error("Duplicate benchmark names in input")
    for name in names:
        if not name.startswith("QF_FP/") or ".." in Path(name).parts or not (SUITE / name).is_file():
            parser.error(f"Invalid or missing QF_FP benchmark: {name}")

    done = set()
    append = args.output.exists()
    if append:
        if not args.resume:
            parser.error(f"{args.output} already exists. Use --resume or a different --output")
        with args.output.open(newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            if next(reader, None) != HEADER:
                parser.error("Unexpected output CSV header")
            for row in reader:
                if len(row) != 3 or row[0] in done or row[0] not in targets:
                    parser.error(f"Invalid output row at line {reader.line_num}")
                try:
                    elapsed = float(row[2])
                except ValueError:
                    parser.error(f"Invalid time at line {reader.line_num}")
                if row[1] not in RESULTS or not math.isfinite(elapsed) or elapsed < 0:
                    parser.error(f"Invalid result at line {reader.line_num}")
                done.add(row[0])

    print(f"{len(names)} unknown benchmarks, {len(done)} already recorded. Output: {args.output}", flush=True)
    if append and len(done) == len(names):
        return
    if append:
        # A valid CSV can omit its final newline. Keep the first resumed row separate.
        with args.output.open("rb") as f:
            f.seek(-1, 2)
            needs_newline = f.read(1) not in (b"\r", b"\n")
    with args.output.open("a" if append else "x", newline="", encoding="utf-8") as f:
        if not append:
            csv.writer(f).writerow(HEADER)
            f.flush()
        elif needs_newline:
            f.write("\r\n")
        try:
            asyncio.run(run_pending(executable, names, done, args, f))
        except KeyboardInterrupt:
            sys.exit("Interrupted. Use --resume to continue from the saved CSV.")
