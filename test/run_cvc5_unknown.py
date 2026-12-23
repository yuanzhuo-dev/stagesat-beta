#!/usr/bin/env python3
"""Run cvc5 on the unknown entries in qf_fp_2026_verdicts.csv.

    python3 test/run_cvc5_unknown.py
    python3 test/run_cvc5_unknown.py --resume --jobs 4

Requires only Python's standard library and the cvc5 executable.
The time column is elapsed wall-clock seconds per solver process.
"""

import argparse
import csv
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


HERE = Path(__file__).resolve().parent
SUITE = HERE.parent / "Benchmarks" / "non-incremental"
HEADER = ["bench_name", "verdict", "time"]


def solve(cvc5, name, timeout):
    start = time.monotonic()
    try:
        result = subprocess.run(
            [cvc5, str(SUITE / name)], capture_output=True, text=True,
            errors="replace", timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        verdict = "timeout"
    else:
        verdict = result.stdout.strip()
        if result.returncode or verdict not in {"sat", "unsat", "unknown"}:
            detail = result.stderr.strip() or verdict
            print(f"{name}: cvc5 exit {result.returncode}: {detail[-500:]}", file=sys.stderr)
            verdict = "error"
    return name, verdict, f"{time.monotonic() - start:.6f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "qf_fp_2026_verdicts.csv")
    parser.add_argument("--output", type=Path, default=HERE / "cvc5_unknown_results.csv")
    parser.add_argument("--timeout", type=int, default=1200, help="Seconds per benchmark (default 1200)")
    parser.add_argument("--jobs", type=int, default=1, help="Concurrent cvc5 processes (default 1)")
    parser.add_argument("--resume", action="store_true", help="Skip benchmarks already recorded")
    args = parser.parse_args()
    if args.timeout <= 0 or args.jobs <= 0:
        parser.error("--timeout and --jobs must be positive")
    cvc5 = shutil.which("cvc5")
    if not cvc5:
        parser.error("cvc5 must be installed and on PATH")

    with args.input.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames != HEADER[:2]:
            parser.error("Expected input header bench_name,verdict")
        names = [row["bench_name"] for row in rows if row["verdict"] == "unknown"]
    if len(set(names)) != len(names):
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
                if len(row) != 3 or not all(row) or row[0] in done or row[0] not in names:
                    parser.error(f"Invalid output row at line {reader.line_num}")
                done.add(row[0])

    print(f"{len(names)} unknown benchmarks, {len(done)} already recorded. Output: {args.output}")
    with args.output.open("a" if append else "x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not append:
            writer.writerow(HEADER)
            f.flush()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = [pool.submit(solve, cvc5, name, args.timeout) for name in names if name not in done]
            try:
                for i, future in enumerate(as_completed(futures), start=len(done) + 1):
                    name, verdict, seconds = future.result()
                    writer.writerow([name, verdict, seconds])
                    f.flush()
                    print(f"[{i}/{len(names)}] {name} {verdict} {seconds}s", flush=True)
            except KeyboardInterrupt:
                for future in futures:
                    future.cancel()
                raise


if __name__ == "__main__":
    main()
