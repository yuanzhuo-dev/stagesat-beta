#!/usr/bin/env python3
"""Run SAT regression checks over benchmarks listed in a CSV file."""
import argparse
import csv
import os
import subprocess
import sys
import time


def run_benchmark(path, compile_timeout, solve_timeout, retries=2):
    if not os.path.exists(path):
        return "missing", 0.0, 0, f"file not found: {path}"
    try:
        comp = subprocess.run(
            ["make", "clean", "compile", f"IN={path}"],
            capture_output=True, text=True, timeout=compile_timeout,
        )
    except subprocess.TimeoutExpired:
        return "compile_timeout", float(compile_timeout), 0, "make timed out"
    if comp.returncode != 0:
        err = (comp.stderr or comp.stdout).strip().splitlines()
        return "compile_error", 0.0, 0, err[-1] if err else f"make rc={comp.returncode}"

    max_attempts = 1 + retries
    verdict, elapsed, detail = "empty", 0.0, ""
    for attempt in range(1, max_attempts + 1):
        t0 = time.monotonic()
        try:
            res = subprocess.run(
                [sys.executable, "stagesat.py", "--bench", "--time"],
                capture_output=True, text=True, timeout=solve_timeout,
            )
            elapsed = time.monotonic() - t0
            if res.returncode != 0:
                err = (res.stderr or res.stdout).strip().splitlines()
                return "error", elapsed, attempt, err[-1] if err else f"rc={res.returncode}"
            lines = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            verdict = lines[0].lower() if lines else "empty"
            if len(lines) > 1:
                try:
                    elapsed = float(lines[1])
                except ValueError:
                    pass
            detail = ""
        except subprocess.TimeoutExpired:
            verdict, elapsed, detail = "timeout", float(solve_timeout), f"exceeded {solve_timeout}s"

        if verdict == "sat":
            return verdict, elapsed, attempt, ""
        if verdict not in ("unsat", "timeout") or attempt == max_attempts:
            return verdict, elapsed, attempt, detail
        print(f"    retry {attempt}/{retries} after {verdict} ({elapsed:.2f}s)...", flush=True)
    return verdict, elapsed, max_attempts, detail


def write_summary(summary_path, shard, num_shards, results):
    passed = [r for r in results if r["status"] == "sat"]
    failed = [r for r in results if r["status"] != "sat"]
    lines = [
        f"### Shard {shard}/{num_shards}: {len(passed)}/{len(results)} SAT",
        "",
    ]
    if failed:
        lines.append("| Benchmark | Status | Attempts | Time (s) | Detail |")
        lines.append("| --- | --- | ---: | ---: | --- |")
        for r in failed:
            detail = r["detail"].replace("|", "\\|")
            lines.append(f"| `{r['bench_name']}` | `{r['status']}` | {r['attempts']} | {r['time']:.2f} | {detail} |")
        lines.append("")
    with open(summary_path, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Verify SAT verdicts for CSV benchmarks.")
    parser.add_argument("--csv", default="bench_to_test_sat.csv")
    parser.add_argument("--timeout", type=int, default=1200, help="Per-benchmark solve timeout in seconds")
    parser.add_argument("--compile-timeout", type=int, default=300, help="Per-benchmark compile timeout in seconds")
    parser.add_argument("--retries", type=int, default=2, help="Retries on unsat or timeout")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--report", default=None, help="Optional CSV output path")
    parser.add_argument("--limit", type=int, default=None, help="Optional max benchmarks to run (for local testing)")
    args = parser.parse_args()

    with open(args.csv, encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard]
    if args.limit is not None:
        rows = rows[:args.limit]

    orig_in = open("STAGESAT_IN.txt").read() if os.path.exists("STAGESAT_IN.txt") else None
    results = []
    try:
        for idx, row in enumerate(rows, 1):
            name = row["bench_name"]
            path = row["primary_path"]
            status, elapsed, attempts, detail = run_benchmark(path, args.compile_timeout, args.timeout, args.retries)
            ok = status == "sat"
            tag = "PASS" if ok else "FAIL"
            extra = f" ({detail})" if detail else ""
            att = f" [attempt {attempts}]" if attempts > 1 else ""
            print(f"[{idx}/{len(rows)}] {tag} {name}: {status} in {elapsed:.3f}s{att}{extra}", flush=True)
            results.append({
                "bench_name": name,
                "primary_path": path,
                "status": status,
                "attempts": attempts,
                "time": elapsed,
                "detail": detail,
            })
    finally:
        if orig_in is not None:
            with open("STAGESAT_IN.txt", "w") as f:
                f.write(orig_in)

    if args.report:
        with open(args.report, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["bench_name", "primary_path", "status", "attempts", "time", "detail"])
            writer.writeheader()
            writer.writerows(results)

    summary_path = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path:
        write_summary(summary_path, args.shard, args.num_shards, results)

    failed = [r for r in results if r["status"] != "sat"]
    print(f"\nShard {args.shard}/{args.num_shards} summary: {len(results) - len(failed)}/{len(results)} SAT", flush=True)
    if failed:
        print("Failed benchmarks:", flush=True)
        for r in failed:
            print(f"  - {r['bench_name']}: {r['status']} ({r['time']:.2f}s) {r['detail']}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
