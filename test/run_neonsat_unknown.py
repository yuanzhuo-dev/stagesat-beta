#!/usr/bin/env python3
"""Run NeonSAT on unknown QF_FP benchmarks.

    python3 test/run_neonsat_unknown.py --jobs 4 --resume

Run in the Python environment where the neonsat wheel is installed.
"""

from _unknown_runner import run


if __name__ == "__main__":
    run("neonsat")
