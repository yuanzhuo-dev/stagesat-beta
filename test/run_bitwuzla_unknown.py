#!/usr/bin/env python3
"""Run Bitwuzla on unknown QF_FP benchmarks.

    python3 test/run_bitwuzla_unknown.py --jobs 4 --resume

Requires the bitwuzla executable on PATH.
"""

from _unknown_runner import run


if __name__ == "__main__":
    run("bitwuzla")
