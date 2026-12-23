#!/usr/bin/env python3
"""Run cvc5 on unknown QF_FP benchmarks.

    python3 test/run_cvc5_unknown.py --jobs 4 --resume

Requires the cvc5 executable on PATH.
"""

from _unknown_runner import run


if __name__ == "__main__":
    run("cvc5")
