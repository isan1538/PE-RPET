#!/usr/bin/env python3
"""Collector of Step 4D-X3 (see collect_step4dx.py)."""
import sys

import collect_step4dx

if __name__ == "__main__":
    raise SystemExit(collect_step4dx.main(["--stage", "3", *sys.argv[1:]]))
