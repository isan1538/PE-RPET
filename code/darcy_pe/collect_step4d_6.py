#!/usr/bin/env python3
"""Collector of Step 4D-6 (see collect_step4d.py)."""
import sys

import collect_step4d

if __name__ == "__main__":
    raise SystemExit(collect_step4d.main(["--stage", "6", *sys.argv[1:]]))
