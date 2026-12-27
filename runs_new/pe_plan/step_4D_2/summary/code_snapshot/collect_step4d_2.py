#!/usr/bin/env python3
"""Collector of Step 4D-2 (see collect_step4d.py)."""
import sys

import collect_step4d

if __name__ == "__main__":
    raise SystemExit(collect_step4d.main(["--stage", "2", *sys.argv[1:]]))
