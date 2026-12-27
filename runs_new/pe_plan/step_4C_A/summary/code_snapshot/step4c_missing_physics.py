#!/usr/bin/env python3
"""Step 4C-C: parameter estimation when the assumed equation misses a forcing term.
  python step4c_missing_physics.py list|status|baseline|run [--seeds 1,2] [--only TAG] [--partition i/n]"""
import step4c_drive

if __name__ == "__main__":
    raise SystemExit(step4c_drive.main("C"))
