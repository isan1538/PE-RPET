#!/usr/bin/env python3
"""Step 4C-B: recovery of different true source values (pressure and observations scaled by f_true).
  python step4c_source_scaling.py list|status|baseline|run [--seeds 1,2] [--only TAG] [--partition i/n]"""
import step4c_drive

if __name__ == "__main__":
    raise SystemExit(step4c_drive.main("B"))
