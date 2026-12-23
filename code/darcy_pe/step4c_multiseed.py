#!/usr/bin/env python3
"""Step 4C-A: fine-tuning seed robustness with a fixed pretrained model (A, B, D, E; seeds 0-4).
  python step4c_multiseed.py list|status|refs|run [--seeds 1,2] [--only TAG] [--partition i/n]"""
import step4c_drive

if __name__ == "__main__":
    raise SystemExit(step4c_drive.main("A"))
