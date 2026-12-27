#!/usr/bin/env python3
"""Attach the previously validated physics bias to query-to-sensor attention (rpet_darcy.models.CoarseGreenBias,
unchanged). It holds only non-persistent buffers: no trainable parameter, no checkpoint key, no random number, so
the model is built exactly as before and the bias is switched on afterwards."""
from __future__ import annotations

import dataclasses
from pathlib import Path

import torch

import darcy_pe as dp
import step4b1_calibrate as cal
import step4dx_common as dx
from models import CoarseGreenBias


def attach(model, cross_bias: str, strength: float = dx.CROSS_STRENGTH):
    if cross_bias not in ("none", "constant", "sensor"):
        raise ValueError(f"unknown cross bias {cross_bias!r}")
    model.cfg = dataclasses.replace(model.cfg, cross_bias=cross_bias, cross_bias_strength=strength,
                                    cross_green_grid=dx.CROSS_GRID, cross_green_floor=dx.CROSS_FLOOR)
    device = next(model.parameters()).device
    model.cross_green = None if cross_bias == "none" else CoarseGreenBias(cross_bias, dx.CROSS_GRID, strength, dx.CROSS_FLOOR).to(device)
    return model


def build(args, ck, device, cross_bias: str, strength: float = dx.CROSS_STRENGTH):
    """Step 2/3 initialisation and pretrained weights (strict: only correction weights may be missing), then the bias."""
    return attach(cal.build(args, ck, device), cross_bias, strength)


def load_run(run_dir: Path, device, cross_bias: str, strength: float = dx.CROSS_STRENGTH):
    """(model, args, learned f) of a finished run (Step 4C, 4D or 4D-X); strict weight loading."""
    saved = torch.load(Path(run_dir) / "final.pt", map_location=device, weights_only=False)
    import argparse
    args = argparse.Namespace(**saved["args"])
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        model = dp.build_model(args).to(device)
    model.load_state_dict(saved["model"], strict=True)
    model = attach(model, cross_bias, strength)
    model.eval()
    return model, args, float(saved["log_f"].exp())
