#!/usr/bin/env python3
"""Measurements of the query-to-sensor attention. Read-only: eval mode, no gradients, forked random state.
The attention is recomputed from the model's own projections and checked against the layer's real output."""
from __future__ import annotations

import math
import time

import numpy as np
import torch

import step4dx_common as dx
from models import CoarseGreenBias

NEAR = 0.1  # radius (domain units) for "attention near the query"


def _forks(device):
    return [device] if device.type == "cuda" else []


def diagnostic_queries(coords: torch.Tensor, count: int = 256) -> torch.Tensor:
    """A fixed, evenly spread set of grid points (same for every model)."""
    idx = torch.linspace(0, len(coords) - 1, count).round().long()
    return coords[idx]


def fixed_query_nodes(a: np.ndarray) -> dict:
    """Three predetermined query nodes from the permeability only: smooth region, permeability interface, boundary."""
    n = a.shape[0]
    jump = np.zeros_like(a, dtype=bool)
    jump[:-1] |= a[:-1] != a[1:]
    jump[1:] |= a[:-1] != a[1:]
    jump[:, :-1] |= a[:, :-1] != a[:, 1:]
    jump[:, 1:] |= a[:, :-1] != a[:, 1:]
    ij = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2)
    inner = ij[((ij > 4) & (ij < n - 5)).all(1)]
    jumps = ij[jump.reshape(-1)]
    interface = inner[jump[inner[:, 0], inner[:, 1]]] if len(jumps) else inner
    interface = interface[np.argmin(((interface - n // 2) ** 2).sum(1))]
    if len(jumps):
        dist = np.sqrt(((inner[::7, None, :] - jumps[None, ::3, :]) ** 2).sum(-1)).min(1)
        smooth = inner[::7][int(np.argmax(dist))]
    else:
        smooth = inner[len(inner) // 3]
    nodes = {"smooth": smooth, "interface": interface, "boundary": np.array([2, n // 2])}
    return {k: int(v[0] * n + v[1]) for k, v in nodes.items()}


def layer(model, ctx_feat, ctx_pos, queries):
    """(logits [B,H,Q,S], bias [B,Q,S] or None, query features, context) exactly as the model forms them."""
    context, _ = model.encode_context(ctx_feat, ctx_pos)
    b = ctx_feat.shape[0]
    q_pos = queries.unsqueeze(0).expand(b, -1, -1)
    feats = model.query_embed(q_pos)
    c = model.cross
    q = c.q_proj(feats).view(b, -1, c.heads, c.head_dim).transpose(1, 2)
    k = c.k_proj(context).view(b, -1, c.heads, c.head_dim).transpose(1, 2)
    logits = (q @ k.transpose(-2, -1)) / math.sqrt(c.head_dim)
    bias = None
    if model.cross_green is not None:
        bias = model.cross_green.bias(model.cross_response(ctx_feat, ctx_pos), q_pos)
    return logits, bias, feats, context


def _entropy(p):
    return -(p * p.clamp_min(1e-30).log()).sum(-1)


@torch.no_grad()
def statistics(model, batch, queries) -> list[dict]:
    """One row per attention head (averages over fields and queries)."""
    was = model.training
    model.eval()
    device = queries.device
    with torch.random.fork_rng(devices=_forks(device)):
        feat, pos = batch["ctx_feat"], batch["ctx_pos"]
        logits, bias, feats, context = layer(model, feat, pos, queries)
        total = logits if bias is None else logits + bias.unsqueeze(1).to(logits.dtype)
        p0, p1 = torch.softmax(logits, -1), torch.softmax(total, -1)
        # the recomputed attention must reproduce the layer's own output
        c = model.cross
        b = feat.shape[0]
        v = c.v_proj(context).view(b, -1, c.heads, c.head_dim).transpose(1, 2)
        mine = c.norm(c.out_proj((p1 @ v).transpose(1, 2).contiguous().view(b, len(queries), -1)))
        real = c(feats, context, bias)
        check = float((mine - real).abs().max() / real.abs().max().clamp_min(1e-12))
        dist = torch.cdist(queries.unsqueeze(0).expand(b, -1, -1).float(), pos.float()).unsqueeze(1)
        other = {}
        for mode in ("constant", "sensor"):
            g = CoarseGreenBias(mode, dx.CROSS_GRID, dx.CROSS_STRENGTH, dx.CROSS_FLOOR).to(device)
            other[mode] = g.bias(g.sensor_response(pos, feat[..., 1]), queries.unsqueeze(0).expand(b, -1, -1))
        mode_diff = float((other["sensor"] - other["constant"]).square().mean().sqrt())
    model.train(was)
    rows = []
    for h in range(logits.shape[1]):
        l, x0, x1 = logits[:, h], p0[:, h], p1[:, h]
        raw = float((l - l.mean(-1, keepdim=True)).square().mean().sqrt())
        b_rms = 0.0 if bias is None else float(bias.square().mean().sqrt())
        rows.append({"layer": "cross", "head": h, "entropy": float(_entropy(x1).mean()), "entropy_without_bias": float(_entropy(x0).mean()),
                     "max_weight": float(x1.amax(-1).mean()), "max_weight_without_bias": float(x0.amax(-1).mean()),
                     "effective_sensors": float(_entropy(x1).exp().mean()), "effective_sensors_without_bias": float(_entropy(x0).exp().mean()),
                     "qk_logit_rms": raw, "bias_rms": b_rms, "bias_to_logit_ratio": b_rms / raw if raw > 0 else None,
                     "attention_total_variation_from_unbiased": float(0.5 * (x1 - x0).abs().sum(-1).mean()),
                     "mean_attended_distance": float((x1 * dist[:, 0]).sum(-1).mean()),
                     "mean_attended_distance_without_bias": float((x0 * dist[:, 0]).sum(-1).mean()),
                     "mass_within_0.1": float((x1 * (dist[:, 0] <= NEAR)).sum(-1).mean()),
                     "sensor_minus_constant_bias_rms": mode_diff, "reconstruction_error": check})
    return rows


@torch.no_grad()
def maps(model, batch, coords, nodes: dict) -> dict:
    """Head-mean attention of the three fixed queries over all sensors, with and without the bias, and the bias."""
    was = model.training
    model.eval()
    queries = coords[list(nodes.values())]
    with torch.random.fork_rng(devices=_forks(coords.device)):
        logits, bias, _, _ = layer(model, batch["ctx_feat"][:1], batch["ctx_pos"][:1], queries)
        total = logits if bias is None else logits + bias.unsqueeze(1).to(logits.dtype)
        p0, p1 = torch.softmax(logits, -1)[0], torch.softmax(total, -1)[0]
    model.train(was)
    out = {}
    for i, name in enumerate(nodes):
        out[f"{name}_weights"] = p1[:, i].mean(0).float().cpu().numpy()
        out[f"{name}_weights_without_bias"] = p0[:, i].mean(0).float().cpu().numpy()
        out[f"{name}_bias"] = (np.zeros(p1.shape[-1], np.float32) if bias is None else bias[0, i].float().cpu().numpy())
        out[f"{name}_entropy_per_head"] = _entropy(p1[:, i]).float().cpu().numpy()
    out["sensor_xy"] = batch["ctx_pos"][0].float().cpu().numpy()
    out["query_xy"] = queries.float().cpu().numpy()
    return out


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def green_timing(model, batch, coords, repeats: int = 3) -> dict:
    """Milliseconds per field: build and solve of the coarse operator (once per field) and the full-grid bias."""
    if model.cross_green is None:
        return {"green_response_ms_per_field": 0.0, "green_bias_full_grid_ms_per_field": 0.0}
    g, device, b = model.cross_green, coords.device, batch["ctx_feat"].shape[0]
    solve, bias = [], []
    for _ in range(repeats):
        _sync(device)
        t0 = time.perf_counter()
        response = g.sensor_response(batch["ctx_pos"], batch["ctx_feat"][..., 1])
        _sync(device)
        t1 = time.perf_counter()
        for s in range(0, len(coords), 1024):
            g.bias(response, coords[s:s + 1024].unsqueeze(0).expand(b, -1, -1))
        _sync(device)
        solve.append(t1 - t0)
        bias.append(time.perf_counter() - t1)
    return {"green_response_ms_per_field": 1000 * min(solve) / b, "green_bias_full_grid_ms_per_field": 1000 * min(bias) / b}
