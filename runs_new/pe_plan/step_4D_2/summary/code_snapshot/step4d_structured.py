#!/usr/bin/env python3
"""Trainable structured correction delta = sum_j c_j psi_j (psi fixed, centred, orthonormal; see step4d_basis).

Mode 1 (primary): J global coefficients shared by all permeability fields (J parameters).
Mode 2 (optional, needs approval): coefficients predicted per field from the encoder's global token by a small network
(d_model -> 64 -> J, last layer zero), so it sees field information that mode 1 does not."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

import step4d_basis as bs
import step4d_projection as pj
import weak_form as wf


class Structured(nn.Module):
    def __init__(self, name: str, n: int, cond: bool, d_model: int, seed: int):
        super().__init__()
        W = pj.weights(pj.matrix(wf.test_function_table(), n))[1]
        psi, self.info = bs.build(name, W, n)
        self.register_buffer("psi", torch.from_numpy(psi.astype(np.float32)).reshape(len(psi), n - 2, n - 2), persistent=False)
        self.cond = cond
        if cond:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 3003)
                self.net = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, len(psi)))
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)
        else:
            self.c = nn.Parameter(torch.zeros(len(psi)))

    def coefficients(self, global_context: torch.Tensor | None, batch: int) -> torch.Tensor:
        """[batch, J]."""
        if self.cond:
            return self.net(global_context[:, 0].float())
        return self.c.expand(batch, -1)

    def forward(self, batch: int, global_context=None) -> torch.Tensor:
        """Correction at interior nodes [batch, n-2, n-2]."""
        return torch.einsum("bj,jkl->bkl", self.coefficients(global_context, batch), self.psi)
