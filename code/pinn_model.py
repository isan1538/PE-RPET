from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PINNConfig:
    d_in: int = 3
    d_out: int = 3
    width: int = 200
    depth: int = 8


class PINNModelNS(nn.Module):
    def __init__(self, cfg: PINNConfig):
        super().__init__()
        self.cfg = cfg
        layers = [nn.Linear(cfg.d_in, cfg.width), nn.Tanh()]
        for _ in range(cfg.depth - 1):
            layers += [nn.Linear(cfg.width, cfg.width), nn.Tanh()]
        layers += [nn.Linear(cfg.width, cfg.d_out)]
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, xyt: torch.Tensor) -> torch.Tensor:
        return self.net(xyt)
