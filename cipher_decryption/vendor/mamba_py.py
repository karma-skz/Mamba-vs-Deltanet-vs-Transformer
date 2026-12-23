# trimmed from alxndrTL/mamba.py (MIT), see SOURCES.md
import math
from dataclasses import dataclass
from typing import Union

import torch
from torch import nn
import torch.nn.functional as F

from .pscan import pscan


@dataclass
class MambaConfig:
    d_model: int
    n_layers: int
    dt_rank: Union[int, str] = 'auto'
    d_state: int = 16
    expand_factor: int = 2
    d_conv: int = 4
    dt_min: float = 0.001
    dt_max: float = 0.1
    dt_init: str = 'random'
    dt_scale: float = 1.0
    dt_init_floor = 0.0001
    rms_norm_eps: float = 1e-05
    bias: bool = False
    conv_bias: bool = True

    def __post_init__(self):
        self.d_inner = self.expand_factor * self.d_model
        if self.dt_rank == 'auto':
            self.dt_rank = math.ceil(self.d_model / 16)


class ResidualBlock(nn.Module):

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.mixer = MambaBlock(config)
        self.norm = RMSNorm(config.d_model, config.rms_norm_eps)

    def chunk_step(self, x_seq, cache):
        y_seq, cache = self.mixer.chunk_step(self.norm(x_seq), cache)
        y_seq = y_seq + x_seq
        return (y_seq, cache)


class MambaBlock(nn.Module):

    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config
        self.in_proj = nn.Linear(config.d_model, 2 * config.d_inner, bias=config.bias)
        self.conv1d = nn.Conv1d(in_channels=config.d_inner, out_channels=config.d_inner, kernel_size=config.d_conv, bias=config.conv_bias, groups=config.d_inner, padding=config.d_conv - 1)
        self.x_proj = nn.Linear(config.d_inner, config.dt_rank + 2 * config.d_state, bias=False)
        self.dt_proj = nn.Linear(config.dt_rank, config.d_inner, bias=True)
        dt_init_std = config.dt_rank ** (-0.5) * config.dt_scale
        if config.dt_init == 'constant':
            nn.init.constant_(self.dt_proj.weight, dt_init_std)
        elif config.dt_init == 'random':
            nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError
        dt = torch.exp(torch.rand(config.d_inner) * (math.log(config.dt_max) - math.log(config.dt_min)) + math.log(config.dt_min)).clamp(min=config.dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)
        A = torch.arange(1, config.d_state + 1, dtype=torch.float32).repeat(config.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A))
        self.A_log._no_weight_decay = True
        self.D = nn.Parameter(torch.ones(config.d_inner))
        self.D._no_weight_decay = True
        self.out_proj = nn.Linear(config.d_inner, config.d_model, bias=config.bias)

    # Mamba block: short causal conv, then the selective SSM, gated by z.
    # The cache carries the SSM state and conv inputs into the next segment
    def chunk_step(self, x_seq, cache):
        B, L, _ = x_seq.shape
        h0, inputs = cache
        xz = self.in_proj(x_seq)
        x_pre, z = xz.chunk(2, dim=-1)
        k = max(self.config.d_conv - 1, 0)
        if k > 0:
            x_cat = torch.cat([inputs, x_pre.transpose(1, 2)], dim=2)
            x_conv_full = self.conv1d(x_cat)
            x_conv = x_conv_full[:, :, k:k + L]
            x_act = F.silu(x_conv.transpose(1, 2))
        else:
            x_act = self.conv1d(x_pre.transpose(1, 2))[:, :, :L]
            x_act = F.silu(x_act.transpose(1, 2))
        y_seq, hs = self.ssm_chunk_step(x_act, h0=h0)
        z = F.silu(z)
        y_seq = self.out_proj(y_seq * z)
        h_T = hs[:, -1]
        if k > 0:
            pre_full = torch.cat([inputs.transpose(1, 2), x_pre], dim=1)
            inputs_last = pre_full[:, -k:, :].transpose(1, 2).contiguous()
        else:
            inputs_last = torch.zeros(B, self.config.d_inner, 0, device=x_seq.device, dtype=x_seq.dtype)
        return (y_seq, (h_T, inputs_last))

    def ssm_chunk_step(self, x, h0=None):
        A = -torch.exp(self.A_log.float())
        D = self.D.float()
        # selective part: step size, B and C all depend on the input
        deltaBC = self.x_proj(x)
        delta, B, C = torch.split(deltaBC, [self.config.dt_rank, self.config.d_state, self.config.d_state], dim=-1)
        delta = self.dt_proj.weight @ delta.transpose(1, 2)
        delta = delta.transpose(1, 2)
        delta = F.softplus(delta + self.dt_proj.bias)
        # discretise: A by zero-order hold, B by the simpler delta * B
        deltaA = torch.exp(delta.unsqueeze(-1) * A)
        deltaB = delta.unsqueeze(-1) * B.unsqueeze(2)
        BX = deltaB * x.unsqueeze(-1)
        if h0 is not None:
            BX[:, 0] = BX[:, 0] + deltaA[:, 0] * h0
        hs = pscan(deltaA, BX)
        y = (hs @ C.unsqueeze(-1)).squeeze(3)
        y = y + D * x
        return (y, hs)


class RMSNorm(nn.Module):

    def __init__(self, d_model: int, eps: float=1e-05):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return output * self.weight
