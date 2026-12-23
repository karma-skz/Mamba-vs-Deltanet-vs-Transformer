import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from cipher_decryption.inductor_settings import (
    ensure_recompile_budget,
    precision_preserving_options,
)


class RMSNorm(nn.Module):
    def __init__(self, width, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, hidden_states):
        # always normalize in fp32, fp16 was too coarse here
        float_states = hidden_states.float()
        normalized = float_states * torch.rsqrt(
            float_states.square().mean(-1, keepdim=True) + self.eps
        )
        return (normalized * self.weight.float()).to(hidden_states.dtype)


# SwiGLU (Shazeer 2020): one branch gates the other
class SwiGLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.out_proj = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.out_proj(F.silu(self.gate(x)) * self.up(x))


class CausalSelfAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        if width % heads or (width // heads) % 2:
            raise ValueError("Width must be divisible by heads with an even head size")
        self.num_heads = heads
        self.head_dim = width // heads
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out_proj = nn.Linear(width, width, bias=False)
        frequencies = 1.0 / (
            10000 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim)
        )
        self.register_buffer("inv_freq", frequencies, persistent=False)
        for layer in (self.qkv, self.out_proj):
            nn.init.normal_(layer.weight, std=0.02)

    # RoPE: rotate queries and keys by position,
    # so their dot product depends on the relative offset
    def _rope(self, x, positions):
        angles = positions.float()[:, None] * self.inv_freq[None]
        cos, sin = angles.cos(), angles.sin()
        first, second = x.chunk(2, -1)
        return torch.cat(
            [first * cos - second * sin, first * sin + second * cos], -1
        )

    def forward(self, hidden_states):
        batch_size, length, _ = hidden_states.shape
        queries, keys, values = (
            self.qkv(hidden_states)
            .reshape(batch_size, length, 3, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        positions = torch.arange(length, device=hidden_states.device)
        queries = self._rope(queries, positions).to(queries.dtype)
        keys = self._rope(keys, positions).to(keys.dtype)
        output = F.scaled_dot_product_attention(queries, keys, values, is_causal=True)
        return self.out_proj(output.transpose(1, 2).reshape_as(hidden_states))


class TransformerBlock(nn.Module):
    def __init__(self, settings):
        super().__init__()
        width = settings["d_model"]
        self.norm = RMSNorm(width)
        self.mixer = CausalSelfAttention(width, settings["num_heads"])
        self.mlp_norm = RMSNorm(width)
        self.mlp = SwiGLU(width, settings["d_ff"])

    def forward(self, hidden_states):
        hidden_states = hidden_states + self.mixer(self.norm(hidden_states))
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


class TransformerBackbone(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerBlock(settings) for _ in range(settings["num_layers"])]
        )
        self.norm = RMSNorm(settings["d_model"])
        self.checkpoint_blocks = settings.get("checkpoint_blocks", False)
        self.compile_blocks = settings.get("compile_blocks", False)
        self.compiled_blocks = [None] * len(self.layers)
        if self.compile_blocks:
            ensure_recompile_budget()
        # scale down everything that writes into the residual stream
        outputs = [
            parameter
            for name, parameter in self.named_parameters()
            if name.endswith("out_proj.weight")
        ]
        with torch.no_grad():
            for parameter in outputs:
                parameter.div_(math.sqrt(len(outputs)))

    def block_function(self, index, hidden_states):
        block = self.layers[index]
        if not (
            self.compile_blocks
            and hidden_states.is_cuda
            and self.training
            and torch.is_grad_enabled()
        ):
            return block
        if self.compiled_blocks[index] is None:
            self.compiled_blocks[index] = torch.compile(
                block,
                backend="inductor",
                dynamic=True,
                options=precision_preserving_options(),
            )
        return self.compiled_blocks[index]

    def forward(self, hidden_states):
        recompute = (
            self.checkpoint_blocks and self.training and torch.is_grad_enabled()
        )
        for index in range(len(self.layers)):
            block = self.block_function(index, hidden_states)
            if recompute:
                hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
            else:
                hidden_states = block(hidden_states)
        return self.norm(hidden_states)
