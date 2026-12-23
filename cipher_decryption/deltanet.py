from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cipher_decryption.vendor import fla_delta


class DeltaNetBackbone(nn.Module):
    def __init__(self, settings):
        super().__init__()
        width = int(settings["d_model"])
        heads = int(settings["num_heads"])
        config = SimpleNamespace(
            hidden_size=width,
            num_heads=heads,
            expand_k=int(settings["head_key_dim"]) * heads / width,
            expand_v=int(settings["head_value_dim"]) * heads / width,
            norm_eps=1e-5,
            conv_size=int(settings.get("conv_size", 4)),
            intermediate_size=int(settings["ffn_hidden_dim"]),
        )
        self.layers = nn.ModuleList(
            [
                fla_delta.DeltaNetBlock(config, index)
                for index in range(int(settings["num_layers"]))
            ]
        )
        self.norm = fla_delta.RMSNorm(width, eps=config.norm_eps)
        self.checkpoint_blocks = bool(settings.get("checkpoint_blocks", True))
        fla_delta.set_compile(settings.get("compile_chunk_kernel", False))

    def forward(self, x):
        for layer in self.layers:
            if self.training and torch.is_grad_enabled() and self.checkpoint_blocks:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return self.norm(x)
