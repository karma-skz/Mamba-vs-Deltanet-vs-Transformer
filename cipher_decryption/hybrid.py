import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cipher_decryption.deltanet import DeltaNetBackbone
from cipher_decryption.mamba import MambaBackbone


def group_layer_pattern(layer_pattern):
    # neighbouring mamba layers share one stack
    groups = []
    for layer_type in layer_pattern:
        if layer_type not in ("mamba", "deltanet"):
            raise ValueError(f"Hybrid layers must be mamba or deltanet, not {layer_type!r}")
        if layer_type == "mamba" and groups and groups[-1][0] == "mamba":
            groups[-1][1] += 1
        else:
            groups.append([layer_type, 1])
    return [tuple(group) for group in groups]


class HybridBackbone(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.layer_pattern = list(settings["layer_pattern"])
        if "mamba" not in self.layer_pattern or "deltanet" not in self.layer_pattern:
            raise ValueError("A hybrid needs at least one Mamba and one DeltaNet layer")
        width = settings["d_model"]
        self.groups = group_layer_pattern(self.layer_pattern)
        self.mamba_stacks = nn.ModuleList(
            MambaBackbone({**settings["mamba"], "d_model": width, "num_layers": count})
            for layer_type, count in self.groups
            if layer_type == "mamba"
        )
        self.deltanet = DeltaNetBackbone(
            {
                **settings["deltanet"],
                "d_model": width,
                "num_layers": self.layer_pattern.count("deltanet"),
            }
        )
        self.norm = self.deltanet.norm

    def forward(self, hidden_states):
        mamba_stacks = iter(self.mamba_stacks)
        deltanet_blocks = iter(self.deltanet.layers)
        for layer_type, _ in self.groups:
            if layer_type == "mamba":
                hidden_states = next(mamba_stacks)(hidden_states)
                continue
            block = next(deltanet_blocks)
            if (
                self.training
                and torch.is_grad_enabled()
                and self.deltanet.checkpoint_blocks
            ):
                hidden_states = checkpoint(block, hidden_states, use_reentrant=False)
            else:
                hidden_states = block(hidden_states)
        return self.norm(hidden_states)
